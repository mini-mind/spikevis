"""仿真服务层：check / run / export 的纯逻辑（不碰 Request/Response）。

与 HTTP 解耦（可直接在测试里调用，也不 import starlette——分层守卫见
tests/test_plugin_architecture.py）：
- ``SimulationService.check(payload)``：解码 .nir、找后端、真试用导入；
- ``SimulationService.run(payload, encode=True)``：规模守卫 → 输入解码 →
  探针解析 → 全局串行锁 → 后端 run；encode=True 时 records 转 JSON 可
  序列化（base64 f32），export 用 encode=False 拿原始 ndarray；
- ``SimulationService.export_data/export_nwb(payload)``：跑一遍后分别打包成
  官方 NIRData HDF5 / NWB 2.x 文件字节。

HTTP 侧（http.py）只做路由、鉴权、请求体解析与错误信封；路由清单与响应
格式与重构前一字不改（前端与测试都依赖）。
"""

from __future__ import annotations

import base64
import binascii
import io
import threading
import time
from typing import Any, Dict, List, Optional

import nir
import numpy as np

from . import __version__
from .backends.registry import KNOWN_BACKENDS, backend_capabilities, get_backend
from .errors import (
    APIError,
    bad_input,
    busy,
    unknown_backend,
)
from .nwb_export import build_nwb_bytes
from .protocol import (
    decode_b64_f32,
    encode_f32_b64,
    graph_from_bytes,
    parse_float_field,
    parse_int_field,
    parse_str_field,
)

# 规模守卫（冻结值）：steps * 总神经元数 的上限
MAX_TOTAL_WORK = 2e7
# 缺省软截止（秒）：排队等待 + 执行到步进级别的超时预算
DEFAULT_TIMEOUT_S = 300.0

# 同一时刻只跑一个任务；其余请求在锁上排队（进程级全局锁：一个服务进程
# 就一条仿真管线，多个 app 实例（测试）也共享同一语义）
_RUN_LOCK = threading.Lock()


class SimulationService:
    """check/run/export 的纯逻辑入口。allow_custom 对应 CLI --allow-custom。"""

    def __init__(self, allow_custom: bool = False):
        self.allow_custom = allow_custom

    # ------------------------------------------------------------ 能力表

    def capabilities(self) -> Dict[str, Any]:
        """GET /capabilities 的响应体。未安装的后端 installed:false，不报错。"""
        return {"version": __version__, "backends": backend_capabilities()}

    # ------------------------------------------------------------ check

    def check(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /check：真试用该后端导入，报逐节点支持情况。

        与 run 共用同一把全局锁（check 的"真试用导入"会动框架全局状态，
        如 brian2 的 defaultclock——不许与仿真并发）。
        """
        _graph, backend, _name = _load_graph_and_backend(payload)
        with _RUN_LOCK:
            return backend.check(_graph).to_dict()

    # ------------------------------------------------------------ run

    def run(self, payload: Dict[str, Any], encode: bool = True) -> Dict[str, Any]:
        """POST /run 的执行段；export-data/export-nwb 复用（encode=False 拿
        原始 ndarray 直接打包文件）。"""
        graph, backend, backend_name = _load_graph_and_backend(payload)
        dt = parse_float_field(payload, "dt", minimum=1e-9)
        steps = parse_int_field(payload, "steps", minimum=1)

        # 规模守卫放在输入解码之前：超规模的请求直接拒绝，不浪费解码
        total_neurons = _total_neurons(graph)
        total_work = steps * max(total_neurons, 1)
        if total_work > MAX_TOTAL_WORK:
            raise APIError(
                413,
                "too-large",
                f"steps*总神经元数 = {total_work} 超过上限 {int(MAX_TOTAL_WORK)}",
                detail={"steps": steps, "total_neurons": total_neurons},
                message_code="error.tooLarge",
                message_params={"work": int(total_work), "limit": int(MAX_TOTAL_WORK)},
            )

        data = _build_inputs(payload, graph, steps)
        probes = _resolve_probes(payload, graph)
        timeout_s = _parse_timeout(payload)

        custom = payload.get("custom")
        custom_sources: Optional[Dict[str, str]] = None
        if custom is not None:
            if not self.allow_custom:
                raise APIError(
                    403, "custom-disabled", "本服务未开启 --allow-custom，不接受 custom 模块",
                    message_code="error.customDisabled",
                )
            if not isinstance(custom, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in custom.items()
            ):
                raise bad_input("custom 应为 {节点名: python 源码字符串}")
            for node_name in custom:
                if node_name not in graph.nodes:
                    raise bad_input(f"custom 里的 {node_name!r} 不是图中的节点")
            if not backend.supports_custom:
                raise APIError(
                    400,
                    "custom-unsupported",
                    f"后端 {backend_name} 不支持 custom 模块（只支持 torch 系后端）",
                    message_code="error.customUnsupported",
                    message_params={"name": backend_name},
                )
            custom_sources = custom

        run_info: Dict[str, Any] = {}  # 后端回填 notes / note_code / note_params
        # 排队：同一时刻只跑一个任务（本方法在 HTTP 工作线程里执行，
        # 阻塞不堵事件循环）
        if not _RUN_LOCK.acquire(timeout=timeout_s):
            raise APIError(
                503,
                "busy",
                f"已有任务在跑，等待 {timeout_s}s 未排到",
                message_code="error.busyTimeout",
                message_params={"timeout": float(timeout_s)},
            )
        try:
            deadline = time.monotonic() + timeout_s
            records = backend.run(
                graph, data, dt=dt, probes=probes, device="cpu",
                deadline=deadline, custom_sources=custom_sources, info=run_info,
            )
        finally:
            _RUN_LOCK.release()
        note_code = run_info.get("note_code")
        note_params = run_info.get("note_params")
        if not note_code and backend.meta is not None and backend.meta.note_code:
            if run_info.get("notes") or backend.meta.notes:
                note_code = backend.meta.note_code
                note_params = dict(backend.meta.note_params)
        out: Dict[str, Any] = {
            "dt": dt,
            "steps": steps,
            "backend": backend_name,
            "notes": run_info.get("notes"),
            "records": _records_to_json(records) if encode else records,
        }
        if note_code:
            out["note_code"] = note_code
            out["note_params"] = dict(note_params) if note_params else {}
        return out

    # ------------------------------------------------------------ 导出

    def export_data(self, payload: Dict[str, Any]) -> bytes:
        """跑一遍并把探针记录打包成官方 NIRData（NIRGraphData）的 HDF5 字节。

        注意：这里拿的是原始 ndarray 记录（encode=False），不是 JSON 编码后的。
        """
        result = self.run(payload, encode=False)
        dt = float(result["dt"])
        nodes_data: Dict[str, nir.NIRNodeData] = {}
        for name, entry in result["records"].items():
            observables: Dict[str, Any] = {
                "output": nir.TimeGriddedData(
                    data=np.asarray(entry["output"], dtype=np.float32), dt=dt
                )
            }
            if "v" in entry:
                observables["v"] = nir.TimeGriddedData(
                    data=np.asarray(entry["v"], dtype=np.float32), dt=dt
                )
            if "spikes" in entry:
                observables["spikes"] = nir.TimeGriddedData(
                    data=np.asarray(entry["spikes"], dtype=np.float32), dt=dt
                )
            nodes_data[name] = nir.NIRNodeData(observables=observables)
        graph_data = nir.NIRGraphData(nodes=nodes_data)
        buf = io.BytesIO()
        nir.write_data(buf, graph_data)
        return buf.getvalue()

    def export_nwb(self, payload: Dict[str, Any]) -> bytes:
        """跑一遍仿真并把发放型节点的脉冲写成 NWB 2.x 文件字节（/units 表）。

        与 export_data 同款：拿 encode=False 的原始 ndarray 记录直接写文件。
        graph 与 inputs 在这里再解一遍，只为把节点类型与输入形状写进导出说明
        （general/spikevis 组），开销相对仿真本身可忽略。
        """
        result = self.run(payload, encode=False)
        nir_b64 = payload.get("nir")
        graph = graph_from_bytes(base64.b64decode(nir_b64, validate=True))
        inputs = _build_inputs(payload, graph, int(result["steps"]))
        meta = {
            "backend": result["backend"],
            "notes": result.get("notes"),
            "nir_b64": nir_b64,
        }
        return build_nwb_bytes(
            result["records"], float(result["dt"]), graph, inputs, meta
        )


# ---------------------------------------------------------------- 公共前置

def _load_graph_and_backend(payload: Dict[str, Any]):
    """公共前置：解码 .nir、找后端。"""
    nir_b64 = payload.get("nir")
    if nir_b64 is None:
        raise bad_input("缺少 nir 字段")
    if not isinstance(nir_b64, str):
        raise bad_input("nir 字段应为 base64 字符串")
    try:
        nir_bytes = base64.b64decode(nir_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise bad_input(f"nir base64 解码失败: {exc}") from exc
    graph = graph_from_bytes(nir_bytes)
    backend_name = parse_str_field(payload, "backend")
    backend = get_backend(backend_name)
    if backend is None:
        if backend_name in KNOWN_BACKENDS:
            # 已知后端但服务没加载成功（缺依赖等）→ 明确的不可用错误
            raise APIError(
                400,
                "backend-unavailable",
                f"后端 {backend_name} 在本服务未加载（缺依赖或未安装），"
                "capabilities 里的 installed 为 false",
                message_code="error.backendUnavailable",
                message_params={"name": backend_name},
            )
        raise unknown_backend(backend_name)
    ok, err = backend.available()
    if not ok:
        raise APIError(
            400, "backend-unavailable", f"后端 {backend_name} 不可用: {err}",
            message_code="error.backendUnavailable",
            message_params={"name": backend_name},
        )
    return graph, backend, backend_name


def _build_inputs(
    payload: Dict[str, Any], graph: nir.NIRGraph, steps: int
) -> Dict[str, np.ndarray]:
    """校验 inputs 并展开成 {Input 节点名: (1, T, N) float32}。"""
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        raise bad_input("inputs 必须是非空对象 {Input节点名: base64}")
    input_nodes = graph.inputs
    data: Dict[str, np.ndarray] = {}
    for name, b64 in inputs.items():
        if name not in input_nodes:
            raise bad_input(
                f"inputs 里的 {name!r} 不是图的 Input 节点"
                f"（可用: {sorted(input_nodes)}）"
            )
        node = input_nodes[name]
        shape = np.asarray(node.input_type["input"]).reshape(-1)
        feat = tuple(int(s) for s in shape)
        n = int(np.prod(feat)) if feat else 1
        arr = decode_b64_f32(b64, f"inputs[{name}]")
        expect = steps * n
        if arr.size != expect:
            raise bad_input(
                f"inputs[{name}] 长度错：期望 {steps}*{n}={expect} 个 float32，"
                f"得到 {arr.size}",
                detail={"expected": expect, "got": int(arr.size)},
            )
        data[name] = arr.reshape((1, steps, n)).astype(np.float32)
    missing = set(input_nodes) - set(inputs)
    if missing:
        raise bad_input(f"图的 Input 节点缺输入数据: {sorted(missing)}")
    return data


def _total_neurons(graph: nir.NIRGraph) -> int:
    """总神经元数 = 非 Input 节点输出元素数之和（规模守卫用）。"""
    total = 0
    for name, node in graph.nodes.items():
        if isinstance(node, nir.Input):
            continue
        ot = getattr(node, "output_type", None)
        if ot and ot.get("output") is not None:
            total += int(np.prod(np.asarray(ot["output"]).reshape(-1)))
    return total


def _resolve_probes(payload: Dict[str, Any], graph: nir.NIRGraph) -> List[str]:
    """probes 缺省 = 全部 Output 节点；"*" = 全部顶层节点；给名字必须存在。"""
    probes = payload.get("probes")
    if probes is None:
        return list(graph.outputs.keys())
    if probes == ["*"]:
        return list(graph.nodes.keys())
    if not isinstance(probes, list) or any(not isinstance(p, str) for p in probes):
        raise bad_input("probes 应为节点名字符串数组（可用 [\"*\"] 表示全部顶层节点）")
    if not probes:
        raise bad_input("probes 不能为空数组（省略该字段即取全部 Output 节点）")
    for p in probes:
        if p not in graph.nodes:
            raise bad_input(f"probes 里的 {p!r} 不是图中的节点")
    return probes


def _parse_timeout(payload: Dict[str, Any]) -> float:
    """可选 timeout_s：正数，缺省用服务端默认。"""
    value = payload.get("timeout_s")
    if value is None:
        return DEFAULT_TIMEOUT_S
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise bad_input("timeout_s 必须是正数")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise bad_input("timeout_s 必须是正数")
    return value


def _records_to_json(records: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, entry in records.items():
        item: Dict[str, Any] = {
            "shape": [int(s) for s in entry["output"].shape],
            "output": encode_f32_b64(entry["output"]),
        }
        if "v" in entry and entry["v"] is not None:
            item["v"] = encode_f32_b64(entry["v"])
        if "spikes" in entry and entry["spikes"] is not None:
            item["spikes"] = encode_f32_b64(entry["spikes"])
        out[name] = item
    return out
