"""spinnaker2 后端适配（spinnaker2==0.8.5，独立环境 server/envs/spinnaker2/.venv，nir 1.0.4）。

本模块在独立环境里运行（E1 的"独立环境后端"机制：主服务以子进程调
envs/spinnaker2/.venv/bin/python，worker import 本模块取模块级 BACKEND 实例）。
模块顶层只依赖 nir / numpy 与 spikevis_server 的轻量公共件，spinnaker2 / brian2
只在方法内 import——主环境（无 spinnaker2）import 本模块也不炸。

官方 NIR 入口：spinnaker2.s2_nir.from_nir(graph, ConversionConfig)
→ (snn.Network, input_pops, output_pops)。它把 NIR 图转成发给芯片/仿真器的
网络对象（定点参数、突触连接表），本身不做数值仿真：
- s2-sim2（芯片 C 仿真器，私有仓库 gitlab.com/spinnaker2/s2-sim2lab-app）
  本机没有，且仓库拉不到（GitLab 302 → 登录页，需向 SpiNNaker2 团队申请
  访问）；cmake 4.2.3 / g++ / make 本机都在，卡点纯在源码访问权。
- 官方自带无芯片回退仿真器：spinnaker2.brian2_sim.Brian2Backend（brian2
  numpy 后端，是 spinnaker2 的硬依赖；README 明说无芯片时用它）。
  run() 默认走这条真仿真路径；把 BACKEND.allow_brian2_fallback 设为 False
  可切回严格的 backend-unavailable。

run_on_chip() 是"必须真芯片/真 s2-sim2"的执行路径：本机永远抛
backend-unavailable，message 里带怎么建的一句话。

与参照语义的差异（全部实测，数字见 tests/test_spinnaker2.py）：
- 离散化：指数积分（默认 IntegratorMethod.EXPONENTIAL），alpha_decay =
  exp(-dt/tau)；LIF 单步 v <- v*alpha + i_offset（偏置每步恒加）。
- 权重定点：Brian2Backend 默认 quantize_weights=True —— floor(|w|) 取整、
  按符号拆兴奋/抑制突触，|w|<1 一律变 0，超过 sw_spec.max_weight()=127 截断。
  ConversionConfig.scale_weights=True 时先按 127/max|w| 预缩放（默认 False）。
- 单位换算官方自洽（实测核对）：阈值乘 v_scale = 1/((1-exp(-dt/tau))*r)，
  每脉冲电荷 w 折回 NIR 单位正好是参照的 r*w*(1-exp(-dt/tau))；Affine 偏置
  折进 i_offset 同样自洽；v_leak 走 i_offset。
- 复位：减法复位（默认 ResetMethod.SUBTRACT）；Brian2 记录的 v 是复位后的值。
- 输入只收脉冲：data > 0 → 该步记一个脉冲，幅度信息丢弃（硬件输入模型只有
  spike_list/spike_replicator，没有电流注入）。实测脉冲影响从下一步记录可见
  （brian2 一步投递延迟：step 3 的输入脉冲在槽 4 的 v 上跳变）。
- CubaLIF（lif_curr_exp 模型）：t_refract = (0+1)*dt，即 1 步不应期；框架对
  它的发放时间与 v 记录各做了 -1 步校正，v 数组长 T-1（本后端末步补 0）。
- 节点支持（官方 create_populations/create_projections 实测）：Input/Output、
  LIF/IF/CubaLIF、Affine/Linear/Conv2d、SumPool2d、Flatten；结构约束：
  神经元必须经权重/池化层连接（脉冲源直连神经元 NotImplementedError），
  连续两层权重 HardwareConstraintError，图必须以"神经元 -> Output"结尾。
  Conv1d 的边会被官方静默丢弃（静默错结果风险），判不支持。LI / CubaLI /
  I / Scale / Threshold / Delay / AvgPool2d 一律 NotImplementedError。

nir 1.0.8 -> 1.0.4 兼容：主环境写的 .nir 里 LIF/IF/CubaLIF 带 v_reset 字段，
nir 1.0.4 没有该字段、解析直接 TypeError；CubaLI 在 1.0.4 不存在。
parse_graph_bytes_compat(data) 在 hdf2dict 之后剔除 v_reset 再 dict2NIRNode
（worker 解析 .nir 字节请用它，直接 nir.read 会炸）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import nir
import numpy as np

from ..contracts import (
    Backend,
    BackendMeta,
    CheckResult,
    UnsupportedNode,
)
from ..errors import APIError
from ..graphplan import flatten_graph
from ..protocol import graph_to_bytes

META = BackendMeta(
    name="spinnaker2",
    kind="hardware",
    integration="external",  # 经独立环境子进程（nir 1.0.4 与主环境互斥）
    discretization="fixed-point",  # 硬件定点：权重 floor 量化、指数积分
    supports_custom=False,
    notes=(
        "SpiNNaker2 芯片语义（定点权重 floor 量化、超 127 截断、输入仅收脉冲按 >0 折算、"
        "硬复位到 v_reset、指数积分 alpha=exp(-dt/tau)）；本机无 s2-sim2 C 仿真器，"
        "默认用官方 Brian2 回退仿真器（spinnaker2.brian2_sim）执行，allow_brian2_fallback=False 可关。"
    ),
    note_code="backend.spinnaker2.chip",
    optional_env="spinnaker2",
)

# 芯片 C 仿真器（s2-sim2）的来路与构建卡点（backend-unavailable 时给用户的话）
_S2_SIM2_MSG = (
    "需要 s2-sim2 仿真器：它是 SpiNNaker2 的芯片 C 仿真器，源码在私有仓库"
    " https://gitlab.com/spinnaker2/s2-sim2lab-app（GitLab 302 到登录页，需向"
    " SpiNNcloud/support@spinncloud.com 申请访问后按其 README 本机构建）。"
    "本机没有该仿真器；无芯片数值仿真可走官方 Brian2 回退"
    "（BACKEND.allow_brian2_fallback=True，默认开）。"
)

# 硬件突触字的权重上限（lif_no_delay / lif_curr_exp_no_delay：7 bit）
_MAX_HW_WEIGHT = 127


def _collect_unknown_node_types(d: Dict[str, Any]) -> List[str]:
    """收集图 dict 里 nir 1.0.4 不认识的节点 type 名（含嵌套子图）。"""
    import nir.ir as _ir_mod

    registry = set(getattr(_ir_mod, "__all_ir", []) or [])
    unknown: List[str] = []
    stack = [d]
    while stack:
        cur = stack.pop()
        for node in (cur.get("nodes", {}) or {}).values():
            if not isinstance(node, dict):
                continue
            typ = node.get("type")
            if isinstance(typ, str) and typ not in registry and typ not in unknown:
                unknown.append(typ)
            if "nodes" in node:
                stack.append(node)
    return unknown


def parse_graph_bytes_compat(data: bytes) -> nir.NIRGraph:
    """.nir 字节 -> nir.NIRGraph（nir 1.0.4 兼容）。

    主环境（nir 1.0.8）写的 LIF/IF/CubaLIF 带 v_reset 字段，nir 1.0.4 的
    构造器不认识、直接 TypeError；这里在 hdf2dict 的 dict 上剔除 v_reset
    再走官方 dict2NIRNode。CubaLI 节点在 1.0.4 不存在，解析会 KeyError，
    由调用方按逐节点不支持处理（check 的 error 里如实带出）。
    """
    import h5py
    import io as _io

    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise APIError(400, "bad-nir", "nir 字段应为非空的 .nir 文件字节")
    try:
        with h5py.File(_io.BytesIO(bytes(data)), "r") as f:
            data_dict = nir.serialization.hdf2dict(f["node"])
    except APIError:
        raise
    except Exception as exc:
        raise APIError(400, "bad-nir", f".nir 解析失败: {type(exc).__name__}: {exc}") from exc

    v_reset_map: Dict[str, np.ndarray] = {}

    def _fix_node_dict(d: Dict[str, Any], prefix: str = "") -> None:
        nodes = d.get("nodes", {})
        if not isinstance(nodes, dict):
            return
        for key, node in nodes.items():
            if not isinstance(node, dict):
                continue
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if node.get("type") in ("LIF", "IF", "CubaLIF"):
                vr = node.pop("v_reset", None)  # nir 1.0.4 没有该字段
                if vr is not None:
                    v_reset_map[full_key] = np.asarray(vr, dtype=np.float32)
            if "nodes" in node:  # 嵌套子图
                _fix_node_dict(node, full_key)

    _fix_node_dict(data_dict)
    # nir 1.0.4 的 NIRGraph.from_dict 直接 cls(**dict)，多余键会 TypeError；
    # 只留它认识的字段（type_check 等 1.0.8 附加键一律剔除）
    allowed = set(nir.NIRGraph.__dataclass_fields__.keys()) | {"type"}
    data_dict = {k: v for k, v in data_dict.items() if k in allowed}
    try:
        graph = nir.dict2NIRNode(data_dict)
    except APIError:
        raise
    except Exception as exc:
        # 典型：1.0.4 没有的节点类型（CubaLI 等 1.0.8 新类型），官方
        # str2NIRNode 是裸 assert（AssertionError 无消息）；列出未知类型
        unknown = _collect_unknown_node_types(data_dict)
        hint = f"（本环境 nir 1.0.4 不认识的节点类型: {sorted(unknown)}）" if unknown else ""
        raise APIError(
            400,
            "bad-nir",
            f".nir 解析失败: {type(exc).__name__}: {exc}{hint}",
        ) from exc
    if not isinstance(graph, nir.NIRGraph):
        raise APIError(400, "bad-nir", f"期望顶层是 NIRGraph，得到 {type(graph).__name__}")
    for key, vr in v_reset_map.items():
        if key in graph.nodes:
            object.__setattr__(graph.nodes[key], "_spikevis_v_reset", vr)
    return graph


def _fmt_import_error(exc: Exception) -> str:
    """官方导入报错转可读字符串（AssertionError 常无消息，补一句形制提示）。"""
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, AssertionError):
        text += (
            "（官方断言失败：常见于图末尾不是'神经元 -> Output'、"
            "脉冲源直连神经元或连续两层权重）"
        )
    return text


def _copy_graph(graph: nir.NIRGraph) -> nir.NIRGraph:
    """深拷贝图：官方序列化进出（防框架导入原地改图，P61）。

    读回必须走本模块的兼容解析：spikevis_server.protocol.graph_from_bytes 会
    给图 dict 加 type_check 键，nir 1.0.4 的 NIRGraph.from_dict 不认识、直接
    TypeError（主环境行为在本环境不可复用）。"""
    return parse_graph_bytes_compat(graph_to_bytes(graph))


# s2_nir 的 ConversionConfig 只认这些节点；weight/pooling 类按官方分派归类
_S2_WEIGHT_NODES = (nir.Affine, nir.Linear, nir.Conv2d)
_S2_NEURON_NODES = (nir.LIF, nir.IF, nir.CubaLIF)


class Spinnaker2Backend(Backend):
    name = "spinnaker2"
    meta = META

    # 无芯片时是否允许官方 Brian2 回退仿真器执行（False = 严格 backend-unavailable）
    allow_brian2_fallback: bool = True

    notes = META.notes

    def available(self) -> Tuple[bool, Optional[str]]:
        try:
            import spinnaker2  # noqa: F401

            return True, None
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def version(self) -> Optional[str]:
        try:
            import importlib.metadata as im

            return im.version("spinnaker2")
        except Exception:
            return None

    # ------------------------------------------------------------ 配置
    def _conversion_config(self, dt: float):
        from spinnaker2.s2_nir import ConversionConfig, ResetMethod

        return ConversionConfig(
            dt=float(dt),
            output_record=["spikes", "v"],
            conn_delay=0,  # 与参照"同一步生效"对齐（投递延迟另有一步，见 notes）
            scale_weights=False,
            reset=ResetMethod.ZERO,  # 硬复位（对齐 NIR 硬复位语义）
        )

    # ------------------------------------------------------------ check
    def check(self, graph: nir.NIRGraph) -> CheckResult:
        error: Optional[str] = None
        try:
            self._import_whole(graph, dt=1e-3)
        except APIError as exc:
            error = exc.message
        except Exception as exc:
            error = _fmt_import_error(exc)

        supported: List[str] = []
        unsupported: List[UnsupportedNode] = []
        try:
            flat_nodes, _flat_edges = flatten_graph(graph)
        except APIError as exc:
            return CheckResult(ok=False, error=exc.message)

        for name, node in flat_nodes.items():
            if isinstance(node, nir.NIRGraph):
                unsupported.append(
                    UnsupportedNode(
                        name, "NIRGraph", "嵌套子图：官方 from_nir 不递归展开",
                        reason_code="unsupported.nestedGraphNotSupported",
                    )
                )
                continue
            if isinstance(node, (nir.Input, nir.Output)):
                continue
            if isinstance(node, _S2_NEURON_NODES):
                supported.append(name)
                continue
            if isinstance(node, _S2_WEIGHT_NODES + (nir.SumPool2d, nir.Flatten)):
                supported.append(name)
                continue
            if isinstance(node, nir.Conv1d):
                unsupported.append(
                    UnsupportedNode(
                        name,
                        "Conv1d",
                        "官方 create_projections 没有 Conv1d 分支，其边会被静默丢弃"
                        "（静默错结果风险）",
                        reason_code="unsupported.spinnaker2Conv1d",
                    )
                )
                continue
            unsupported.append(
                UnsupportedNode(
                    name,
                    type(node).__name__,
                    "官方 create_populations 对该类型 NotImplementedError"
                    "（硬件只支持 LIF/IF/CubaLIF 神经元与 Affine/Linear/Conv2d/"
                    "SumPool2d/Flatten 组合）",
                    reason_code="unsupported.spinnaker2TypeNotSupported",
                )
            )

        ok = error is None and len(unsupported) == 0
        return CheckResult(
            ok=ok,
            supported=supported,
            unsupported=unsupported,
            error=error if error is not None else (None if ok else "存在不可执行的节点"),
            error_code=None if (error is not None or ok) else "check.hasUnsupportedNodes",
        )

    # ------------------------------------------------------------ 导入
    def _import_whole(self, graph: nir.NIRGraph, dt: float):
        """官方整图导入（深拷贝上做；返回 net, input_pops, output_pops）。"""
        from spinnaker2.s2_nir import from_nir as s2_from_nir

        net, input_pops, output_pops = s2_from_nir(
            _copy_graph(graph), self._conversion_config(dt)
        )
        # 将 nir 1.0.8 保留的 v_reset 按 nir_v_scale 写入硬复位参数
        for pop in net.populations:
            node = graph.nodes.get(pop.name)
            if node is None or not hasattr(pop, "nir_v_scale"):
                continue
            scale = np.asarray(pop.nir_v_scale, dtype=np.float32).reshape(-1)
            vr = getattr(node, "_spikevis_v_reset", None)
            if vr is not None:
                vr_arr = np.asarray(vr, dtype=np.float32).reshape(-1)
                pop.params["v_reset"] = vr_arr * scale
            if hasattr(node, "v_leak"):
                vl_arr = np.asarray(node.v_leak, dtype=np.float32).reshape(-1)
                pop.params["v_init"] = vl_arr * scale
        return net, input_pops, output_pops

    @staticmethod
    def _feed_inputs(net, input_pops, data: Dict[str, np.ndarray]) -> None:
        """把 (1,T,N) 输入折成 spike_list 参数：data>0 → 该步一个脉冲。"""
        for pop in input_pops:
            arr = data.get(pop.name)
            if arr is None:
                raise APIError(400, "bad-input", f"输入群体 {pop.name!r} 没有对应输入数据")
            binary = (np.asarray(arr[0]) > 0).astype(np.int64)
            steps = binary.shape[0]
            params: Dict[int, List[int]] = {}
            for idx in range(binary.shape[1]):
                times = np.nonzero(binary[:, idx])[0]
                # 末步脉冲无下一可记录槽（一步投递延迟），仍照喂，由仿真器裁剪
                params[idx] = [int(t) for t in times if t < steps]
            pop.params = params

    @staticmethod
    def _render_spikes(pop, steps: int, n_flat: int) -> np.ndarray:
        """get_spikes() -> (1,T,N) 二值矩阵（时间已是整步数）。"""
        out = np.zeros((1, steps, n_flat), dtype=np.float32)
        for idx, times in pop.get_spikes().items():
            for t in times:
                ti = int(t)
                if 0 <= ti < steps:
                    out[0, ti, int(idx)] = 1.0
        return out

    @staticmethod
    def _render_v(pop, steps: int, n_flat: int) -> np.ndarray:
        """get_voltages() -> (1,T,N)，除回 nir_v_scale 还原 NIR 单位。

        lif_no_delay 记录长 T；lif_curr_exp 框架裁掉首样本后长 T-1，末步补 0
        （框架行为，见模块 docstring）。"""
        v = pop.get_voltages()
        scale = np.asarray(pop.nir_v_scale, dtype=np.float32).reshape(-1)
        out = np.zeros((1, steps, n_flat), dtype=np.float32)
        for idx in range(n_flat):
            col = np.asarray(v.get(idx), dtype=np.float32).reshape(-1)
            col = col / max(float(scale[idx]), 1e-12)
            m = min(col.size, steps)
            out[0, :m, idx] = col[:m]
        return out

    # ------------------------------------------------------------ run
    def run(
        self,
        graph: nir.NIRGraph,
        data: Dict[str, np.ndarray],
        dt: float,
        probes: List[str],
        device: str = "cpu",
        deadline: Optional[float] = None,
        custom_sources: Optional[Dict[str, str]] = None,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        assert device == "cpu", "spinnaker2 后端只跑 CPU（本服务全 CPU 纪律）"
        _ = custom_sources  # 硬件路径没有 custom 模块概念

        try:
            import spinnaker2  # noqa: F401
        except Exception as exc:
            raise APIError(400, "backend-unavailable", f"spinnaker2 不可用: {exc}") from exc

        if len(data) != 1:
            raise APIError(
                400,
                "graph-unsupported",
                f"spinnaker2 路径只支持单输入图（请求有 {len(data)} 个输入）",
            )

        try:
            net, input_pops, _output_pops = self._import_whole(graph, dt=float(dt))
        except APIError:
            raise
        except Exception as exc:
            raise APIError(
                400,
                "graph-unsupported",
                f"spinnaker2 官方导入失败（无逐节点回退）: {_fmt_import_error(exc)}",
            ) from exc

        steps = int(next(iter(data.values())).shape[1])
        (input_name,) = data.keys()
        n_in = int(np.prod(
            np.asarray(graph.nodes[input_name].input_type["input"]).reshape(-1)
        ))

        # 所有关注群体都开记录（probe 需要；芯片路径这会是资源问题，Brian2 无所谓）
        neuron_pops = {}
        for pop in net.populations:
            if pop.neuron_model not in ("spike_list", "spike_replicator"):
                pop.record = ["spikes", "v"]
                neuron_pops[pop.name] = pop

        # 输出节点 -> 喂它的神经元（图必须以 神经元->Output 结尾，官方已校验）
        out_pred: Dict[str, str] = {}
        for a, b in graph.edges:
            if b in graph.nodes and isinstance(graph.nodes[b], nir.Output):
                out_pred[b] = a

        self._feed_inputs(net, input_pops, data)

        if not self.allow_brian2_fallback:
            raise APIError(400, "backend-unavailable", _S2_SIM2_MSG)
        try:
            from spinnaker2.brian2_sim import Brian2Backend
        except Exception as exc:
            raise APIError(
                400,
                "backend-unavailable",
                "Brian2 回退仿真器不可用（spinnaker2 的硬依赖 brian2 缺失）: "
                f"{type(exc).__name__}: {exc}；{_S2_SIM2_MSG}",
            ) from exc

        try:
            Brian2Backend().run(net, time_steps=steps, quantize_weights=True)
        except APIError:
            raise
        except Exception as exc:
            raise APIError(
                500,
                "backend-error",
                f"spinnaker2 Brian2 回退仿真执行失败: {type(exc).__name__}: {exc}",
            ) from exc
        if deadline is not None and _now() > deadline:
            raise APIError(503, "busy", "仿真超过 timeout_s")

        flat_nodes, _flat_edges = flatten_graph(graph)
        rec: Dict[str, np.ndarray] = {}
        vrec: Dict[str, np.ndarray] = {}
        for p in probes:
            node = flat_nodes[p]
            shape = tuple(
                int(s) for s in np.asarray(node.output_type["output"]).reshape(-1)
            )
            n_flat = int(np.prod(shape))
            if isinstance(node, nir.Input):
                binary = (np.asarray(data[input_name][0]) > 0).astype(np.float32)
                rec[p] = binary.reshape(1, steps, n_flat)
                continue
            if isinstance(node, nir.Output):
                pred = out_pred.get(p)
                if pred is None or pred not in neuron_pops:
                    raise APIError(
                        400,
                        "graph-unsupported",
                        f"Output 节点 {p!r} 的前驱不是可记录的神经元群体，给不出记录",
                    )
                pop = neuron_pops[pred]
                rec[p] = self._render_spikes(pop, steps, n_flat)
                vrec[p] = self._render_v(pop, steps, n_flat)
                continue
            if p in neuron_pops:
                pop = neuron_pops[p]
                rec[p] = self._render_spikes(pop, steps, n_flat)
                vrec[p] = self._render_v(pop, steps, n_flat)
                continue
            raise APIError(
                400,
                "graph-unsupported",
                f"spinnaker2 给不出节点 {p!r} 的探针（权重/池化节点被折进投影，"
                "只有 Input/Output/神经元可探）",
            )

        out_records: Dict[str, Dict[str, np.ndarray]] = {}
        for p in probes:
            entry: Dict[str, np.ndarray] = {"output": rec[p]}
            if p in vrec:
                entry["v"] = vrec[p]
            if isinstance(flat_nodes[p], _S2_NEURON_NODES):
                entry["spikes"] = rec[p]
            out_records[p] = entry

        if info is not None:
            info["notes"] = (
                "spinnaker2 官方导入（s2_nir.from_nir）+ 官方 Brian2 回退仿真器"
                "（本机无 s2-sim2 芯片仿真器）：指数积分 alpha=exp(-dt/tau)，"
                "权重 floor 定点（|w|<1 归零、>127 截断），输入按 >0 折脉冲且"
                "影响从下一步可见，硬复位到 v_reset，v 记录为复位后值（已除回 NIR 单位）；"
                "CubaLIF 的发放与 v 有框架 -1 步校正（v 长 T-1 末步补 0）。"
                f"芯片仿真器来路：{_S2_SIM2_MSG}"
            )
            info["note_code"] = "backend.spinnaker2.brian2Fallback"
            info["note_params"] = {"detail": _S2_SIM2_MSG}
        return out_records

    # ------------------------------------------------------------ 芯片路径
    def run_on_chip(self, *args: Any, **kwargs: Any) -> Dict[str, Dict[str, np.ndarray]]:
        """真芯片 / 真 s2-sim2 执行路径。本机没有 s2-sim2，永远明确报不可用。"""
        raise APIError(400, "backend-unavailable", _S2_SIM2_MSG)


def _now() -> float:
    import time

    return time.monotonic()


# 模块级 BACKEND 实例（E1 的独立环境 worker 约定：import 本模块取 BACKEND）
BACKEND = Spinnaker2Backend()


def _install_compat_graph_parse() -> None:
    """让本进程里的 protocol.graph_from_bytes 能解析主环境写的 .nir。

    E1 的 external_worker 在把图递给本后端之前，用 protocol.graph_from_bytes
    解 .nir 字节；它会往图 dict 塞 type_check 键，且不认识 nir 1.0.4 没有的
    v_reset 字段——在独立环境里必然 TypeError（sample.nir 等 1.0.8 格式的图
    全部解析失败）。本模块被 import 的时机先于 worker 的解析调用，这里把该
    进程内的 graph_from_bytes 指到本模块的兼容解析（只影响 spinnaker2 worker
    本进程，主环境与 brainpy worker 均不 import 本模块，不受影响）。
    E1 若在 external_worker 里改为直接调 parse_graph_bytes_compat，本补丁可删。
    """
    from .. import protocol as _protocol

    _protocol.graph_from_bytes = parse_graph_bytes_compat


_install_compat_graph_parse()
