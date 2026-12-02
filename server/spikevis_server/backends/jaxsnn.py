"""jaxsnn 后端适配（jaxsnn==0.3.0，jax 0.5.3 CPU，事件驱动）。

官方入口：jaxsnn.event.from_nir(graph, ConversionConfig(t_max, n_steps)) →
Topology；topo.done() → (init_fn, apply_fn)；apply_fn({输入节点名: Spike},
params) → {节点名: Spike}。事件驱动范式：时间连续、无固定步长，神经元
动力学在事件间用矩阵指数精确解（lif_exponential_flow，expm）。

适配层语义对齐与真实限制：
- tau 单位换算：jaxsnn 0.3.0 官方 node_from_nir 把传入的 tau_mem/tau_syn
  乘以 1e-3（误把秒当毫秒读）；适配层在深拷贝上先乘 1e3 抵消，使 jaxsnn 按
  NIR 原单位（秒）求解；
- 权重朝向：官方按 (入, 出) 索引 Linear.weight，深拷贝上转置以对齐 NIR (出, 入)；
- r 与 w_in：jaxsnn 的 LIFParameters 不含 r/w_in 字段，非 1 时在 check/run 中
  明确判不支持（绝不静默忽略）；
- 只支持 Input / CubaLIF / Linear 且参数全库均匀、tau_mem/tau_syn ∈ {1, 2}；
  不支持 LIF/IF/Affine/Conv 等节点；
- 事件驱动固有语义：输入仅接受脉冲（data > 0 折算为脉冲事件，不含连续电流注入），
  膜电位轨迹不可观测（不返回 v 字段），dt 经输入事件时间戳、t_max 与输出分 bin 进入。
"""

from __future__ import annotations

import os
import time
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
from ..protocol import graph_from_bytes, graph_to_bytes

META = BackendMeta(
    name="jaxsnn",
    kind="framework",
    integration="official",
    discretization="event",  # 事件驱动：时间连续、无固定步长，事件间精确指数解
    supports_custom=False,
    notes=(
        "jaxsnn 事件驱动适配（jaxsnn.event.from_nir，事件间精确指数解）：已修正官方 "
        "tau 单位换算（按 NIR 秒生效）与权重转置；只支持同质 Input/Linear/CubaLIF "
        "（r=1、w_in=1、tau_mem/tau_syn ∈ {1,2}）；输入仅收脉冲、膜电位不可观测。"
    ),
    note_code="backend.jaxsnn.event",
)

# 环境变量必须在 jax 导入前设好（本模块被 import 时 jax 可能尚未加载）
os.environ.setdefault("JAX_PLATFORMS", "cpu")

# 每层事件队列步数：2 倍输入事件数 + 余量，封顶防扫描失控
_N_STEPS_CAP = 20000
_N_STEPS_BASE = 64

# tau_mem / tau_syn 的合法比值（官方 ttfs_solver 的 lax.switch 只有 1、2 两支）
_TAU_RATIOS = (1.0, 2.0)


def _copy_graph(graph: nir.NIRGraph) -> nir.NIRGraph:
    """深拷贝图：走官方序列化进出（防框架导入原地改图，P61）。"""
    return graph_from_bytes(graph_to_bytes(graph))


def _prepare_graph_for_jaxsnn(graph: nir.NIRGraph) -> nir.NIRGraph:
    """深拷贝上完成权重转置与 tau 单位换算（抵消官方 node_from_nir 的 *1e-3）。"""
    graph = _copy_graph(graph)
    stack = list(graph.nodes.values())
    while stack:
        node = stack.pop()
        if isinstance(node, nir.NIRGraph):
            stack.extend(node.nodes.values())
            continue
        if isinstance(node, nir.Linear):
            node.weight = np.ascontiguousarray(
                np.asarray(node.weight).T.astype(node.weight.dtype)
            )
        elif isinstance(node, nir.CubaLIF):
            # 官方 node_from_nir 做 tau * 1e-3（按毫秒读），此处乘 1e3 还原为 NIR 秒
            node.tau_mem = np.asarray(node.tau_mem, dtype=np.float32) * np.float32(1e3)
            node.tau_syn = np.asarray(node.tau_syn, dtype=np.float32) * np.float32(1e3)
    return graph


def _uniform(arr: np.ndarray) -> bool:
    """数组所有元素是否相同（官方 from_nir 只读 [0] 元素）。"""
    a = np.asarray(arr).reshape(-1)
    return bool(np.all(a == a[0]))


def _cuba_lif_problem(node: nir.CubaLIF) -> Optional[str]:
    """CubaLIF 的参数级不支持原因（None = 支持）。"""
    tau_mem = np.asarray(node.tau_mem, dtype=np.float64).reshape(-1)
    tau_syn = np.asarray(node.tau_syn, dtype=np.float64).reshape(-1)
    for field in (node.tau_mem, node.tau_syn, node.v_leak, node.v_threshold, node.v_reset):
        if not _uniform(field):
            return "jaxsnn 官方 from_nir 只读参数 [0] 元素（非同质层不支持）"
    if not np.allclose(np.asarray(node.r, dtype=np.float64), 1.0, rtol=1e-5, atol=1e-6):
        return "jaxsnn LIFParameters 不支持 r != 1"
    if not np.allclose(np.asarray(node.w_in, dtype=np.float64), 1.0, rtol=1e-5, atol=1e-6):
        return "jaxsnn LIFParameters 不支持 w_in != 1"
    ratio = float(np.round(tau_mem[0] / max(tau_syn[0], 1e-12)))
    if ratio not in _TAU_RATIOS:
        return (
            f"jaxsnn ttfs 解析解只支持 tau_mem/tau_syn = 1 或 2（实测 {ratio}，"
            "lax.switch 越界）"
        )
    return None


def _events_from_data(data: np.ndarray, dt: float, t_max: float):
    """(1,T,N) 输入 -> jaxsnn Spike 事件（>0 → 脉冲，按时间排序，队列含 padding）。"""
    import jax.numpy as jnp
    from jaxsnn.event.types import Spike

    arr = np.asarray(data[0])
    steps, n = arr.shape
    events = sorted(
        (t * float(dt), i) for t in range(steps) for i in range(n) if arr[t, i] > 0
    )
    n_events = max(len(events), 1)
    time_arr = np.full((1, n_events), 2.0 * t_max, dtype=np.float32)
    idx = np.full((1, n_events), -1, dtype=np.int32)
    for k, (t_ev, i_ev) in enumerate(events):
        time_arr[0, k] = t_ev
        idx[0, k] = i_ev
    current = np.zeros((1, n_events), dtype=np.float32)
    layer_idx = np.zeros((1, n_events), dtype=np.int32)
    internal = np.ones((1, n_events), dtype=bool)
    internal[0, idx[0] == -1] = False
    return Spike(
        time=jnp.asarray(time_arr),
        idx=jnp.asarray(idx),
        current=jnp.asarray(current),
        layer_idx=jnp.asarray(layer_idx),
        internal=jnp.asarray(internal),
    )


def _real_spikes(ev, t_max: float, dt: float, steps: int, n_flat: int) -> np.ndarray:
    """事件队列 -> (1,T,N) 二值发放矩阵（只留 internal=True 的真发放）。"""
    t = np.asarray(ev.time, dtype=np.float64).reshape(-1)
    idx = np.asarray(ev.idx, dtype=np.int64).reshape(-1)
    internal = np.asarray(ev.internal, dtype=bool).reshape(-1)
    mask = internal & (idx >= 0) & (t < t_max)
    out = np.zeros((1, steps, n_flat), dtype=np.float32)
    for ti, ni in zip(t[mask], idx[mask]):
        bin_idx = int(np.floor(ti / float(dt)))
        bin_idx = min(max(bin_idx, 0), steps - 1)
        out[0, bin_idx, int(ni)] = 1.0
    return out


def _import_whole(graph: nir.NIRGraph, t_max: float, n_steps_value: int):
    """官方整图导入（深拷贝 + 权重转置与 tau 换算），返回 (init_fn, apply_fn, params)。"""
    import jax
    import jaxsnn.event as je

    n_steps = {
        key: int(n_steps_value)
        for key, node in graph.nodes.items()
        if isinstance(node, nir.CubaLIF)
    }
    cfg = je.ConversionConfig(t_max=float(t_max), n_steps=n_steps)
    topology = je.from_nir(_prepare_graph_for_jaxsnn(graph), cfg)
    init_fn, apply_fn = topology.done()
    params = init_fn(jax.random.PRNGKey(0))
    return init_fn, apply_fn, params


class JaxsnnBackend(Backend):
    name = "jaxsnn"
    meta = META
    notes = META.notes

    def available(self) -> Tuple[bool, Optional[str]]:
        try:
            import jaxsnn  # noqa: F401

            return True, None
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def version(self) -> Optional[str]:
        try:
            import importlib.metadata as im

            return im.version("jaxsnn")
        except Exception:
            return None

    # ------------------------------------------------------------ check
    def check(self, graph: nir.NIRGraph) -> CheckResult:
        error: Optional[str] = None
        try:
            _import_whole(graph, t_max=1e-3, n_steps_value=_N_STEPS_BASE)
        except APIError as exc:
            error = exc.message
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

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
            if isinstance(node, nir.CubaLIF):
                reason = _cuba_lif_problem(node)
                if reason is None:
                    supported.append(name)
                else:
                    unsupported.append(
                        UnsupportedNode(
                            name, "CubaLIF", reason,
                            reason_code="unsupported.frameworkError",
                            reason_params={"detail": reason},
                        )
                    )
                continue
            if isinstance(node, nir.Linear):
                supported.append(name)
                continue
            unsupported.append(
                UnsupportedNode(
                    name,
                    type(node).__name__,
                    "jaxsnn 官方 from_nir 只支持 Input/CubaLIF/Linear"
                    "（Node type not supported yet）",
                    reason_code="unsupported.jaxsnnTypeNotSupported",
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
        assert device == "cpu", "jaxsnn 后端只跑 CPU（JAX_PLATFORMS=cpu）"
        _ = custom_sources
        import jax

        flat_nodes, flat_edges = flatten_graph(graph)
        for name, node in flat_nodes.items():
            if isinstance(node, nir.CubaLIF):
                reason = _cuba_lif_problem(node)
                if reason is not None:
                    raise APIError(
                        400,
                        "graph-unsupported",
                        f"jaxsnn 不支持节点 {name}（CubaLIF）: {reason}",
                    )

        steps = int(next(iter(data.values())).shape[1])
        t_max = steps * float(dt)
        n_events = int(sum((np.asarray(x[0]) > 0).sum() for x in data.values()))
        n_steps_value = min(2 * n_events + _N_STEPS_BASE, _N_STEPS_CAP)

        try:
            _init_fn, apply_fn, params = _import_whole(
                graph, t_max=t_max, n_steps_value=n_steps_value
            )
        except APIError:
            raise
        except Exception as exc:
            raise APIError(
                400,
                "graph-unsupported",
                f"jaxsnn 官方导入失败: {type(exc).__name__}: {exc}",
            ) from exc

        events: Dict[str, Any] = {}
        for input_name, arr in data.items():
            events[input_name] = _events_from_data(arr, dt=float(dt), t_max=t_max)

        apply_jit = jax.jit(apply_fn)
        try:
            out_events = apply_jit(events, params)
            if deadline is not None:
                jax.block_until_ready(out_events)
            if deadline is not None and time.monotonic() > deadline:
                raise APIError(503, "busy", "仿真超过 timeout_s（含 jit 编译）")
        except APIError:
            raise
        except Exception as exc:
            raise APIError(
                400,
                "graph-unsupported",
                f"jaxsnn 执行失败: {type(exc).__name__}: {exc}",
            ) from exc

        out_pred: Dict[str, str] = {}
        for a, b in flat_edges:
            if isinstance(flat_nodes.get(b), nir.Output):
                out_pred.setdefault(b, a)

        rec: Dict[str, np.ndarray] = {}
        for p in probes:
            node = flat_nodes[p]
            shape = tuple(
                int(s) for s in np.asarray(node.output_type["output"]).reshape(-1)
            )
            n_flat = int(np.prod(shape))
            if isinstance(node, nir.Input):
                if p not in events:
                    raise APIError(
                        400, "graph-unsupported", f"输入节点 {p!r} 没有对应输入数据"
                    )
                binary = (np.asarray(data[p][0]) > 0).astype(np.float32)
                rec[p] = binary.reshape(1, steps, n_flat)
                continue
            if isinstance(node, nir.Output):
                pred = out_pred.get(p)
                if pred is None or pred not in out_events or out_events[pred] is None:
                    raise APIError(
                        400,
                        "graph-unsupported",
                        f"Output 节点 {p!r} 的前驱不是可观测群体（权重节点无事件）",
                    )
                rec[p] = _real_spikes(out_events[pred], t_max, float(dt), steps, n_flat)
                continue
            if p in out_events and out_events[p] is not None:
                rec[p] = _real_spikes(out_events[p], t_max, float(dt), steps, n_flat)
                continue
            raise APIError(
                400,
                "graph-unsupported",
                f"jaxsnn 给不出节点 {p!r} 的探针（只有 Input/Output/CubaLIF 可探，"
                "膜电位事件驱动下不可观测）",
            )

        out_records: Dict[str, Dict[str, np.ndarray]] = {}
        for p in probes:
            entry: Dict[str, np.ndarray] = {"output": rec[p]}
            if isinstance(flat_nodes[p], nir.CubaLIF):
                entry["spikes"] = rec[p]
            out_records[p] = entry

        if info is not None:
            info["notes"] = self.notes
            info["note_code"] = self.meta.note_code
            info["note_params"] = dict(self.meta.note_params)
        return out_records


# 模块级实例（registry 加载器与 external_worker 都按约定取 BACKEND / META）
BACKEND = JaxsnnBackend()
