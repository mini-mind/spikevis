"""spyx 后端适配（spyx==0.1.20，jax 0.5.3 CPU，haiku 底座，语义对齐 NIR）。

使用 spyx 自身的 Haiku 神经元核（spyx.nn.LIF、IF、LI、CuBaLIF、SumPool）与
Haiku 层（hk.Linear、hk.Conv2D、hk.Flatten），在适配层完成 NIR 语义对齐：
- 请求步长 dt 生效（beta = 1 - dt/tau，要求 dt <= tau）；
- LIF / LI / IF / CubaLIF：用 spyx.nn 神经元核完成显式欧拉状态积分，输入按
  (dt/tau)*(r*x + v_leak)（IF 为 r*dt*x）缩放，初始膜电位为 v_leak（IF 为 0）；
- 发放与复位：调用 spyx.nn 核自身的激活函数 spyx.axn.superspike（前向严格大于
  v > v_threshold，每步最多 1 个脉冲）在同一步判定发放，并按 NIR 硬复位到
  v_reset（规避官方 spyx.nn 的跨步延迟发放与 CuBaLIF 双重减法复位问题）；
- 线性/卷积层按 NIR 权重直接构造 Haiku 模块（规避 spyx 0.1.20 官方参数换算中
  w_in 未定义的 UnboundLocalError）。

图形制守卫（先于构图，防止静默错结果）：
- 只接受单输入单输出线性链（分支/扇入/回边在 check 报不支持、run 报
  graph-unsupported）；
- 不支持 Conv1d、AvgPool2d、Scale、Delay、Threshold、I、CubaLI。

离散化：显式欧拉（beta = 1 - dt/tau），与 reference 精确指数解保留真实离散化差异。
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
from ._numpy_router import _pair

META = BackendMeta(
    name="spyx",
    kind="framework",
    integration="official",
    discretization="euler",  # beta = 1 - dt/tau，显式欧拉
    supports_custom=False,
    notes=(
        "spyx 神经元适配（spyx.nn.LIF / IF / LI / CuBaLIF，jax/haiku），按请求 dt "
        "与 NIR 语义对齐（r、v_leak、v_reset、单脉冲严格大于、硬复位），显式欧拉离散化；"
        "仅支持单输入线性链。"
    ),
    note_code="backend.spyx.aligned",
)

# 环境变量必须在 jax 导入前设好（本模块被 import 时 jax 可能尚未加载）
os.environ.setdefault("JAX_PLATFORMS", "cpu")

_NEURON_TYPES = (nir.LIF, nir.IF, nir.LI, nir.CubaLIF)
_SPIKING_TYPES = (nir.LIF, nir.IF, nir.CubaLIF)
_SUPPORTED_TYPES = (
    nir.Linear,
    nir.Affine,
    nir.Conv2d,
    nir.SumPool2d,
    nir.Flatten,
    nir.IF,
    nir.LIF,
    nir.LI,
    nir.CubaLIF,
)


def _flatten_or_raise(graph: nir.NIRGraph):
    try:
        flat_nodes, flat_edges = flatten_graph(graph)
        g_flat = nir.NIRGraph(nodes=dict(flat_nodes), edges=list(flat_edges), type_check=False)
        g_flat.infer_types()
        return g_flat.nodes, list(flat_edges)
    except APIError:
        raise
    except Exception as exc:
        raise APIError(400, "bad-nir", f"图拉平或形状推断失败: {exc}") from exc


def _node_edges(flat_nodes, flat_edges) -> List[Tuple[str, str]]:
    node_set = set(flat_nodes)
    return [(a, b) for a, b in flat_edges if a in node_set and b in node_set]


def _chain_violations(flat_nodes, flat_edges) -> List[Tuple[str, str]]:
    """图形制守卫：只接受单输入单输出的严格线性链（无分支、无扇入、无回边）。"""
    out_edges: Dict[str, List[str]] = {n: [] for n in flat_nodes}
    in_edges: Dict[str, List[str]] = {n: [] for n in flat_nodes}
    for src, dst in _node_edges(flat_nodes, flat_edges):
        out_edges.setdefault(src, []).append(dst)
        in_edges.setdefault(dst, []).append(src)

    violations: List[Tuple[str, str]] = []
    inputs = [n for n, nd in flat_nodes.items() if isinstance(nd, nir.Input)]
    outputs = [n for n, nd in flat_nodes.items() if isinstance(nd, nir.Output)]
    if len(inputs) != 1:
        for n in inputs:
            violations.append((n, f"图有 {len(inputs)} 个 Input 节点（spyx 只接单输入线性链）"))
    if len(outputs) != 1:
        for n in outputs:
            violations.append((n, f"图有 {len(outputs)} 个 Output 节点（spyx 只接单输出线性链）"))

    for name, node in flat_nodes.items():
        deg_out = len(out_edges.get(name, []))
        deg_in = len(in_edges.get(name, []))
        if isinstance(node, nir.Input):
            if deg_out != 1 or deg_in != 0:
                violations.append(
                    (name, f"输入节点出入度 ({deg_in}, {deg_out}) 非法（spyx 只接单输入线性链）")
                )
            continue
        if isinstance(node, nir.Output):
            if deg_in != 1 or deg_out != 0:
                violations.append(
                    (name, f"输出节点出入度 ({deg_in}, {deg_out}) 非法（spyx 只接单输出线性链）")
                )
            continue
        if deg_out != 1 or deg_in != 1:
            violations.append(
                (
                    name,
                    f"节点出入度 ({deg_in}, {deg_out}) 不是 (1, 1)（spyx 只接线性链，"
                    "分支/扇入/回边不支持）",
                )
            )
    if not violations and inputs:
        # 确认从唯一 Input 出发能遍历全部节点并到达 Output（排除孤立环）
        seen = []
        cur = inputs[0]
        while cur is not None and cur not in seen:
            seen.append(cur)
            nxt = out_edges.get(cur, [])
            cur = nxt[0] if nxt else None
        if len(seen) != len(flat_nodes) or (outputs and seen[-1] != outputs[0]):
            for n in flat_nodes:
                if n not in seen:
                    violations.append((n, "节点不在主链上（含孤立环或断链，spyx 不支持）"))
    return violations


def _chain_order(flat_nodes, flat_edges) -> List[str]:
    """按线性链顺序返回节点名列表（Input -> ... -> Output）。"""
    out_map: Dict[str, str] = {}
    for src, dst in _node_edges(flat_nodes, flat_edges):
        out_map[src] = dst
    start = next(n for n, nd in flat_nodes.items() if isinstance(nd, nir.Input))
    order: List[str] = []
    cur: Optional[str] = start
    while cur is not None and cur not in order:
        order.append(cur)
        cur = out_map.get(cur)
    return order


def _feat_shape(node: nir.NIRNode) -> Tuple[int, ...]:
    ot = node.output_type
    if ot is None or ot.get("output") is None:
        raise APIError(400, "bad-nir", f"节点 {node} 的输出形状未知")
    return tuple(int(s) for s in np.asarray(ot["output"]).reshape(-1))


def _check_node(node: nir.NIRNode, dt: float) -> Optional[str]:
    """检查单节点是否可由 spyx 对齐层忠实表达；返回失败原因或 None。"""
    if not isinstance(node, _SUPPORTED_TYPES):
        return f"spyx 后端不支持节点类型 {type(node).__name__}"
    if isinstance(node, (nir.LIF, nir.LI)):
        tau = np.asarray(node.tau, dtype=np.float64)
        if np.any(tau <= 0) or not np.all(np.isfinite(tau)):
            return "时间常数 tau 必须为有限正数"
        if np.any(float(dt) > tau):
            return (
                f"spyx Euler 离散要求 dt <= tau（dt={dt} > min(tau)={tau.min():.6g}，"
                "beta=1-dt/tau 为负会被 spyx.nn clip 到 0）"
            )
    elif isinstance(node, nir.CubaLIF):
        tau_m = np.asarray(node.tau_mem, dtype=np.float64)
        tau_s = np.asarray(node.tau_syn, dtype=np.float64)
        if np.any(tau_m <= 0) or np.any(tau_s <= 0):
            return "时间常数 tau_mem 与 tau_syn 必须为正"
        if np.any(float(dt) > tau_m) or np.any(float(dt) > tau_s):
            return "spyx CuBaLIF 要求 dt <= tau_mem 且 dt <= tau_syn（alpha/beta 须在 [0, 1] 内）"
    elif isinstance(node, nir.SumPool2d):
        pads = _pair(node.padding, 2)
        if any(p != 0 for p in pads):
            return f"spyx SumPool 不支持非零 padding（当前 {pads}）"
    return None


def _build_chain_runner(
    flat_nodes: Dict[str, nir.NIRNode],
    order: List[str],
    dt: float,
    probes: List[str],
):
    """用 spyx.nn 神经元核与 Haiku 层构建单次 jax.jit 整链扫描器。"""
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import spyx.axn as spx_axn
    import spyx.nn as snn

    probe_set = set(probes)
    _no_inner_spike = lambda z: jnp.zeros_like(z)
    _strict_spike = spx_axn.superspike()

    class _AlignedLIF(hk.RNNCore):
        def __init__(self, node: nir.LIF, name: str):
            super().__init__(name=name)
            shape = _feat_shape(node)
            tau64 = np.asarray(node.tau, dtype=np.float64).reshape(shape)
            self.shape = shape
            self.beta_arr = (1.0 - float(dt) / tau64).astype(np.float32)
            self.scale_in = jnp.asarray((float(dt) / tau64).astype(np.float32))
            self.r = jnp.asarray(np.asarray(node.r, dtype=np.float32).reshape(shape))
            self.v_leak = jnp.asarray(np.asarray(node.v_leak, dtype=np.float32).reshape(shape))
            self.v_reset = jnp.asarray(np.asarray(node.v_reset, dtype=np.float32).reshape(shape))
            self.v_thr = jnp.asarray(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape))
            # 用 spyx.nn.LIF 做 beta*V + x 积分，外层用 spyx.axn.superspike 同一步发放+硬复位
            self.core = snn.LIF(
                shape, threshold=0.0, activation=_no_inner_spike, name=f"{name}_core"
            )

        def __call__(self, x, v):
            x_in = self.scale_in * (self.r * x + self.v_leak)
            _, v_pre = self.core(x_in, v)
            spk = _strict_spike(v_pre - self.v_thr)
            v_post = jnp.where(spk > 0.5, self.v_reset, v_pre)
            return spk, v_post

        def initial_state(self, batch_size):
            return jnp.broadcast_to(self.v_leak, (batch_size,) + self.shape)

    class _AlignedIF(hk.RNNCore):
        def __init__(self, node: nir.IF, name: str):
            super().__init__(name=name)
            shape = _feat_shape(node)
            self.shape = shape
            self.r_dt = jnp.asarray(
                (np.asarray(node.r, dtype=np.float64) * float(dt)).astype(np.float32).reshape(shape)
            )
            self.v_reset = jnp.asarray(np.asarray(node.v_reset, dtype=np.float32).reshape(shape))
            self.v_thr = jnp.asarray(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape))
            self.core = snn.IF(
                shape, threshold=0.0, activation=_no_inner_spike, name=f"{name}_core"
            )

        def __call__(self, x, v):
            _, v_pre = self.core(self.r_dt * x, v)
            spk = _strict_spike(v_pre - self.v_thr)
            v_post = jnp.where(spk > 0.5, self.v_reset, v_pre)
            return spk, v_post

        def initial_state(self, batch_size):
            return jnp.zeros((batch_size,) + self.shape, dtype=jnp.float32)

    class _AlignedLI(hk.RNNCore):
        def __init__(self, node: nir.LI, name: str):
            super().__init__(name=name)
            shape = _feat_shape(node)
            tau64 = np.asarray(node.tau, dtype=np.float64).reshape(shape)
            self.shape = shape
            self.beta_arr = (1.0 - float(dt) / tau64).astype(np.float32)
            self.scale_in = jnp.asarray((float(dt) / tau64).astype(np.float32))
            self.r = jnp.asarray(np.asarray(node.r, dtype=np.float32).reshape(shape))
            self.v_leak = jnp.asarray(np.asarray(node.v_leak, dtype=np.float32).reshape(shape))
            self.core = snn.LI(shape, name=f"{name}_core")

        def __call__(self, x, v):
            x_in = self.scale_in * (self.r * x + self.v_leak)
            v_out, _ = self.core(x_in, v)
            return v_out, v_out

        def initial_state(self, batch_size):
            return jnp.broadcast_to(self.v_leak, (batch_size,) + self.shape)

    class _AlignedCuBaLIF(hk.RNNCore):
        def __init__(self, node: nir.CubaLIF, name: str):
            super().__init__(name=name)
            shape = _feat_shape(node)
            tau_m64 = np.asarray(node.tau_mem, dtype=np.float64).reshape(shape)
            tau_s64 = np.asarray(node.tau_syn, dtype=np.float64).reshape(shape)
            self.shape = shape
            self.alpha_arr = (1.0 - float(dt) / tau_s64).astype(np.float32)
            self.beta_arr = (1.0 - float(dt) / tau_m64).astype(np.float32)
            dt_m = (float(dt) / tau_m64).astype(np.float32)
            dt_s = (float(dt) / tau_s64).astype(np.float32)
            r = np.asarray(node.r, dtype=np.float32).reshape(shape)
            w_in = np.asarray(node.w_in, dtype=np.float32).reshape(shape)
            v_leak = np.asarray(node.v_leak, dtype=np.float32).reshape(shape)
            self.v_leak = jnp.asarray(v_leak)
            self.b_v = jnp.asarray(dt_m * v_leak)
            self.in_bias = jnp.asarray(dt_s * dt_m * v_leak)
            self.in_scale = jnp.asarray(dt_s * dt_m * r * w_in)
            self.v_reset = jnp.asarray(np.asarray(node.v_reset, dtype=np.float32).reshape(shape))
            self.v_thr = jnp.asarray(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape))
            self.core = snn.CuBaLIF(
                shape, threshold=0.0, activation=_no_inner_spike, name=f"{name}_core"
            )

        def __call__(self, x, vi):
            x_in = self.in_bias + self.in_scale * x
            _, vi_pre = self.core(x_in, vi)
            v_pre, i_new = jnp.split(vi_pre, 2, axis=-1)
            spk = _strict_spike(v_pre - self.v_thr)
            v_post = jnp.where(spk > 0.5, self.v_reset, v_pre)
            return spk, jnp.concatenate([v_post, i_new], axis=-1)

        def initial_state(self, batch_size):
            v0 = jnp.broadcast_to(self.v_leak, (batch_size,) + self.shape)
            i0 = jnp.broadcast_to(self.b_v, (batch_size,) + self.shape)
            return jnp.concatenate([v0, i0], axis=-1)

    param_overrides: Dict[str, Dict[str, np.ndarray]] = {}

    def _snn_fn(x_seq):
        # x_seq: (1, T, *in_shape)
        layers: List[Tuple[str, Any, bool]] = []
        init_states: Dict[str, Any] = {}
        batch_size = x_seq.shape[0]
        for idx, name in enumerate(order):
            node = flat_nodes[name]
            if isinstance(node, (nir.Input, nir.Output)):
                layers.append((name, None, False))
                continue
            hk_name = f"n{idx}"
            if isinstance(node, nir.LIF):
                mod = _AlignedLIF(node, name=hk_name)
                param_overrides[mod.core.module_name] = {"beta": mod.beta_arr}
                init_states[name] = mod.initial_state(batch_size)
                layers.append((name, mod, True))
            elif isinstance(node, nir.IF):
                mod = _AlignedIF(node, name=hk_name)
                init_states[name] = mod.initial_state(batch_size)
                layers.append((name, mod, True))
            elif isinstance(node, nir.LI):
                mod = _AlignedLI(node, name=hk_name)
                param_overrides[mod.core.module_name] = {"beta": mod.beta_arr}
                init_states[name] = mod.initial_state(batch_size)
                layers.append((name, mod, True))
            elif isinstance(node, nir.CubaLIF):
                mod = _AlignedCuBaLIF(node, name=hk_name)
                param_overrides[mod.core.module_name] = {
                    "alpha": mod.alpha_arr,
                    "beta": mod.beta_arr,
                }
                init_states[name] = mod.initial_state(batch_size)
                layers.append((name, mod, True))
            elif isinstance(node, nir.Linear):
                w = np.asarray(node.weight, dtype=np.float32)  # (out, in)
                mod = hk.Linear(
                    w.shape[0],
                    with_bias=False,
                    w_init=hk.initializers.Constant(w.T.copy()),
                    name=hk_name,
                )
                layers.append((name, mod, False))
            elif isinstance(node, nir.Affine):
                w = np.asarray(node.weight, dtype=np.float32)
                b = np.asarray(node.bias, dtype=np.float32)
                mod = hk.Linear(
                    w.shape[0],
                    with_bias=True,
                    w_init=hk.initializers.Constant(w.T.copy()),
                    b_init=hk.initializers.Constant(b.copy()),
                    name=hk_name,
                )
                layers.append((name, mod, False))
            elif isinstance(node, nir.Conv2d):
                w = np.asarray(node.weight, dtype=np.float32)  # OIHW -> HWIO
                w_hwio = np.ascontiguousarray(w.transpose((2, 3, 1, 0)))
                bias = getattr(node, "bias", None)
                has_bias = bias is not None
                if isinstance(node.padding, str):
                    pad = node.padding.upper()
                else:
                    p0, p1 = _pair(node.padding, 2)
                    pad = [(p0, p0), (p1, p1)]
                mod = hk.Conv2D(
                    output_channels=int(w.shape[0]),
                    kernel_shape=(int(w.shape[2]), int(w.shape[3])),
                    stride=tuple(_pair(node.stride, 2)),
                    rate=tuple(_pair(node.dilation, 2)),
                    padding=pad,
                    data_format="NCHW",
                    feature_group_count=int(getattr(node, "groups", None) or 1),
                    with_bias=has_bias,
                    w_init=hk.initializers.Constant(w_hwio),
                    b_init=(
                        hk.initializers.Constant(
                            np.asarray(bias, dtype=np.float32).reshape(-1, 1, 1)
                        )
                        if has_bias
                        else None
                    ),
                    name=hk_name,
                )
                layers.append((name, mod, False))
            elif isinstance(node, nir.SumPool2d):
                k = tuple(_pair(node.kernel_size, 2))
                s = tuple(_pair(node.stride, 2))
                mod = snn.SumPool(k, list(s), "VALID", channel_axis=1)
                layers.append((name, mod, False))
            elif isinstance(node, nir.Flatten):
                mod = hk.Flatten(preserve_dims=1)
                layers.append((name, mod, False))
            else:
                raise APIError(400, "graph-unsupported", f"spyx 不支持节点 {name}")

        def _step(states, x_t):
            h = x_t
            new_states = dict(states)
            out_step: Dict[str, Any] = {}
            v_step: Dict[str, Any] = {}
            for name, mod, is_rnn in layers:
                node = flat_nodes[name]
                if isinstance(node, (nir.Input, nir.Output)):
                    y = h
                elif is_rnn:
                    y, st = mod(h, states[name])
                    new_states[name] = st
                    if name in probe_set:
                        if isinstance(node, nir.CubaLIF):
                            v_val, _ = jnp.split(st, 2, axis=-1)
                        else:
                            v_val = st
                        v_step[name] = v_val.reshape(batch_size, -1)
                else:
                    y = mod(h)
                h = y
                if name in probe_set:
                    out_step[name] = y.reshape(batch_size, -1)
            return new_states, (out_step, v_step)

        # (1, T, ...) -> (T, 1, ...)
        x_time_major = jnp.swapaxes(x_seq, 0, 1)
        _, (outs_tm, vs_tm) = hk.scan(_step, init_states, x_time_major)
        outs = {k: jnp.swapaxes(v, 0, 1) for k, v in outs_tm.items()}
        vs = {k: jnp.swapaxes(v, 0, 1) for k, v in vs_tm.items()}
        return outs, vs

    transformed = hk.without_apply_rng(hk.transform(_snn_fn))
    in_node = flat_nodes[order[0]]
    in_shape = tuple(int(s) for s in np.asarray(in_node.input_type["input"]).reshape(-1))
    sample = jnp.zeros((1, 1) + in_shape, dtype=jnp.float32)
    params = transformed.init(jax.random.PRNGKey(0), sample)
    # 将 spyx.nn 核中初始化的 beta/alpha 覆写为由 NIR tau 与请求 dt 算出的精确值
    params = dict(params)
    for mod_key, overrides in param_overrides.items():
        if mod_key not in params:
            raise APIError(500, "internal", f"spyx 参数覆写键缺失: {mod_key}（现有: {list(params)}）")
        entry = dict(params[mod_key])
        for pk, pv in overrides.items():
            entry[pk] = jnp.asarray(pv, dtype=jnp.float32)
        params[mod_key] = entry
    return transformed, params


class SpyxBackend(Backend):
    name = "spyx"
    meta = META
    notes = META.notes

    def available(self) -> Tuple[bool, Optional[str]]:
        try:
            import spyx  # noqa: F401

            return True, None
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def version(self) -> Optional[str]:
        try:
            import importlib.metadata as im

            return im.version("spyx")
        except Exception:
            return None

    # ------------------------------------------------------------ check
    def check(self, graph: nir.NIRGraph) -> CheckResult:
        try:
            flat_nodes, flat_edges = _flatten_or_raise(graph)
        except APIError as exc:
            return CheckResult(ok=False, error=exc.message)
        violations = dict(_chain_violations(flat_nodes, flat_edges))

        supported: List[str] = []
        unsupported: List[UnsupportedNode] = []
        for name, node in flat_nodes.items():
            if name in violations:
                unsupported.append(
                    UnsupportedNode(
                        name, type(node).__name__, violations[name],
                        reason_code="unsupported.frameworkError",
                        reason_params={"detail": violations[name]},
                    )
                )
                continue
            if isinstance(node, (nir.Input, nir.Output)):
                continue
            reason = _check_node(node, dt=1e-3)
            if reason is None:
                supported.append(name)
            else:
                unsupported.append(
                    UnsupportedNode(
                        name, type(node).__name__, reason,
                        reason_code="unsupported.spyxTypeNotSupported"
                        if reason.startswith("spyx 后端不支持节点类型")
                        else "unsupported.frameworkError",
                        reason_params={"detail": reason},
                    )
                )
        ok = len(unsupported) == 0
        error = None if ok else (unsupported[0].reason if len(unsupported) == 1 else "存在不可执行的节点")
        return CheckResult(
            ok=ok,
            supported=supported,
            unsupported=unsupported,
            error=error,
            error_code=None if ok else (
                unsupported[0].reason_code if len(unsupported) == 1 else "check.hasUnsupportedNodes"
            ),
            error_params=None if ok else (
                unsupported[0].reason_params if len(unsupported) == 1 else None
            ),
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
        assert device == "cpu", "spyx 后端只跑 CPU（JAX_PLATFORMS=cpu）"
        _ = custom_sources
        import jax
        import jax.numpy as jnp

        flat_nodes, flat_edges = _flatten_or_raise(graph)
        violations = _chain_violations(flat_nodes, flat_edges)
        if violations:
            raise APIError(
                400,
                "graph-unsupported",
                "图形制不满足 spyx 线性链要求: "
                + "; ".join(f"{n}: {r}" for n, r in violations[:5]),
            )
        if len(data) != 1:
            raise APIError(
                400,
                "graph-unsupported",
                f"spyx 后端只支持单输入图（请求有 {len(data)} 个输入）",
            )
        for name, node in flat_nodes.items():
            if isinstance(node, (nir.Input, nir.Output)):
                continue
            reason = _check_node(node, dt=float(dt))
            if reason is not None:
                raise APIError(
                    400,
                    "graph-unsupported",
                    f"spyx 不支持节点 {name}（{type(node).__name__}）: {reason}",
                )

        order = _chain_order(flat_nodes, flat_edges)
        (input_name,) = data.keys()
        steps = int(data[input_name].shape[1])
        in_shape = tuple(
            int(s) for s in np.asarray(flat_nodes[input_name].input_type["input"]).reshape(-1)
        )
        x = jnp.asarray(
            np.ascontiguousarray(data[input_name].reshape((1, steps) + in_shape).astype(np.float32))
        )

        try:
            transformed, params = _build_chain_runner(flat_nodes, order, float(dt), list(probes))
            apply_fn = jax.jit(transformed.apply)
            outs_j, vs_j = apply_fn(params, x)
            if deadline is not None:
                jax.block_until_ready(outs_j)
            if deadline is not None and time.monotonic() > deadline:
                raise APIError(503, "busy", "仿真超过 timeout_s（含 jit 编译）")
        except APIError:
            raise
        except Exception as exc:
            raise APIError(
                400,
                "graph-unsupported",
                f"spyx 执行失败: {type(exc).__name__}: {exc}",
            ) from exc

        out_records: Dict[str, Dict[str, np.ndarray]] = {}
        for p in probes:
            arr = np.ascontiguousarray(np.asarray(outs_j[p], dtype=np.float32))
            entry: Dict[str, np.ndarray] = {"output": arr}
            if p in vs_j:
                entry["v"] = np.ascontiguousarray(np.asarray(vs_j[p], dtype=np.float32))
            if isinstance(flat_nodes[p], _SPIKING_TYPES):
                entry["spikes"] = arr
            out_records[p] = entry

        if info is not None:
            info["notes"] = self.notes
            info["note_code"] = self.meta.note_code
            info["note_params"] = dict(self.meta.note_params)
        return out_records


# 模块级实例（registry 加载器与 external_worker 都按约定取 BACKEND / META）
BACKEND = SpyxBackend()
