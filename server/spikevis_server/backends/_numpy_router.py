"""mapped 族的共享 numpy 节点路由（内部共享库，不导出后端）。

这里是被 reference / brian2 / nengo / brainpy 四个 mapped 后端共用的纯
numpy 前向（语义按冻结的参照约定，逐字搬运自原 reference.py，一字未改）：

- 形状工具：_feat_shape / _input_shape；
- 入边收集：_gather_inputs（前向边读本步值，回边读上一步值，多入边求和，
  求和发生在节点的"输入形状"上）；
- 无状态节点前向：_apply_node（Linear/Affine/Scale/Flatten/Threshold/
  Delay/Conv/Pool；神经元分支只有 reference 自己用）；
- 延迟环形缓冲：_delay_steps / _make_delay_buffer（round(delay/dt) 银家
  舍入、负值按 0）；
- Conv/Pool：_pair / _conv_out_len / _conv_forward / _pool_forward
  （'same' 填充与 torch 语义的换算，冻结约定）；
- check 用静态校验：_static_shape_problem / _same_shape。

数值不变性纪律：本文件只允许逐字搬运与注释修改；任何求值顺序或浮点运算
的改动都会破坏跨后端逐位回归（tests/ 的差值断言与 pre/post 重构 npz 比对
是回归锚）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import nir
import numpy as np

from ..errors import APIError
from ..graphplan import ExecutionPlan

F32 = np.float32


def _feat_shape(node: nir.NIRNode) -> Tuple[int, ...]:
    """节点的逐步特征形状（去掉 batch/时间维后的形状）。"""
    out_type = node.output_type
    if out_type is None or out_type.get("output") is None:
        raise APIError(400, "bad-nir", f"节点 {node} 的输出形状未知（类型推断失败）")
    shape = tuple(int(s) for s in np.asarray(out_type["output"]).reshape(-1))
    if any(s <= 0 for s in shape):
        raise APIError(400, "bad-nir", f"节点 {node} 输出形状非法: {shape}")
    return shape


def _input_shape(node: nir.NIRNode) -> Tuple[int, ...]:
    """节点的逐步输入形状（去掉 batch/时间维后的形状）。"""
    it = getattr(node, "input_type", None)
    if it is None or it.get("input") is None:
        raise APIError(400, "bad-nir", f"节点 {node} 的输入形状未知")
    shape = tuple(int(s) for s in np.asarray(it["input"]).reshape(-1))
    if any(s <= 0 for s in shape):
        raise APIError(400, "bad-nir", f"节点 {node} 输入形状非法: {shape}")
    return shape


def _gather_inputs(
    name: str,
    node: nir.NIRNode,
    plan: ExecutionPlan,
    cur: Dict[str, np.ndarray],
    prev: Dict[str, np.ndarray],
) -> np.ndarray:
    """收集本节点入边值：前向边读本步值，回边读上一步值；多入边求和。

    注意求和发生在节点的"输入形状"上（Linear 的输入/输出形状可以不同）。
    """
    shape = _input_shape(node)
    total: Optional[np.ndarray] = None
    for src in sorted(plan.fwd_preds[name]):
        val = cur.get(src)
        if val is None:
            raise APIError(500, "internal", f"求值顺序错误：{src} -> {name}")
        total = val.astype(np.float32).copy() if total is None else total + val
    for src in sorted(plan.back_preds[name]):
        val = prev[src]
        total = val.astype(np.float32).copy() if total is None else total + val
    if total is None:
        total = np.zeros(shape, dtype=np.float32)  # 无入边的孤立节点喂零
    if total.shape != shape:
        raise APIError(
            400,
            "bad-nir",
            f"节点 {name} 入边形状 {tuple(total.shape)} 与输入形状 {shape} 不一致",
        )
    return np.ascontiguousarray(total, dtype=np.float32)


def _decay(dt: float, tau: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """a = exp(-dt/tau)：float64 算好再转 float32（冻结约定）。"""
    tau64 = np.asarray(tau, dtype=np.float64).reshape(shape)
    if np.any(tau64 <= 0):
        raise APIError(400, "bad-nir", "时间常数 tau 必须为正")
    return np.exp(-dt / tau64).astype(np.float32)


def _rise(dt: float, tau: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """(1 - a) = -expm1(-dt/tau)：输入电流项的精确积分权重，数值上比
    1 - a 稳（a 接近 1 时不丢精度）。同样 float64 算好转 float32。"""
    tau64 = np.asarray(tau, dtype=np.float64).reshape(shape)
    if np.any(tau64 <= 0):
        raise APIError(400, "bad-nir", "时间常数 tau 必须为正")
    return (-np.expm1(-dt / tau64)).astype(np.float32)


def _apply_node(
    name: str,
    node: nir.NIRNode,
    x: np.ndarray,
    vstate: Dict[str, np.ndarray],
    istate: Dict[str, np.ndarray],
    delay_buf: Dict[str, Tuple[np.ndarray, int, int]],
    dt: float,
) -> np.ndarray:
    """按冻结语义计算单节点，返回本步输出；膜电位/电流就地更新状态字典。"""
    shape = _feat_shape(node)
    if isinstance(node, nir.Output):
        return x
    if isinstance(node, nir.Linear):
        w = np.asarray(node.weight, dtype=np.float32)
        return np.ascontiguousarray((w @ x.reshape(-1)).reshape(shape))
    if isinstance(node, nir.Affine):
        w = np.asarray(node.weight, dtype=np.float32)
        b = np.asarray(node.bias, dtype=np.float32)
        return np.ascontiguousarray((w @ x.reshape(-1) + b).reshape(shape))
    if isinstance(node, nir.Scale):
        s = np.asarray(node.scale, dtype=np.float32).reshape(shape)
        return np.ascontiguousarray((x * s).astype(np.float32))
    if isinstance(node, nir.Flatten):
        return np.ascontiguousarray(x.reshape(shape))
    if isinstance(node, nir.Threshold):
        thr = np.asarray(node.threshold, dtype=np.float32).reshape(shape)
        return np.ascontiguousarray((x > thr).astype(np.float32))
    if isinstance(node, nir.Delay):
        buf, pos, size = delay_buf[name]
        if size == 0:
            return x  # 所有元素延迟都是 0：直通
        buf[pos] = x
        steps_per_elem = _delay_steps(node, dt)  # (shape,) int
        flat_idx = (pos - steps_per_elem.reshape(-1)) % size
        out = buf.reshape(size, -1)[flat_idx, np.arange(x.reshape(-1).size)]
        delay_buf[name] = (buf, (pos + 1) % size, size)
        return np.ascontiguousarray(out.reshape(shape).astype(np.float32))
    if isinstance(node, (nir.LI, nir.LIF)):
        decay = _decay(dt, node.tau, shape)
        rise = _rise(dt, node.tau, shape)
        r = np.asarray(node.r, dtype=np.float32).reshape(shape)
        v_leak = np.asarray(node.v_leak, dtype=np.float32).reshape(shape)
        v = v_leak + (vstate[name] - v_leak) * decay + r * x * rise
        if isinstance(node, nir.LI):
            vstate[name] = v.astype(np.float32)
            return np.ascontiguousarray(vstate[name])
        thr = np.asarray(node.v_threshold, dtype=np.float32).reshape(shape)
        v_reset = np.asarray(node.v_reset, dtype=np.float32).reshape(shape)
        z = (v > thr).astype(np.float32)          # 严格大于
        v = np.where(z > F32(0.5), v_reset, v).astype(np.float32)  # 硬复位
        vstate[name] = v
        return np.ascontiguousarray(z)
    if isinstance(node, nir.I):
        r = np.asarray(node.r, dtype=np.float32).reshape(shape)
        v = (vstate[name] + r * x * np.float32(dt)).astype(np.float32)
        vstate[name] = v
        return np.ascontiguousarray(v)
    if isinstance(node, nir.IF):
        r = np.asarray(node.r, dtype=np.float32).reshape(shape)
        v = (vstate[name] + r * x * np.float32(dt)).astype(np.float32)
        thr = np.asarray(node.v_threshold, dtype=np.float32).reshape(shape)
        v_reset = np.asarray(node.v_reset, dtype=np.float32).reshape(shape)
        z = (v > thr).astype(np.float32)
        v = np.where(z > F32(0.5), v_reset, v).astype(np.float32)
        vstate[name] = v
        return np.ascontiguousarray(z)
    if isinstance(node, (nir.CubaLI, nir.CubaLIF)):
        decay_syn = _decay(dt, node.tau_syn, shape)
        rise_syn = _rise(dt, node.tau_syn, shape)
        decay_mem = _decay(dt, node.tau_mem, shape)
        rise_mem = _rise(dt, node.tau_mem, shape)
        r = np.asarray(node.r, dtype=np.float32).reshape(shape)
        v_leak = np.asarray(node.v_leak, dtype=np.float32).reshape(shape)
        w_in = np.asarray(node.w_in, dtype=np.float32).reshape(shape)
        i_new = (istate[name] * decay_syn + w_in * x * rise_syn).astype(np.float32)
        v = (v_leak + (vstate[name] - v_leak) * decay_mem
             + r * i_new * rise_mem).astype(np.float32)
        if isinstance(node, nir.CubaLI):
            vstate[name] = v
            istate[name] = i_new
            return np.ascontiguousarray(v)
        thr = np.asarray(node.v_threshold, dtype=np.float32).reshape(shape)
        v_reset = np.asarray(node.v_reset, dtype=np.float32).reshape(shape)
        z = (v > thr).astype(np.float32)
        v = np.where(z > F32(0.5), v_reset, v).astype(np.float32)
        vstate[name] = v
        istate[name] = i_new  # 复位只作用于 v，不作用于 i
        return np.ascontiguousarray(z)
    if isinstance(node, nir.Conv1d):
        return _conv_forward(node, x, spatial_dims=1)
    if isinstance(node, nir.Conv2d):
        return _conv_forward(node, x, spatial_dims=2)
    if isinstance(node, nir.AvgPool2d):
        return _pool_forward(node, x, mode="avg")
    if isinstance(node, nir.SumPool2d):
        return _pool_forward(node, x, mode="sum")
    raise APIError(
        400, "unknown-node", f"reference 后端未实现节点类型 {type(node).__name__}"
    )


def _delay_steps(node: nir.Delay, dt: float) -> np.ndarray:
    """逐元素 round(delay/dt)，银行家舍入，负值按 0。"""
    delay = np.asarray(node.delay, dtype=np.float64)
    steps = np.rint(delay / float(dt)).astype(np.int64)
    return np.maximum(steps, 0)


def _make_delay_buffer(node: nir.Delay, dt: float, shape: Tuple[int, ...]) -> Tuple[np.ndarray, int, int]:
    """环形缓冲：size = 最大延迟步数 + 1（保证最老元素不被覆盖）。

    buf 形状 (size, *特征形状)；每步先写 x_t 到 buf[pos]，元素 i 读
    buf[(pos - d_i) mod size]。全零延迟时 size=0 表示直通。
    """
    n_max = int(_delay_steps(node, dt).max())
    if n_max <= 0:
        return np.zeros((1,), dtype=np.float32), 0, 0
    return np.zeros((n_max + 1, *shape), dtype=np.float32), 0, n_max + 1


# ---------------------------------------------------------------- Conv / Pool

def _pair(v: Any, ndim: int) -> List[int]:
    """把 int / 序列 / np 数组统一成长度 ndim 的 int 列表。"""
    if isinstance(v, (int, np.integer)):
        return [int(v)] * ndim
    arr = np.asarray(v).reshape(-1)
    if len(arr) == 1:
        return [int(arr[0])] * ndim
    return [int(a) for a in arr]


def _conv_out_len(n: int, per_side_padding: int, dilation: int, k: int, stride: int) -> int:
    """torch 卷积输出长度公式（padding 为单侧宽度）。"""
    return (n + 2 * per_side_padding - dilation * (k - 1) - 1) // stride + 1


def _conv_forward(node: Any, x: np.ndarray, spatial_dims: int) -> np.ndarray:
    """NIR Conv1d/Conv2d 的 numpy 前向（单步特征，float32 全程）。

    冻结约定：'same' 每维总填充 = dilation*(k-1)，输出 = ceil(n/stride)，
    左侧 floor(总填充/2)，右侧取余。
    """
    w = np.asarray(node.weight, dtype=np.float32)
    stride = _pair(node.stride, spatial_dims)
    dilation = _pair(node.dilation, spatial_dims)
    groups = int(getattr(node, "groups", None) or 1)
    in_shape = tuple(int(s) for s in np.asarray(node.input_type["input"]).reshape(-1))
    n = list(in_shape[1:])
    k = list(w.shape[2:])
    c_out = int(w.shape[0])
    is_same = isinstance(node.padding, str) and node.padding == "same"
    is_valid = isinstance(node.padding, str) and node.padding == "valid"

    pads_left: List[int] = []
    total_pad: List[int] = []
    out_len: List[int] = []
    for i in range(spatial_dims):
        if is_same:
            total = dilation[i] * (k[i] - 1)
            pads_left.append(total // 2)
            total_pad.append(total)
            out_len.append(-(-n[i] // stride[i]))  # ceil(n/stride)
        else:
            p = 0 if is_valid else _pair(node.padding, spatial_dims)[i]
            pads_left.append(p)
            total_pad.append(2 * p)
            out_len.append(_conv_out_len(n[i], p, dilation[i], k[i], stride[i]))

    feat_out = (c_out, *out_len)
    pad_spec = [(0, 0)] + [
        (pads_left[i], total_pad[i] - pads_left[i]) for i in range(spatial_dims)
    ]
    xp = np.pad(x.reshape(in_shape), pad_spec).astype(np.float32)

    # im2col 索引：输出位置 i*stride + pad_left + dilation*ik
    # torch 语义：y[i] = Σ_k W[k]·x_padded[i*stride + dilation*k]，
    # 左填充已经在 xp 里，窗口起点不再叠加 pads_left。
    idx = []
    for i in range(spatial_dims):
        positions = np.arange(out_len[i], dtype=np.int64) * stride[i]
        offsets = np.arange(k[i], dtype=np.int64) * dilation[i]
        idx.append(positions[:, None] + offsets[None, :])  # (out_i, k_i)

    if spatial_dims == 1:
        col = xp[:, idx[0]]  # (c_in, P, K)
    else:
        col = xp[:, idx[0][:, :, None, None], idx[1][None, None, :, :]]
        # (c_in, out0, k0, out1, k1) -> (c_in, P, K)
        col = col.transpose(0, 1, 3, 2, 4).reshape(
            in_shape[0], out_len[0] * out_len[1], k[0] * k[1]
        )
    P = col.shape[1]
    K = col.shape[2]
    cpg = in_shape[0] // groups  # 每组输入通道数
    cog = c_out // groups        # 每组输出通道数

    out = np.empty((P, c_out), dtype=np.float32)
    for g in range(groups):
        cg = col[g * cpg:(g + 1) * cpg]                    # (cpg, P, K)
        cg = cg.transpose(1, 0, 2).reshape(P, cpg * K)     # (P, cpg*K)
        wg = w[g * cog:(g + 1) * cog].reshape(cog, cpg * K)  # (cog, cpg*K)
        out[:, g * cog:(g + 1) * cog] = cg @ wg.T          # float32 矩阵乘

    y = out.T.reshape(feat_out).astype(np.float32)
    if getattr(node, "bias", None) is not None:
        y = y + np.asarray(node.bias, dtype=np.float32).reshape(c_out, *([1] * spatial_dims))
    return np.ascontiguousarray(y.astype(np.float32))


def _pool_forward(node: Any, x: np.ndarray, mode: str) -> np.ndarray:
    """AvgPool2d/SumPool2d。填充按零计入：avg 除数恒为核大小乘积。"""
    in_shape = tuple(int(s) for s in np.asarray(node.input_type["input"]).reshape(-1))
    k = _pair(node.kernel_size, 2)
    stride = _pair(node.stride, 2)
    pads = _pair(node.padding, 2)
    out_len = [
        _conv_out_len(in_shape[1 + i], pads[i], 1, k[i], stride[i]) for i in range(2)
    ]
    pad_spec = [(0, 0)] + [(pads[i], pads[i]) for i in range(2)]
    xp = np.pad(x.reshape(in_shape), pad_spec).astype(np.float32)
    # torch 池化语义：窗口从已填充图像的 i*stride 开始（padding 已在 xp 里）
    idx0 = np.arange(out_len[0], dtype=np.int64) * stride[0]
    idx1 = np.arange(out_len[1], dtype=np.int64) * stride[1]
    o0 = np.arange(k[0], dtype=np.int64)
    o1 = np.arange(k[1], dtype=np.int64)
    windows = xp[
        :,
        idx0[:, None, None, None] + o0[None, :, None, None],
        idx1[None, None, :, None] + o1[None, None, None, :],
    ]  # (c, out0, k0, out1, k1)
    s = windows.sum(axis=(2, 4), dtype=np.float32)
    if mode == "avg":
        y = s / np.float32(k[0] * k[1])  # 填充零也计入平均
    else:
        y = s
    feat_out = (in_shape[0], out_len[0], out_len[1])
    return np.ascontiguousarray(y.reshape(feat_out).astype(np.float32))


# ---------------------------------------------------------------- 静态校验

def _static_shape_problem(node: nir.NIRNode) -> Optional[str]:
    """check 用的逐节点形状/参数校验。返回原因字符串或 None。"""
    try:
        in_arr = np.asarray(node.input_type["input"]).reshape(-1)
        in_shape = tuple(int(s) for s in in_arr)
    except Exception:
        return "其他：input_type 缺失或非法"
    if any(s <= 0 for s in in_shape):
        return f"形状不匹配：input_type {in_shape} 含非正维度"
    try:
        if isinstance(node, (nir.LI, nir.LIF)):
            _same_shape(node.tau, node.r, node.v_leak, in_shape)
            if isinstance(node, nir.LIF):  # LI 没有 v_threshold/v_reset
                _same_shape(node.v_threshold, node.v_reset, in_shape)
        elif isinstance(node, (nir.CubaLI, nir.CubaLIF)):
            _same_shape(node.tau_syn, node.tau_mem, node.r, node.v_leak,
                        node.w_in, in_shape)
            if isinstance(node, nir.CubaLIF):  # CubaLI 没有 v_threshold/v_reset
                _same_shape(node.v_threshold, node.v_reset, in_shape)
        elif isinstance(node, nir.I):
            _same_shape(node.r, in_shape)
        elif isinstance(node, nir.IF):
            _same_shape(node.r, node.v_threshold, node.v_reset, in_shape)
        elif isinstance(node, nir.Threshold):
            _same_shape(node.threshold, in_shape)
        elif isinstance(node, nir.Scale):
            _same_shape(node.scale, in_shape)
        elif isinstance(node, nir.Delay):
            if not np.all(np.isfinite(np.asarray(node.delay))):
                return "其他：delay 含非有限值"
        elif isinstance(node, (nir.Linear, nir.Affine)):
            w = np.asarray(node.weight)
            if w.shape[-1] != int(np.prod(in_shape)):
                return (
                    f"形状不匹配：weight 末维 {w.shape[-1]} 与输入元素数 "
                    f"{int(np.prod(in_shape))} 不一致"
                )
        elif isinstance(node, (nir.Conv1d, nir.Conv2d)):
            ndim = 1 if isinstance(node, nir.Conv1d) else 2
            n = list(in_shape[1:])
            k = list(np.asarray(node.weight).shape[2:])
            stride = _pair(node.stride, ndim)
            dilation = _pair(node.dilation, ndim)
            is_same = isinstance(node.padding, str) and node.padding == "same"
            is_valid = isinstance(node.padding, str) and node.padding == "valid"
            out_len = []
            for i in range(ndim):
                if is_same:
                    out_len.append(-(-n[i] // stride[i]))
                else:
                    p = 0 if is_valid else _pair(node.padding, ndim)[i]
                    out_len.append(_conv_out_len(n[i], p, dilation[i], k[i], stride[i]))
            expect = (int(np.asarray(node.weight).shape[0]), *out_len)
            got = tuple(int(s) for s in np.asarray(node.output_type["output"]).reshape(-1))
            if got != expect:
                return f"形状不匹配：卷积输出应为 {expect}，类型推断为 {got}"
            w_shape = np.asarray(node.weight).shape
            c_in = int(w_shape[1]) * int(getattr(node, "groups", None) or 1)
            if c_in != in_shape[0]:
                return (
                    f"形状不匹配：weight 输入通道 {c_in} 与输入通道 {in_shape[0]} 不一致"
                )
        elif isinstance(node, (nir.AvgPool2d, nir.SumPool2d)):
            n = list(in_shape[1:])
            k = _pair(node.kernel_size, 2)
            stride = _pair(node.stride, 2)
            pads = _pair(node.padding, 2)
            out_len = [
                _conv_out_len(n[i], pads[i], 1, k[i], stride[i]) for i in range(2)
            ]
            expect = (in_shape[0], *out_len)
            got = tuple(int(s) for s in np.asarray(node.output_type["output"]).reshape(-1))
            if got != expect:
                return f"形状不匹配：池化输出应为 {expect}，类型推断为 {got}"
    except APIError as exc:
        return exc.message
    return None


def _same_shape(*arrays_and_shape) -> None:
    """断言每个参数数组的 shape 与末位的输入 shape 一致（比较 shape，不是值）。"""
    *arrays, shape = arrays_and_shape
    for arr in arrays:
        got = tuple(int(s) for s in np.asarray(arr).shape)
        if got != tuple(shape):
            raise APIError(
                400,
                "bad-nir",
                f"形状不匹配：参数形状 {got} 与输入形状 {tuple(shape)} 不一致",
            )
