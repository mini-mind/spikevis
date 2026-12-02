"""brainpy 后端：第二个"自写映射"后端（BrainPy 没有 NIR 适配器）。

注意：本模块只在独立环境 server/envs/brainpy/.venv 里 import（它依赖的
jax 版本与主环境互斥）；主环境经 ExternalProcessBackend 子进程调用它。

架构：混合执行（神经元动力学交给 BrainPy 自己的积分器，无状态节点用
numpy 路由）。
- 神经元节点（I/IF/LI/LIF/CubaLI/CubaLIF）：每个节点一组状态数组 +
  bp.odeint 积分函数。方程按 NIR 的连续形式书写：
  LI/LIF:  tau*v' = v_leak - v + r*I（I 即输入 x，按步内恒定电流直喂）
  Cuba 系: tau_mem*v' = v_leak - v + r*i;  tau_syn*i' = w_in*x - i
  I/IF:    v' = r*I
  发放判定 v > v_th（严格大于）、硬复位 v = v_reset（CubaLIF 只复位 v
  不复位 i），初值 LI/LIF/Cuba 系取 v_leak（i 取 0）、I/IF 取 0——与
  参照/brian2 后端的映射约定一致。
- 积分方法：显式固定 bp.odeint(method='euler')。探针（2026-12-01 实测）：
  brainpy 2.9 的 odeint 默认就是 euler（源码 _DEFAULT_DDE_METHOD='euler'，
  method=None 运行时解析为 Euler 类）；这里仍显式写死，不依赖默认值。
  离散化探针（判据跑前写死：LIF tau=0.02、r=1、恒流 1.5、阈值 1、
  dt=1e-3、100 步）：BrainPy euler 首步膜电位 0.075000，参照精确解
  0.073156（差 0.00184，一阶 euler 的 O(dt) 框架差，如实保留）；换成
  exp_auto 时首步 0.073156 与参照逐位一致。dt 减半差应变小（一阶收敛）。
- 无状态节点（Linear/Affine/Scale/Flatten/Threshold/Delay/Conv1d/Conv2d/
  AvgPool2d/SumPool2d）：每步复用 reference 后端的纯 numpy 前向（形状规则
  与参照一致；参照的神经元函数不复用）。
- 调度与 brian2 后端同款"波次"推进（骨架见 _mapped_exec.py，本模块只带
  神经元的积分推进）：波次 = 神经元在同一步内经前向边依赖其它神经元输出
  的深度；同波次的神经元只依赖更早波次的本步输出与回边的上一步输出。
  回边一步延迟，第 0 步读零。

性能边界：每步每个神经元节点一次 jitted 积分调用加一次 jax↔numpy 搬运，
适合神经元 ≤ 数千、步数 ≤ 数百的图；经子进程执行，首次启动需 import
brainpy/jax（冷启动约 2s）。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import brainpy as bp
import brainpy.math as bm
import nir
import numpy as np

from ..contracts import BackendMeta
from ..errors import APIError
from ..graphplan import ExecutionPlan
from ._mapped_exec import MappedBackend, _NEURON_TYPES, _SPIKING_TYPES
from ._numpy_router import _feat_shape, _gather_inputs

F32 = np.float32

# 显式固定的积分方法（brainpy 2.9 odeint 的默认值也是 euler，探针见文件头）
_INTEGRATOR_METHOD = "euler"

_NOTES = (
    "BrainPy 按自己的积分器离散（bp.odeint 显式固定 euler；2.9 默认即 euler），"
    "与参照的精确指数解有 O(dt) 框架差（首步 0.075 vs 0.0732，dt 减半差减半），"
    "差异如实保留；输入 x 按步内恒定电流直喂方程；回边一步延迟；无状态节点走"
    " numpy 路由；经独立环境子进程执行，首次启动约 2s。"
)

META = BackendMeta(
    name="brainpy",
    kind="framework",
    integration="external",  # 经独立环境子进程（主环境 jax 版本互斥）
    discretization="euler",  # bp.odeint 显式固定 euler
    supports_custom=False,
    notes=_NOTES,
    note_code="backend.brainpy.mapped",
    optional_env="brainpy",
)


# ---------------------------------------------------------------- 积分器

def _f32(x) -> Any:
    return bm.asarray(np.asarray(x, dtype=np.float32))


# 三类方程各建一个积分函数；常数（tau/r/v_leak/...）按运行参数传入，
# 一个 (kind, dt) 只编译一次，同 dt 的所有节点复用。
_INTEGRALS: Dict[Tuple[str, float], Any] = {}


def _integral(kind: str, dt: float) -> Any:
    key = (kind, float(dt))
    fn = _INTEGRALS.get(key)
    if fn is not None:
        return fn
    if kind == "i_if":
        @bp.odeint(method=_INTEGRATOR_METHOD, dt=dt)
        def fn(v, t, r, cur):
            return r * cur
    elif kind == "li_lif":
        @bp.odeint(method=_INTEGRATOR_METHOD, dt=dt)
        def fn(v, t, tau, v_leak, r, cur):
            return (v_leak - v + r * cur) / tau
    elif kind == "cuba":
        @bp.odeint(method=_INTEGRATOR_METHOD, dt=dt)
        def fn(v, i, t, tau_mem, tau_syn, v_leak, r, w_in, cur):
            dv = (v_leak - v + r * i) / tau_mem
            di = (w_in * cur - i) / tau_syn
            return dv, di
    else:
        raise APIError(400, "unknown-node", f"未知神经元积分类型 {kind}")
    _INTEGRALS[key] = fn
    return fn


def _neuron_step(name: str, node: nir.NIRNode, x: np.ndarray,
                 vstate: Dict[str, Any], istate: Dict[str, Any],
                 dt: float, t: float) -> Tuple[Any, Any]:
    """用 BrainPy 积分器推进一个神经元节点一步。

    返回 (cur 输出, 膜电位)。输出：发放型是 0/1 脉冲，其余是膜电位。
    膜电位记复位后的值（与参照/brian2 的探针约定一致）。
    """
    cur_in = _f32(x)
    if isinstance(node, (nir.I, nir.IF)):
        r = _f32(node.r)
        v = _integral("i_if", dt)(bm.asarray(vstate[name]), t, r, cur_in)
    elif isinstance(node, (nir.LI, nir.LIF)):
        tau = _f32(node.tau)
        v_leak = _f32(node.v_leak)
        r = _f32(node.r)
        v = _integral("li_lif", dt)(
            bm.asarray(vstate[name]), t, tau, v_leak, r, cur_in
        )
    elif isinstance(node, (nir.CubaLI, nir.CubaLIF)):
        tau_mem = _f32(node.tau_mem)
        tau_syn = _f32(node.tau_syn)
        v_leak = _f32(node.v_leak)
        r = _f32(node.r)
        w_in = _f32(node.w_in)
        v, i_new = _integral("cuba", dt)(
            bm.asarray(vstate[name]), bm.asarray(istate[name]), t,
            tau_mem, tau_syn, v_leak, r, w_in, cur_in,
        )
        istate[name] = np.asarray(i_new, dtype=np.float32).reshape(_feat_shape(node))
    else:
        raise APIError(
            400, "unknown-node", f"brainpy 后端未实现神经元类型 {type(node).__name__}"
        )
    v = bm.asarray(v)
    if isinstance(node, _SPIKING_TYPES):
        thr = _f32(node.v_threshold)
        v_reset = _f32(node.v_reset)
        z = v > thr                        # 严格大于
        v = bm.where(z, v_reset, v)        # 硬复位（Cuba 系不碰 i）
        out = z.astype(np.float32)
    else:
        out = v.astype(np.float32)
    vstate[name] = np.asarray(v, dtype=np.float32).reshape(_feat_shape(node))
    return out.reshape(_feat_shape(node)), vstate[name]


# ---------------------------------------------------------------- 后端

class BrainpyBackend(MappedBackend):
    name = "brainpy"
    notes = _NOTES
    meta = META

    # 本后端能执行的节点类型（决定 check 的"类型不支持"判定），与
    # brian2/reference 同表：nir 1.0.8 导出的全部可序列化类型。
    _TYPES = _NEURON_TYPES + (
        nir.Affine,
        nir.Linear,
        nir.Scale,
        nir.Flatten,
        nir.Input,
        nir.Output,
        nir.Delay,
        nir.Threshold,
        nir.Conv1d,
        nir.Conv2d,
        nir.AvgPool2d,
        nir.SumPool2d,
    )
    _CPU_NOTE = "brainpy 后端只跑 CPU（独立环境 JAX_PLATFORMS=cpu）"

    def available(self) -> Tuple[bool, Optional[str]]:
        try:
            import brainpy  # noqa: F401
            return True, None
        except Exception as exc:  # 缺依赖不抛异常
            return False, f"brainpy 不可用: {type(exc).__name__}: {exc}"

    def version(self) -> Optional[str]:
        try:
            import brainpy
            return brainpy.__version__
        except Exception:
            return None

    # ------------------------------------------------------------ 钩子

    def _prepare(self, nodes, plan: ExecutionPlan, wave_members, max_wave, dt,
                 vstate):
        """神经元初值（与参照一致：LI/LIF/Cuba 系 v_leak，I/IF 0；Cuba i=0）。

        vstate 是骨架贯穿主循环的同一个 dict，这里按参照约定填初值；
        istate（Cuba 系突触电流）由本会话自持。"""
        istate: Dict[str, np.ndarray] = {}
        for name, node in nodes.items():
            if isinstance(node, (nir.LI, nir.LIF, nir.CubaLI, nir.CubaLIF)):
                vstate[name] = np.asarray(node.v_leak, dtype=np.float32).reshape(
                    _feat_shape(node)
                )
            elif isinstance(node, (nir.I, nir.IF)):
                vstate[name] = np.zeros(_feat_shape(node), dtype=np.float32)
            if isinstance(node, (nir.CubaLI, nir.CubaLIF)):
                istate[name] = np.zeros(_feat_shape(node), dtype=np.float32)
        return {"istate": istate}

    def _advance_wave(self, session, nodes, plan, members, k, t_i, cur, prev,
                      vstate, dt):
        istate = session["istate"]
        t = t_i * float(dt)
        for name in members:
            x = _gather_inputs(name, nodes[name], plan, cur, prev)
            cur[name], _ = _neuron_step(
                name, nodes[name], x, vstate, istate, dt, t
            )


# 模块级实例（external_worker 约定：worker 找模块里的 BACKEND）
BACKEND = BrainpyBackend()
