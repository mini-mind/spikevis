"""brian2 后端：第一个"自写映射"后端（Brian2 没有官方 NIR 适配器）。

架构：混合执行（神经元交给 Brian2 自己的积分器，无状态节点用 numpy 路由）。
- 神经元节点（I/IF/LI/LIF/CubaLI/CubaLIF）：每节点一组 brian2.NeuronGroup，
  方程按 NIR 方程书写（LIF: tau*v' = v_leak - v + r*I；CubaLIF 双指数两变量；
  I/IF: v' = r*I），threshold 'v > v_th'（严格大于）、reset 'v = v_reset'
  （CubaLIF 复位只作用于 v，不作用于突触电流），初始 v 取 v_leak（I/IF 取 0，
  Cuba 系突触电流初始 0），与参照的初始条件约定一致。
- 无状态节点（Linear/Affine/Scale/Flatten/Threshold/Delay/Conv1d/Conv2d/
  AvgPool2d/SumPool2d）：每步复用 reference 后端的纯 numpy 前向（形状规则
  与参照一致；参照的神经元函数不复用）。
- 每 step 按"波次"推进（波次骨架见 _mapped_exec.py）：波次 = 神经元节点在
  同一步内经由前向边对其它神经元输出的依赖深度。wave k 的输入只依赖
  wave < k 的本步输出与回边的上一步输出，因此同一波次的神经元放进同一个
  brian2.Network 一起跑一步 net.run(dt)；跑完读出输出（发放=SpikeMonitor
  本步增量；膜电位=直接读组状态，复位后的值，与参照的探针约定一致），再
  算依赖它们的后续无状态节点与下一波次。每个波次一个 Network，一 step 内
  按波次顺序各 run 一次。

积分方法：显式固定 method='euler'。注意 Brian2 2.9 在不指定 method 时对
线性方程自动选 exact（精确指数解）——那会跟参照几乎逐位一致，失去跨后端
差异对比的意义；euler 是 Brian 自己的积分器，按请求 dt 离散，这就是它的
"框架语义"。差异如实保留（不做参照式修正）。

性能边界：codegen 固定 numpy（不用 cython 编译，模块级钉死）；net.run
每步每波次有固定开销（本机实测 ~30ms/波次），适合神经元 ≤ 数千、步数 ≤
数百的图；更大的图建议减小步数或分批。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import nir
import numpy as np

from brian2 import Network, NeuronGroup, SpikeMonitor, defaultclock, prefs, second

from ..contracts import BackendMeta
from ..errors import APIError
from ..graphplan import ExecutionPlan
from ._mapped_exec import MappedBackend
from ._numpy_router import _feat_shape, _gather_inputs

# ---- Brian2 全局配置（模块级固定；P49：进程级配置只在 import 时设一次）----
prefs.codegen.target = "numpy"             # 不用 cython 编译
prefs.logging.console_log_level = "error"  # 服务 stdout 是权威日志，别刷屏

F32 = np.float32

_NOTES = (
    "Brian2 按自己的数值积分方法（显式固定 euler；2.9 的自动选择对线性方程"
    "是 exact）与请求 dt 离散，与参照的精确解不同，差异如实保留；"
    "回边一步延迟；无状态节点走 numpy 路由；net.run 每步每波次有固定开销，"
    "适合神经元数 ≤ 数千、步数 ≤ 数百的图。"
)

META = BackendMeta(
    name="brian2",
    kind="framework",
    integration="mapped",
    discretization="euler",  # 显式固定 method='euler'
    supports_custom=False,
    notes=_NOTES,
    note_code="backend.brian2.mapped",
)


# ---------------------------------------------------------------- 方程构造

def _neuron_construction(node: nir.NIRNode, n_flat: int) -> Dict[str, Any]:
    """把 NIR 神经元节点翻成 NeuronGroup 构造参数（方程/阈值/复位/初值）。

    全部常数做成 per-neuron 的 (constant) 状态变量（支持逐元素参数数组），
    不走 namespace（避免与外部名字冲突的告警）。返回 dict 含
    eqs/threshold/reset/init_v/init_Is/spiking。
    """
    def arr(x) -> np.ndarray:
        return np.asarray(x, dtype=np.float64).reshape(-1)

    if isinstance(node, (nir.I, nir.IF)):
        eqs = (
            "dv/dt = r*Iin/second : 1\n"
            "Iin : 1\n"
            "r : 1 (constant)\n"
        )
        init_v = np.zeros(n_flat)
        threshold = reset = None
        params = {"r": arr(node.r)}
        if isinstance(node, nir.IF):
            eqs += "v_th : 1 (constant)\nv_reset : 1 (constant)\n"
            threshold = "v > v_th"
            reset = "v = v_reset"
            params["v_th"] = arr(node.v_threshold)
            params["v_reset"] = arr(node.v_reset)
        return {
            "eqs": eqs, "threshold": threshold, "reset": reset,
            "init_v": init_v, "init_Is": None,
            "spiking": isinstance(node, nir.IF), "params": params,
        }
    if isinstance(node, (nir.LI, nir.LIF)):
        eqs = (
            "dv/dt = (v_leak - v + r*Iin)/tau : 1\n"
            "Iin : 1\n"
            "tau : second (constant)\n"
            "v_leak : 1 (constant)\n"
            "r : 1 (constant)\n"
        )
        threshold = reset = None
        params = {
            "tau": arr(node.tau) * second,
            "v_leak": arr(node.v_leak),
            "r": arr(node.r),
        }
        if isinstance(node, nir.LIF):
            eqs += "v_th : 1 (constant)\nv_reset : 1 (constant)\n"
            threshold = "v > v_th"
            reset = "v = v_reset"
            params["v_th"] = arr(node.v_threshold)
            params["v_reset"] = arr(node.v_reset)
        return {
            "eqs": eqs, "threshold": threshold, "reset": reset,
            "init_v": arr(node.v_leak), "init_Is": None,
            "spiking": isinstance(node, nir.LIF), "params": params,
        }
    if isinstance(node, (nir.CubaLI, nir.CubaLIF)):
        # Brian 方程里 i 是保留名（神经元索引），突触电流改叫 Is
        eqs = (
            "dv/dt = (v_leak - v + r*Is)/tau_mem : 1\n"
            "dIs/dt = (w_in*Iin - Is)/tau_syn : 1\n"
            "Iin : 1\n"
            "tau_mem : second (constant)\n"
            "tau_syn : second (constant)\n"
            "v_leak : 1 (constant)\n"
            "r : 1 (constant)\n"
            "w_in : 1 (constant)\n"
        )
        threshold = reset = None
        params = {
            "tau_mem": arr(node.tau_mem) * second,
            "tau_syn": arr(node.tau_syn) * second,
            "v_leak": arr(node.v_leak),
            "r": arr(node.r),
            "w_in": arr(node.w_in),
        }
        if isinstance(node, nir.CubaLIF):
            eqs += "v_th : 1 (constant)\nv_reset : 1 (constant)\n"
            threshold = "v > v_th"
            reset = "v = v_reset"  # 复位只作用于 v，不作用于 Is
            params["v_th"] = arr(node.v_threshold)
            params["v_reset"] = arr(node.v_reset)
        return {
            "eqs": eqs, "threshold": threshold, "reset": reset,
            "init_v": arr(node.v_leak), "init_Is": np.zeros(n_flat),
            "spiking": isinstance(node, nir.CubaLIF), "params": params,
        }
    raise APIError(
        400, "unknown-node", f"brian2 后端未实现神经元类型 {type(node).__name__}"
    )


def _build_group(node: nir.NIRNode, spec: Dict[str, Any]) -> Tuple[Any, Any]:
    """按 spec 建 NeuronGroup（发放型再配一个 SpikeMonitor）。"""
    n_flat = int(np.asarray(spec["init_v"]).reshape(-1).size)
    kw: Dict[str, Any] = {"method": "euler"}
    if spec["threshold"] is not None:
        kw["threshold"] = spec["threshold"]
        kw["reset"] = spec["reset"]
    g = NeuronGroup(n_flat, spec["eqs"], **kw)
    g.v = spec["init_v"]
    if spec["init_Is"] is not None:
        g.Is = spec["init_Is"]
    for var, val in spec["params"].items():
        setattr(g, var, val)
    mon = SpikeMonitor(g) if spec["spiking"] else None
    return g, mon


# ---------------------------------------------------------------- 后端

class Brian2Backend(MappedBackend):
    name = "brian2"
    notes = _NOTES
    meta = META

    # 本后端能执行的节点类型（决定 check 的"类型不支持"判定）。
    # nir 1.0.8 导出的节点类型全覆盖（自写映射），未导出/序列化不支持的
    # 类型（如 ir.graph 里的 Identity）不在表里，check 会如实报 unsupported。
    _TYPES = (
        nir.Affine,
        nir.Linear,
        nir.Scale,
        nir.Flatten,
        nir.Input,
        nir.Output,
        nir.Delay,
        nir.Threshold,
        nir.I,
        nir.IF,
        nir.LI,
        nir.LIF,
        nir.CubaLI,
        nir.CubaLIF,
        nir.Conv1d,
        nir.Conv2d,
        nir.AvgPool2d,
        nir.SumPool2d,
    )

    def available(self) -> Tuple[bool, Optional[str]]:
        try:
            import brian2  # noqa: F401
            return True, None
        except Exception as exc:  # 缺依赖不抛异常
            return False, f"brian2 不可用: {type(exc).__name__}: {exc}"

    def version(self) -> Optional[str]:
        try:
            import brian2
            return brian2.__version__
        except Exception:
            return None

    # ------------------------------------------------------------ 神经元会话

    def _prepare(self, nodes, plan: ExecutionPlan, wave_members, max_wave, dt,
                 vstate):
        """每个波次一个 Network（含该波次的组与 SpikeMonitor）。"""
        defaultclock.dt = float(dt) * second
        # 不动 defaultclock.t（只读）：Clock 内部按整数时间步计 t，积分按 dt
        # 推进，绝对时刻不影响动力学；多次请求只是 t 继续累加，无漂移。
        groups: Dict[str, Any] = {}
        spike_mons: Dict[str, Any] = {}
        spike_seen: Dict[str, int] = {}
        wave_nets: Dict[int, Network] = {}
        for k, members in sorted(wave_members.items()):
            objs: List[Any] = []
            for name in members:
                n_flat = int(np.prod(_feat_shape(nodes[name])))
                spec = _neuron_construction(nodes[name], n_flat)
                g, mon = _build_group(nodes[name], spec)
                groups[name] = g
                objs.append(g)
                if mon is not None:
                    spike_mons[name] = mon
                    spike_seen[name] = 0
                    objs.append(mon)
            wave_nets[k] = Network(*objs)
        return {
            "groups": groups,
            "spike_mons": spike_mons,
            "spike_seen": spike_seen,
            "wave_nets": wave_nets,
        }

    def _advance_wave(self, session, nodes, plan, members, k, t_i, cur, prev,
                      vstate, dt):
        groups = session["groups"]
        spike_mons = session["spike_mons"]
        spike_seen = session["spike_seen"]
        wave_nets = session["wave_nets"]
        if k not in wave_nets:
            return
        # 先把整个波次的输入电流写好，再让同波次的组在同一个 Network 里
        # 一起跑一步（同一波次的组之间没有前向依赖）
        for name in members:
            x = _gather_inputs(name, nodes[name], plan, cur, prev)
            groups[name].Iin = x.reshape(-1).astype(np.float64)
        wave_nets[k].run(float(dt) * second)
        for name in members:
            shape = _feat_shape(nodes[name])
            v_now = np.asarray(groups[name].v[:], dtype=np.float32).reshape(shape)
            vstate[name] = v_now
            if name in spike_mons:
                mon = spike_mons[name]
                new_i = np.asarray(mon.i[spike_seen[name]:], dtype=np.int64)
                spike_seen[name] = int(mon.num_spikes)
                z = np.zeros(shape, dtype=np.float32).reshape(-1)
                z[new_i] = F32(1.0)
                cur[name] = z.reshape(shape)
            else:
                cur[name] = v_now


# 模块级实例（registry 加载器按约定取 BACKEND / META）
BACKEND = Brian2Backend()
