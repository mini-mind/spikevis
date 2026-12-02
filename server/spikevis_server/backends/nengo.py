"""nengo 后端：自研 NIR 适配（2026-12-01 用户裁定自研，替换"不可用"占位）。

路线 B：为每类 NIR 神经元写一个 nengo.neurons.NeuronType 子类，交给
nengo.Simulator 按请求 dt 推进（Simulator 对自定义神经元就是按 dt 步进
调用 step）；step 内部用 **Nengo 内置 LIF 同款的离散化**（RC 电路精确指数
解，见 nengo.neurons.LIF.step 源码：voltage -= (J - voltage) * expm1(-dt/tau)），
而不是 reference 后端的"float64 预算衰减系数再转 float32 参与运算"管线。
NIR 官网的 nengo 示例（docs/examples/nengo/nir-conversion，只映射
Affine/LI/LIF）只参考了思路，映射是本模块完整重写的。

每类节点的翻译方式与已知不等价处（逐条）：

- **LIF** → 自定义 NIRLIFType（Ensemble(n_neurons=N, dimensions=N,
  encoders=单位阵, gain=1, bias=0)：J = 逐通道输入电流原样进入 step）。
  step 逐行照搬 Nengo 内置 LIF.step 的机制翻译回 NIR 单位：
  步内电流项 J_eff = v_leak + r*I；v -= (J_eff - v)*expm1(-dt/tau)（精确
  指数解）；发放判定 v > v_th（严格大于，Nengo 是归一化 v > 1）；发放后
  v = v_reset（Nengo 归一化复位到 0，等价于 v_leak；NIR 允许 v_reset
  任意，我们按 NIR）；输出 0/1（Nengo 内置输出 amplitude/dt，我们直接给
  NIR 管线通用的 0/1，方便跨后端对比）。
  **保留了 Nengo 的子步发放时刻机制**（内置 LIF.step 的招牌部分）：
  t_spike = dt + tau*log1p(-(v-v_th)/(J_eff-v_th))，写进 refractory_time
  状态，下一步按 delta_t = clip(dt - refractory_time, 0, dt) 取有效积分
  时长。**数学事实（探针已证）**：NIR 无不应期 ⇒ tau_ref=0 ⇒ t_spike ∈
  (0, dt] ⇒ 下一步 refractory_time-dt ≤ 0 ⇒ delta_t 恒等于 dt——记账
  写路径保持活性但不改变数值结果，此时 Nengo 的离散映射与 reference 的
  "步末硬复位、下一步整步积分"**数学上重合**（都是同一精确指数解）。
  与 reference 的实际差异只剩数值精度管线（nengo float64 一步一算对
  reference 的 float32 预算衰减系数，膜电位最大偏差 ~4e-7、恒流下发放
  步完全一致——这是"nengo 落点离参照最近"的跨后端对比结论本身）；
  Nengo 内置还有 min_voltage=0 的整流（负电压剪到 0），NIR 方程无电压
  下限，故不实现（对负输入，内置 LIF 会剪、我们不剪）。
- **LI** → 自定义 NIRLIType：同一精确指数解（无发放、无复位），输出即
  膜电位；初值 v_leak。数学上与 reference 同解，差异只剩 float64 对
  float32 管线的舍入（~1e-7 量级）。
- **I** → 自定义 NIRIType：v += r*I*dt（前向欧拉；Nengo 内置对无泄漏
  处理的同类写法见 SpikingRectifiedLinear.step 的 voltage += J*dt）；
  初值 0。v'=r*I 下欧拉精确，与 reference 差只剩舍入。
- **IF** → 自定义 NIRIFType：I 的更新 + 严格阈值 + 复位 v_reset，
  **每步至多记一个峰**（NIR 输出约定 0/1）。已知不等价：Nengo 内置
  SpikingRectifiedLinear 用 floor(voltage) 支持一步多峰，这里按 NIR 约定
  单峰判定；无子步记账（与 reference 同结构）。
- **CubaLI / CubaLIF** → 自定义双状态（voltage + current）类型：突触电流
  current -= (w_in*I - current)*expm1(-dt/tau_syn)——这正是 Nengo Lowpass
  突触的离散形式（nengo/synapses.py Lowpass：beta = -expm1(-dt/tau)），
  把"Cuba = LIF + Synapse(tau_syn) 线路"融合进一个神经元类型；膜电位用
  LIF 同款精确指数解。CubaLIF 复位只作用于 voltage 不作用于 current
  （NIR 语义），发放机制与 LIF 同（含子步记账）。
- **Linear/Affine/Scale/Flatten/Threshold/Delay/Conv1d/Conv2d/AvgPool2d/
  SumPool2d** → 与 brian2 后端同法：每步复用 reference 的纯 numpy 前向
  （形状规则与参照一致；神经元的函数不借用）。

图执行（波次骨架见 _mapped_exec.py）：每个波次建一个独立 nengo.Network +
nengo.Simulator（含该波次每节点一个 Ensemble；输入经 nengo.Node(闭包)
+ Connection(synapse=None) 喂入——Simulator 每步会 Reset 集群输入信号，
直接写信号会被冲掉，Node 输出函数在步内求值才是安全入口）。每步：置
各波次闭包输入 → wave_sim.step() → 直读神经元输出/膜电位信号
（model.sig[ens.neurons]["out"]/["voltage"]，SignalDict 返回的是活动缓冲，
optimize=False 保证信号不被优化器改道）→ 算依赖它们的后续无状态节点。
wave_sim.step() 会计入本波次每步一次，绝对时刻对动力学无影响（与
brian2 不动 defaultclock.t 同一道理）。

性能边界：Simulator 每波次构建一次（本机实测小图 ~7ms/波次——注意
max_rates_intercepts 不覆写时内置慢路径会把构建拖到 1.2s，见基类注），
sim.step 每步每波次 ~0.02ms；适合神经元 ≤ 数千、步数 ≤ 数百的图。全程
CPU（nengo 无 GPU 路径）。

定标探针（2026-12-01，nengo==4.1.0，判据已写进 tests/test_nengo.py）：
- LIF tau=0.02、r=1、恒流 1.5、阈值 1、dt=1e-3、100 步：首步膜电位
  0.0731559（精确解值，与 reference 落盘值同），发放步 [21, 43, 65, 87]
  与 reference 完全一致（连续周期 21.97 步的整数对齐）；全程膜电位最大
  偏差 3.6e-7（float32 管线 vs float64 的舍入，出现在发放前累积段）；
- I 节点恒流：与 reference 最大偏差 1.7e-8（判据钉 1e-6，任务底线 1e-3）；
- LI 8.9e-7 / CubaLI 1.8e-7 / CubaLIF 6e-7 / IF 0（IF 两侧同为欧拉精确
  解，落盘 float32 后逐位一致）；
- sample.nir：lif v 最大偏差 2.2e-8（非零），output（发放经 Linear 读出）
  与 reference 逐位一致——"nengo 落点离参照最近"是本后端的对比结论；
- dt 减半方向（I=2.0、60ms/80ms 各自 dt 与各自 reference 对齐奇数步）：
  maxdev(dt=1e-3) = maxdev(dt=5e-4) = 1.192e-07——离散化是精确解，差
  不随 dt 收缩而是钉在 float32 精度地板上，方向判据写死为 d2 ≤ d1 且
  两侧 ≤ 1e-6、发放步在两种 dt 下都与 reference 一致（[13,27,41,55]）。
"""

from __future__ import annotations

import importlib.metadata
from typing import Any, Dict, List, Optional, Tuple

import nengo
import nir
import numpy as np
from nengo.neurons import settled_firingrate

from ..contracts import BackendMeta
from ..errors import APIError
from ..graphplan import ExecutionPlan
from ._mapped_exec import MappedBackend
from ._numpy_router import _feat_shape, _gather_inputs

F32 = np.float32

_NOTES = (
    "自研 NIR 适配：神经元按 NIR 方程写成 nengo NeuronType 子类，用 Nengo "
    "内置 LIF 同款的精确指数解离散化（含子步发放时刻记账，tau_ref=0），"
    "由 nengo.Simulator 按请求 dt 推进；LIF 复位到 v_reset（NIR）而非内置"
    "的归一化 0；Cuba 系融合 Lowpass(tau_syn) 同款离散；无状态节点走 numpy "
    "路由；全程 CPU，适合神经元 ≤ 数千、步数 ≤ 数百。"
)

META = BackendMeta(
    name="nengo",
    kind="framework",
    integration="mapped",
    discretization="exact",  # Nengo 内置 LIF 同款精确指数解（含子步记账，tau_ref=0）
    supports_custom=False,
    notes=_NOTES,
    note_code="backend.nengo.mapped",
)


def _flat64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(-1)


class _NIRNeuronBase(nengo.neurons.NeuronType):
    """自定义神经元公共基类：逐通道参数存实例属性（每个 NIR 节点一个实例），
    state 里的 voltage 一律是 NIR 单位的膜电位（初值按参照约定）。

    max_rates_intercepts：本后端增益/偏置显式给定（gain=1, bias=0）、
    无解码器，调参曲线不会被使用；内置实现会在 Ensemble 构建期走
    settled_firingrate 慢路径（每个集群白跑 ~10^5 次小步，实测把构建拖到
    1.2s），故返回零占位（构建器只把它们存进 model.params，不参与仿真）。
    rates：保留 Nengo 对未知类型的通用做法（settled_firingrate 跑 1s）
    如实实现，供确实有人查询 rates 时用——不在本后端的构建/执行路径上。
    """

    def max_rates_intercepts(self, gain, bias):
        n = int(np.asarray(gain).reshape(-1).size)
        return np.zeros(n), np.zeros(n)

    def rates(self, x, gain, bias):
        J = np.atleast_2d(self.current(x, gain, bias)).astype(np.float64)
        out = np.zeros_like(J)
        for i in range(J.shape[0]):
            state = self._fresh_state(J.shape[1], J.dtype)
            settled_firingrate(self.step, J[i], state, dt=0.001)
            out[i] = state["output"]
        return out

    def _fresh_state(self, n: int, dtype=None) -> Dict[str, np.ndarray]:
        """给 rates/settled_firingrate 用的临时状态（含 output 槽）。"""
        dtype = np.float64 if dtype is None else dtype
        state = self._initial_state(n, dtype)
        state["output"] = np.zeros(n, dtype=dtype)
        return state

    def _initial_state(self, n: int, dtype) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def make_state(self, n_neurons, rng=np.random, dtype=None):
        dtype = nengo.rc.float_dtype if dtype is None else dtype
        return self._initial_state(n_neurons, dtype)


class NIRIType(_NIRNeuronBase):
    """NIR I：无泄漏积分器。v += r*I*dt（前向欧拉，Nengo 内置无泄漏同款写法）。

    state: voltage（初值 0，与参照约定一致）。输出 = 膜电位（非发放型）。
    """

    state = {"voltage": 0.0}

    def __init__(self, r):
        super().__init__()
        self.r = _flat64(r)

    def _initial_state(self, n, dtype):
        return {"voltage": np.zeros(n, dtype=dtype)}

    def step(self, dt, J, output, voltage):
        voltage += self.r * J * dt
        output[:] = voltage


class NIRIFType(_NIRNeuronBase):
    """NIR IF：I 的更新 + 严格阈值 + 复位 v_reset，每步至多记一个峰。

    已知不等价：Nengo 内置 SpikingRectifiedLinear 用 floor(voltage) 支持一步
    多峰；NIR 输出约定 0/1，故单峰判定。无子步记账（与参照同结构）。
    """

    state = {"voltage": 0.0}

    def __init__(self, r, v_threshold, v_reset):
        super().__init__()
        self.r = _flat64(r)
        self.v_th = _flat64(v_threshold)
        self.v_reset = _flat64(v_reset)

    def _initial_state(self, n, dtype):
        return {"voltage": np.zeros(n, dtype=dtype)}

    def step(self, dt, J, output, voltage):
        voltage += self.r * J * dt
        spiked = voltage > self.v_th          # 严格大于（NIR/参照约定）
        output[:] = spiked                    # 0/1（NIR 约定，非内置的 1/dt）
        voltage[spiked] = self.v_reset[spiked]


class NIRLIType(_NIRNeuronBase):
    """NIR LI：RC 滤波，Nengo 同款精确指数解 v -= (J_eff - v)*expm1(-dt/tau)。

    J_eff = v_leak + r*I（步内恒定）。初值 v_leak。输出 = 膜电位。
    """

    state = {"voltage": 0.0}

    def __init__(self, tau, v_leak, r):
        super().__init__()
        self.tau = _flat64(tau)
        self.v_leak = _flat64(v_leak)
        self.r = _flat64(r)

    def _initial_state(self, n, dtype):
        return {"voltage": self.v_leak.astype(dtype).copy()}

    def step(self, dt, J, output, voltage):
        j_eff = self.v_leak + self.r * J
        voltage -= (j_eff - voltage) * np.expm1(-dt / self.tau)
        output[:] = voltage


class NIRLIFType(_NIRNeuronBase):
    """NIR LIF：Nengo 内置 LIF.step 的机制逐行翻译回 NIR 单位（含子步记账）。

    step 流程（对应 nengo/neurons.py LIF.step）：
    1. refractory_time -= dt；delta_t = clip(dt - refractory_time, 0, dt)
       （子步发放时刻记账；tau_ref=0 因 NIR 无不应期——见下"数学事实"）；
    2. voltage -= (J_eff - voltage) * expm1(-delta_t / tau)（精确指数解，
       J_eff = v_leak + r*I）；
    3. spiked = voltage > v_th（严格大于；内置是归一化 v > 1）；
    4. output = 0/1（内置输出 amplitude/dt；NIR 管线统一 0/1）；
    5. t_spike = dt + tau*log1p(-(v-v_th)/(J_eff-v_th))（内置同款，阈值
       归一化量换成 NIR 量），refractory_time[spiked] = t_spike；
    6. voltage[spiked] = v_reset（内置复位到归一化 0 == v_leak；NIR 允许
       v_reset 任意，按 NIR）。
    数学事实：tau_ref=0 时 t_spike ∈ (0, dt]，下一步 refractory_time-dt ≤ 0，
    delta_t 恒为 dt——记账机制不改变数值结果（等价于步末复位+整步积分，
    与 reference 数学重合）；保留它是内置机制的忠实移植。
    初值 v_leak（内置默认是 Uniform(0,1) 随机，这里按参照约定取确定值）。
    退化参数兜底（v_reset > v_th 等致分母 ≤ 0）：t_spike 按 dt 记（下一步
    不补积分），内置在此类参数下同样无定义。
    """

    state = {"voltage": 0.0, "refractory_time": 0.0}

    def __init__(self, tau, v_leak, r, v_threshold, v_reset):
        super().__init__()
        self.tau = _flat64(tau)
        self.v_leak = _flat64(v_leak)
        self.r = _flat64(r)
        self.v_th = _flat64(v_threshold)
        self.v_reset = _flat64(v_reset)

    def _initial_state(self, n, dtype):
        return {
            "voltage": self.v_leak.astype(dtype).copy(),
            "refractory_time": np.zeros(n, dtype=dtype),
        }

    def step(self, dt, J, output, voltage, refractory_time):
        tau = self.tau
        refractory_time -= dt
        delta_t = np.clip(dt - refractory_time, 0.0, dt)
        j_eff = self.v_leak + self.r * J
        voltage -= (j_eff - voltage) * np.expm1(-delta_t / tau)
        spiked = voltage > self.v_th          # 严格大于
        output[:] = spiked                    # 0/1
        v_sp = voltage[spiked]
        den = j_eff[spiked] - self.v_th[spiked]
        ok = den > 0
        t_spike = np.full(v_sp.shape, dt, dtype=np.float64)
        t_spike[ok] = dt + tau[spiked][ok] * np.log1p(
            -(v_sp[ok] - self.v_th[spiked][ok]) / den[ok]
        )
        voltage[spiked] = self.v_reset[spiked]
        refractory_time[spiked] = t_spike


class NIRCubeBase(_NIRNeuronBase):
    """Cuba 系公共：双状态（voltage + current），current 是突触低通。

    current 的离散形式与 nengo Lowpass 突触同款：
    current -= (w_in*I - current) * expm1(-dt/tau_syn)
    （等价于 NIR 的 i <- i*a_syn + w_in*I*(1-a_syn)，beta = 1-a = -expm1。）
    """

    state = {"voltage": 0.0, "current": 0.0}

    def __init__(self, tau_mem, tau_syn, v_leak, r, w_in):
        super().__init__()
        self.tau_mem = _flat64(tau_mem)
        self.tau_syn = _flat64(tau_syn)
        self.v_leak = _flat64(v_leak)
        self.r = _flat64(r)
        self.w_in = _flat64(w_in)

    def _initial_state(self, n, dtype):
        return {
            "voltage": self.v_leak.astype(dtype).copy(),
            "current": np.zeros(n, dtype=dtype),
        }

    def _update_current(self, dt, J, current):
        current -= (self.w_in * J - current) * np.expm1(-dt / self.tau_syn)

    def _update_voltage(self, dt, delta_t, voltage, current):
        j_eff = self.v_leak + self.r * current
        voltage -= (j_eff - voltage) * np.expm1(-delta_t / self.tau_mem)


class NIRCubeLIType(NIRCubeBase):
    """NIR CubaLI：低通突触电流 + RC 膜电位（无发放）。输出 = 膜电位。"""

    def step(self, dt, J, output, voltage, current):
        self._update_current(dt, J, current)
        self._update_voltage(dt, dt, voltage, current)
        output[:] = voltage


class NIRCubeLIFType(NIRCubeBase):
    """NIR CubaLIF：CubaLI + LIF 同款发放机制（含子步记账）。

    复位只作用于 voltage 不作用于 current（NIR 语义）。
    """

    state = {"voltage": 0.0, "current": 0.0, "refractory_time": 0.0}

    def _initial_state(self, n, dtype):
        state = super()._initial_state(n, dtype)
        state["refractory_time"] = np.zeros(n, dtype=dtype)
        return state

    def step(self, dt, J, output, voltage, current, refractory_time):
        self._update_current(dt, J, current)
        refractory_time -= dt
        delta_t = np.clip(dt - refractory_time, 0.0, dt)
        self._update_voltage(dt, delta_t, voltage, current)
        spiked = voltage > self.v_th          # 严格大于
        output[:] = spiked                    # 0/1
        v_sp = voltage[spiked]
        j_eff = self.v_leak + self.r * current
        den = j_eff[spiked] - self.v_th[spiked]
        ok = den > 0
        t_spike = np.full(v_sp.shape, dt, dtype=np.float64)
        t_spike[ok] = dt + self.tau_mem[spiked][ok] * np.log1p(
            -(v_sp[ok] - self.v_th[spiked][ok]) / den[ok]
        )
        voltage[spiked] = self.v_reset[spiked]   # 只复位 v，不动 current
        refractory_time[spiked] = t_spike

    def __init__(self, tau_mem, tau_syn, v_leak, r, w_in, v_threshold, v_reset):
        super().__init__(tau_mem, tau_syn, v_leak, r, w_in)
        self.v_th = _flat64(v_threshold)
        self.v_reset = _flat64(v_reset)


def _make_neuron_type(node: nir.NIRNode) -> nengo.neurons.NeuronType:
    """NIR 神经元节点 → 对应自定义 NeuronType 实例（逐通道参数原样带入）。"""
    if isinstance(node, nir.I):
        return NIRIType(node.r)
    if isinstance(node, nir.IF):
        return NIRIFType(node.r, node.v_threshold, node.v_reset)
    if isinstance(node, nir.LI):
        return NIRLIType(node.tau, node.v_leak, node.r)
    if isinstance(node, nir.LIF):
        return NIRLIFType(node.tau, node.v_leak, node.r,
                          node.v_threshold, node.v_reset)
    if isinstance(node, nir.CubaLI):
        return NIRCubeLIType(node.tau_mem, node.tau_syn, node.v_leak,
                             node.r, node.w_in)
    if isinstance(node, nir.CubaLIF):
        return NIRCubeLIFType(node.tau_mem, node.tau_syn, node.v_leak,
                              node.r, node.w_in,
                              node.v_threshold, node.v_reset)
    raise APIError(
        400, "unknown-node", f"nengo 后端未实现神经元类型 {type(node).__name__}"
    )


def _build_wave_sim(
    member_names: List[str],
    nodes: Dict[str, nir.NIRNode],
    dt: float,
    wave_idx: int,
    seed: int,
) -> Tuple[nengo.Simulator, Dict[str, Dict[str, np.ndarray]], Dict[str, Any]]:
    """一个波次 → 一个 Network + Simulator（含每节点 Ensemble、Node 喂入口）。

    返回 (sim, holders, sigs)：holders[name]["x"] 是喂入口数组（步前写入）；
    sigs[name] = (out_view_getter, v_view_getter)——SignalDict 返回活动缓冲
    本体，但按步现取不缓存引用（防优化器改道），getter 里现查。
    """
    holders: Dict[str, Dict[str, np.ndarray]] = {}
    ens_of: Dict[str, nengo.Ensemble] = {}
    with nengo.Network() as net:
        for name in member_names:
            node = nodes[name]
            n = int(np.prod(_feat_shape(node)))
            ntype = _make_neuron_type(node)
            holder = {"x": np.zeros(n, dtype=np.float64)}
            # 闭包按默认参绑定（防 lambda 晚绑定串门）
            nd = nengo.Node(output=lambda t, h=holder: h["x"], size_out=n)
            # dimensions=N + encoders=单位阵 + gain=1 + bias=0 ⇒ J = x 原样
            ens = nengo.Ensemble(
                n_neurons=n,
                dimensions=n,
                neuron_type=ntype,
                gain=np.ones(n),
                bias=np.zeros(n),
                encoders=np.eye(n),
            )
            nengo.Connection(nd, ens, synapse=None)
            holders[name] = holder
            ens_of[name] = ens
    sim = nengo.Simulator(
        net, dt=float(dt), seed=seed + wave_idx,
        progress_bar=False, optimize=False,
    )
    sigs: Dict[str, Any] = {}
    for name in member_names:
        neurons = ens_of[name].neurons
        sigs[name] = (
            lambda nr=neurons: sim.model.sig[nr]["out"],
            lambda nr=neurons: sim.model.sig[nr]["voltage"],
        )
    return sim, holders, sigs


# ---------------------------------------------------------------- 后端

class NengoBackend(MappedBackend):
    name = "nengo"
    notes = _NOTES
    meta = META

    # 本后端能执行的节点类型（与 brian2/reference 同表：nir 1.0.8 全部
    # 可序列化类型；Identity 未导出不可序列化，HTTP 边界不可能出现）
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
    _CPU_NOTE = "nengo 后端只跑 CPU（nengo 无 GPU 路径）"

    def available(self) -> Tuple[bool, Optional[str]]:
        try:
            import nengo  # noqa: F401

            return True, None
        except Exception as exc:  # 缺依赖不抛异常
            return False, f"nengo 不可用: {type(exc).__name__}: {exc}"

    def version(self) -> Optional[str]:
        try:
            return nengo.__version__
        except Exception:
            try:
                return importlib.metadata.version("nengo")
            except Exception:
                return None

    # ------------------------------------------------------------ 钩子

    def _pre_run(self, graph: nir.NIRGraph) -> None:
        # 先整图判定（P48：不支持就明确拒绝，不许静默错结果）
        check = self.check(graph)
        if not check.ok:
            bad = ", ".join(
                f"{u.node}({u.type}): {u.reason}" for u in check.unsupported
            )
            raise APIError(400, "graph-unsupported", f"存在不可执行的节点: {bad}")

    def _prepare(self, nodes, plan: ExecutionPlan, wave_members, max_wave, dt,
                 vstate):
        """每个波次一个 Simulator（构建一次，全程复用）。"""
        sims: Dict[int, Tuple[Any, Dict[str, Dict[str, np.ndarray]], Dict[str, Any]]] = {}
        for k in sorted(wave_members):
            sims[k] = _build_wave_sim(
                wave_members[k], nodes, dt, wave_idx=k, seed=20261201
            )
        return sims

    def _advance_wave(self, session, nodes, plan, members, k, t_i, cur, prev,
                      vstate, dt):
        if k not in session:
            return
        sim, holders, sigs = session[k]
        for name in members:
            x = _gather_inputs(name, nodes[name], plan, cur, prev)
            holders[name]["x"][...] = x.reshape(-1)
        sim.step()
        for name in members:
            shape = _feat_shape(nodes[name])
            out_get, v_get = sigs[name]
            z = np.asarray(sim.signals[out_get()], dtype=np.float32).reshape(shape)
            v = np.asarray(sim.signals[v_get()], dtype=np.float32).reshape(shape)
            vstate[name] = v
            cur[name] = z

    def _release(self, session) -> None:
        for _k, (sim, _h, _s) in session.items():
            try:
                sim.close()
            except Exception:
                pass


# 模块级实例（registry 加载器按约定取 BACKEND / META）
BACKEND = NengoBackend()
