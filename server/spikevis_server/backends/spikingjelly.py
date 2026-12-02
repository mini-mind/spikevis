"""spikingjelly 后端适配（spikingjelly==2.1.0，语义对齐 NIR）。

使用 spikingjelly 自身的神经元模块（neuron.LIFNode、IFNode、CUBALIFNode），
并在适配层完成 NIR 语义对齐：
- LIF：LIFNode(tau=tau/dt, decay_input=True, v_threshold=..., v_reset=...)，
  输入喂 r*x + (v_leak - v_reset)，初值显式置为 v_leak，支持任意 r 与
  v_leak != v_reset；tau/v_threshold/v_reset 须全库均匀且 tau/dt > 1.0
  （LIFNode 构造参数为标量 float，非均匀时 check 判不支持并给框架原因）；
- IF：IFNode(v_threshold=..., v_reset=...)，输入喂 r*dt*x，初值显式置为 0，
  支持任意 r；v_threshold/v_reset 须全库均匀；
- CubaLIF：CUBALIFNode(c_decay=1-dt/tau_syn, v_decay=1-dt/tau_mem, ...)，
  通过偏置平移对齐任意 r/w_in/v_leak/v_reset；tau_mem/tau_syn/v_threshold/v_reset
  须全库均匀且时间常数 >= dt；
- 发放判定：经 surrogate_function 参数传入严格大于阈值函数 (v - v_thr > 0)，
  每步最多 1 个脉冲、硬复位；
- 线性/卷积/池化层权重统一 float32（避免 float64 矩阵乘类型冲突）。

离散化：显式欧拉（每步 decay = 1 - dt/tau），与 reference 精确指数解保留真实
离散化差异。
"""

from __future__ import annotations

from typing import Optional

import nir
import numpy as np
import torch

from ..contracts import BackendMeta
from ._torch_exec import (
    F32,
    ModuleUnit,
    OfficialTorchBackend,
    StepUnit,
    TorchConvUnit,
    TorchPoolUnit,
    _t,
)

META = BackendMeta(
    name="spikingjelly",
    kind="framework",
    integration="official",
    discretization="euler",  # 每步 decay = 1 - dt/tau，按请求 dt 显式欧拉离散
    supports_custom=True,
    notes=(
        "spikingjelly 神经元适配（LIFNode / IFNode / CUBALIFNode），按请求 dt 与 NIR 语义对齐，"
        "显式欧拉（Euler）离散化（每步 decay = 1 - dt/tau）；tau/v_threshold/v_reset 须全库均匀且 tau > dt。"
    ),
    note_code="backend.spikingjelly.aligned",
)


def _node_shape(node: nir.NIRNode) -> tuple[int, ...]:
    ot = getattr(node, "output_type", None)
    if ot and ot.get("output") is not None:
        return tuple(int(s) for s in np.asarray(ot["output"]).reshape(-1))
    for attr in ("tau", "tau_mem", "r", "v_threshold"):
        if hasattr(node, attr):
            return tuple(int(s) for s in np.asarray(getattr(node, attr)).shape)
    return (1,)


def _uniform_float(arr: np.ndarray, field_name: str) -> float:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{field_name} must be finite")
    if not np.allclose(a, a[0], rtol=1e-6, atol=1e-9):
        raise ValueError(
            f"{field_name} must be uniform across neurons (spikingjelly scalar parameter)"
        )
    return float(a[0])


def _make_strict_heaviside():
    """严格大于阈值的替代梯度前向：(x > 0).to(x)（spikingjelly 默认 heaviside 为 >=）。"""
    from spikingjelly.activation_based import surrogate

    class _StrictHeaviside(surrogate.SurrogateFunctionBase):
        def __init__(self):
            super().__init__(alpha=1.0, spiking=True)

        @staticmethod
        def spiking_function(x: torch.Tensor, alpha: float) -> torch.Tensor:
            _ = alpha
            return (x > 0).to(x)

    return _StrictHeaviside()


class SpikingJellyLIFUnit(StepUnit):
    """spikingjelly.neuron.LIFNode 对齐 NIR LIF（支持任意 r 与 v_leak != v_reset）。"""

    def __init__(self, node: nir.LIF, dt: float, device: str):
        from spikingjelly.activation_based import neuron

        shape = _node_shape(node)
        tau_val = _uniform_float(node.tau, "nir.LIF.tau")
        tau_step = tau_val / float(dt)
        if not np.isfinite(tau_step) or tau_step <= 1.0:
            raise ValueError(
                f"nir.LIF.tau / dt must be finite and greater than 1.0 (got {tau_step})"
            )
        v_thr = _uniform_float(node.v_threshold, "nir.LIF.v_threshold")
        v_reset = _uniform_float(node.v_reset, "nir.LIF.v_reset")
        self.r = _t(np.asarray(node.r, dtype=np.float32).reshape(shape), device)
        self.v_leak = _t(np.asarray(node.v_leak, dtype=np.float32).reshape(shape), device)
        self.leak_shift = self.v_leak - float(v_reset)
        self.node_mod = neuron.LIFNode(
            tau=float(tau_step),
            decay_input=True,
            v_threshold=float(v_thr),
            v_reset=float(v_reset),
            surrogate_function=_make_strict_heaviside(),
            detach_reset=True,
            step_mode="s",
        )
        self.v_state: Optional[torch.Tensor] = None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        if self.v_state is None:
            self.v_state = self.v_leak.clone()
        inp = self.r * x + self.leak_shift
        (spk,), (self.v_state,) = self.node_mod.single_step_functional_forward(
            (inp,), (self.v_state,)
        )
        return spk

    def get_v(self) -> Optional[torch.Tensor]:
        return self.v_state

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.v_state = None


class SpikingJellyIFUnit(StepUnit):
    """spikingjelly.neuron.IFNode 对齐 NIR IF（支持任意 r 与 dt，初值 v=0）。"""

    def __init__(self, node: nir.IF, dt: float, device: str):
        from spikingjelly.activation_based import neuron

        shape = _node_shape(node)
        v_thr = _uniform_float(node.v_threshold, "nir.IF.v_threshold")
        v_reset = _uniform_float(node.v_reset, "nir.IF.v_reset")
        self.shape = shape
        self.device = device
        self.r_dt = _t(
            (np.asarray(node.r, dtype=np.float64) * float(dt)).astype(np.float32).reshape(shape),
            device,
        )
        self.node_mod = neuron.IFNode(
            v_threshold=float(v_thr),
            v_reset=float(v_reset),
            surrogate_function=_make_strict_heaviside(),
            detach_reset=True,
            step_mode="s",
        )
        self.v_state: Optional[torch.Tensor] = None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        if self.v_state is None:
            self.v_state = torch.zeros(self.shape, dtype=F32, device=self.device)
        (spk,), (self.v_state,) = self.node_mod.single_step_functional_forward(
            (self.r_dt * x,), (self.v_state,)
        )
        return spk

    def get_v(self) -> Optional[torch.Tensor]:
        return self.v_state

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.v_state = None


class SpikingJellyCubaLIFUnit(StepUnit):
    """spikingjelly.neuron.CUBALIFNode 对齐 NIR CubaLIF（支持任意 r/w_in/v_leak）。"""

    def __init__(self, node: nir.CubaLIF, dt: float, device: str):
        from spikingjelly.activation_based import neuron

        shape = _node_shape(node)
        tau_syn = _uniform_float(node.tau_syn, "nir.CubaLIF.tau_syn")
        tau_mem = _uniform_float(node.tau_mem, "nir.CubaLIF.tau_mem")
        if tau_syn < float(dt) or tau_mem < float(dt):
            raise ValueError("nir.CubaLIF time constants must be at least dt.")
        v_thr = _uniform_float(node.v_threshold, "nir.CubaLIF.v_threshold")
        v_reset = _uniform_float(node.v_reset, "nir.CubaLIF.v_reset")
        dt_syn = float(dt) / tau_syn
        dt_mem = float(dt) / tau_mem
        r = _t(np.asarray(node.r, dtype=np.float32).reshape(shape), device)
        w_in = _t(np.asarray(node.w_in, dtype=np.float32).reshape(shape), device)
        self.v_leak = _t(np.asarray(node.v_leak, dtype=np.float32).reshape(shape), device)
        self.b_v = float(dt_mem) * self.v_leak
        self.in_bias = float(dt_syn) * self.b_v
        self.in_scale = float(dt_syn * dt_mem) * r * w_in
        self.node_mod = neuron.CUBALIFNode(
            c_decay=float(1.0 - dt_syn),
            v_decay=float(1.0 - dt_mem),
            v_threshold=float(v_thr),
            v_reset=float(v_reset),
            surrogate_function=_make_strict_heaviside(),
        )
        self.v_state: Optional[torch.Tensor] = None
        self.c_state: Optional[torch.Tensor] = None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        if self.v_state is None:
            self.v_state = self.v_leak.clone()
            self.c_state = self.b_v.clone()
        inp = self.in_bias + self.in_scale * x
        (spk,), (self.v_state, self.c_state) = self.node_mod.single_step_functional_forward(
            (inp,), (self.v_state, self.c_state)
        )
        return spk

    def get_v(self) -> Optional[torch.Tensor]:
        return self.v_state

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.v_state = None
        self.c_state = None


class SpikingJellyBackend(OfficialTorchBackend):
    name = "spikingjelly"
    backend_module = "spikingjelly"
    backend_name_in_registry = "spikingjelly"
    meta = META

    _KNOWN_TYPES = (
        nir.Affine,
        nir.Linear,
        nir.Conv1d,
        nir.Conv2d,
        nir.AvgPool2d,
        nir.Flatten,
        nir.IF,
        nir.LIF,
        nir.CubaLIF,
    )
    _CHECK_NOTE = "（spikingjelly 映射不含该类型；运行期非神经元节点可退到通用 torch 实现）"

    def _make_unit(self, node: nir.NIRNode, dt: float, device: str) -> Optional[StepUnit]:
        from spikingjelly.activation_based import layer

        if not isinstance(node, self._KNOWN_TYPES):
            return None
        if isinstance(node, nir.LIF):
            return SpikingJellyLIFUnit(node, dt, device)
        if isinstance(node, nir.IF):
            return SpikingJellyIFUnit(node, dt, device)
        if isinstance(node, nir.CubaLIF):
            return SpikingJellyCubaLIFUnit(node, dt, device)
        if isinstance(node, nir.Affine):
            w = np.asarray(node.weight, dtype=np.float32)
            b = np.asarray(node.bias, dtype=np.float32)
            mod = layer.Linear(w.shape[-1], w.shape[-2], bias=True).to(device)
            mod.weight.data = torch.as_tensor(w, dtype=F32, device=device)
            mod.bias.data = torch.as_tensor(b, dtype=F32, device=device)
            return ModuleUnit(mod, spiking=False)
        if isinstance(node, nir.Linear):
            w = np.asarray(node.weight, dtype=np.float32)
            mod = layer.Linear(w.shape[-1], w.shape[-2], bias=False).to(device)
            mod.weight.data = torch.as_tensor(w, dtype=F32, device=device)
            return ModuleUnit(mod, spiking=False)
        if isinstance(node, nir.Conv1d):
            return TorchConvUnit(node, 1, device)
        if isinstance(node, nir.Conv2d):
            return TorchConvUnit(node, 2, device)
        if isinstance(node, nir.AvgPool2d):
            return TorchPoolUnit(node, "avg", device)
        if isinstance(node, nir.Flatten):
            return ModuleUnit(torch.nn.Flatten(0, -1), spiking=False)
        return None


# 模块级实例（registry 加载器与 external_worker 都按约定取 BACKEND / META）
BACKEND = SpikingJellyBackend()
