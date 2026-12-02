"""norse 后端适配（norse==1.1.0，语义对齐 NIR）。

使用 norse 自身的神经元模块（LIFBoxCell、IAFCell、LIBoxCell），并在适配层
完成 NIR 语义对齐：
- 请求步长 dt 直接传给神经元单元；
- LIF：LIFBoxCell 显式欧拉 v ← v + (dt/tau)*(r*x + v_leak - v)，输入乘 r，
  传入 v_leak 与 v_reset，初值 v = v_leak，严格大于阈值（heaviside），硬复位；
- IF：IAFCell 配合输入缩放 r*dt*x 与 v_reset，初值 v = 0，严格大于，硬复位；
- CubaLIF：LIBoxCell（突触电流 v_leak=0）+ LIFBoxCell（膜电位 v_leak、v_reset），
  输入经 w_in 进突触、电流乘 r 进膜电位，复位只作用于 v 不动突触电流；
- Linear/Affine：float32 线性层（修复官方 Linear 映射维度颠倒与 dtype 问题）；
- Conv2d/SumPool2d/Flatten：按 NIR 形状与填充约定对齐。

离散化（norse/torch/functional/lif_box.py）：显式欧拉，与 reference 精确指数解
之间保留真实的离散化差异。
"""

from __future__ import annotations

from typing import Optional

import nir
import numpy as np
import torch

from ..contracts import BackendMeta
from ._numpy_router import _pair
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
    name="norse",
    kind="framework",
    integration="official",
    discretization="euler",  # LIFBoxCell: dv = dt * tau_mem_inv * (...)，显式欧拉
    supports_custom=True,
    notes="norse 神经元适配（LIFBoxCell / IAFCell / LIBoxCell），按请求 dt 与 NIR 语义对齐，显式欧拉离散化。",
    note_code="backend.norse.aligned",
)


def _node_shape(node: nir.NIRNode) -> tuple[int, ...]:
    ot = getattr(node, "output_type", None)
    if ot and ot.get("output") is not None:
        return tuple(int(s) for s in np.asarray(ot["output"]).reshape(-1))
    for attr in ("tau", "tau_mem", "r", "v_threshold"):
        if hasattr(node, attr):
            return tuple(int(s) for s in np.asarray(getattr(node, attr)).shape)
    return (1,)


class NorseLIFUnit(StepUnit):
    """norse LIFBoxCell 对齐 NIR LIF：输入乘 r，传入 v_leak / v_reset，初值 v_leak。"""

    def __init__(self, node: nir.LIF, dt: float, device: str):
        from norse.torch.module.lif_box import LIFBoxCell, LIFBoxParameters

        shape = _node_shape(node)
        tau64 = np.asarray(node.tau, dtype=np.float64).reshape(shape)
        if np.any(tau64 <= 0):
            raise ValueError("tau 必须为正")
        self.r = _t(np.asarray(node.r, dtype=np.float32).reshape(shape), device)
        self.v_leak = _t(np.asarray(node.v_leak, dtype=np.float32).reshape(shape), device)
        v_th = _t(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape), device)
        v_reset = _t(np.asarray(node.v_reset, dtype=np.float32).reshape(shape), device)
        tau_inv = _t((1.0 / tau64).astype(np.float32), device)
        self.cell = LIFBoxCell(
            LIFBoxParameters(
                tau_mem_inv=tau_inv,
                v_th=v_th,
                v_leak=self.v_leak,
                v_reset=v_reset,
            ),
            dt=float(dt),
        )
        self.state = None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        from norse.torch.functional.lif_box import LIFBoxFeedForwardState

        if self.state is None:
            self.state = LIFBoxFeedForwardState(v=self.v_leak.clone())
        z, self.state = self.cell(self.r * x, self.state)
        return z

    def get_v(self) -> Optional[torch.Tensor]:
        return self.state.v if self.state is not None else None

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.state = None


class NorseIFUnit(StepUnit):
    """norse IAFCell 对齐 NIR IF：输入乘 r*dt，传入 v_reset，初值强制为 0。"""

    def __init__(self, node: nir.IF, dt: float, device: str):
        from norse.torch.module.iaf import IAFCell, IAFParameters

        shape = _node_shape(node)
        self.r_dt = _t(
            (np.asarray(node.r, dtype=np.float64) * float(dt)).astype(np.float32).reshape(shape),
            device,
        )
        v_th = _t(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape), device)
        v_reset = _t(np.asarray(node.v_reset, dtype=np.float32).reshape(shape), device)
        self.shape = shape
        self.device = device
        self.cell = IAFCell(IAFParameters(v_th=v_th, v_reset=v_reset), dt=float(dt))
        self.state = None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        from norse.torch.functional.iaf import IAFFeedForwardState

        if self.state is None:
            # IAFCell 默认初值是 v_reset；NIR IF 约定初值为 0
            self.state = IAFFeedForwardState(
                v=torch.zeros(self.shape, dtype=F32, device=self.device)
            )
        z, self.state = self.cell(self.r_dt * x, self.state)
        return z

    def get_v(self) -> Optional[torch.Tensor]:
        return self.state.v if self.state is not None else None

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.state = None


class NorseCubaLIFUnit(StepUnit):
    """norse LIBoxCell + LIFBoxCell 对齐 NIR CubaLIF（突触 v_leak=0，膜电位含 v_leak/v_reset）。"""

    def __init__(self, node: nir.CubaLIF, dt: float, device: str):
        from norse.torch.module.leaky_integrator_box import LIBoxCell, LIBoxParameters
        from norse.torch.module.lif_box import LIFBoxCell, LIFBoxParameters

        shape = _node_shape(node)
        tau_syn64 = np.asarray(node.tau_syn, dtype=np.float64).reshape(shape)
        tau_mem64 = np.asarray(node.tau_mem, dtype=np.float64).reshape(shape)
        if np.any(tau_syn64 <= 0) or np.any(tau_mem64 <= 0):
            raise ValueError("tau_syn 与 tau_mem 必须为正")
        self.w_in = _t(np.asarray(node.w_in, dtype=np.float32).reshape(shape), device)
        self.r = _t(np.asarray(node.r, dtype=np.float32).reshape(shape), device)
        self.v_leak = _t(np.asarray(node.v_leak, dtype=np.float32).reshape(shape), device)
        self.zeros = torch.zeros(shape, dtype=F32, device=device)
        v_th = _t(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape), device)
        v_reset = _t(np.asarray(node.v_reset, dtype=np.float32).reshape(shape), device)
        self.synapse = LIBoxCell(
            LIBoxParameters(
                tau_mem_inv=_t((1.0 / tau_syn64).astype(np.float32), device),
                v_leak=self.zeros,
            ),
            dt=float(dt),
        )
        self.neuron = LIFBoxCell(
            LIFBoxParameters(
                tau_mem_inv=_t((1.0 / tau_mem64).astype(np.float32), device),
                v_th=v_th,
                v_leak=self.v_leak,
                v_reset=v_reset,
            ),
            dt=float(dt),
        )
        self.syn_state = None
        self.lif_state = None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        from norse.torch.functional.leaky_integrator_box import LIBoxState
        from norse.torch.functional.lif_box import LIFBoxFeedForwardState

        if self.syn_state is None:
            self.syn_state = LIBoxState(v=self.zeros.clone())
        if self.lif_state is None:
            self.lif_state = LIFBoxFeedForwardState(v=self.v_leak.clone())
        cur, self.syn_state = self.synapse(self.w_in * x, self.syn_state)
        z, self.lif_state = self.neuron(self.r * cur, self.lif_state)
        return z

    def get_v(self) -> Optional[torch.Tensor]:
        return self.lif_state.v if self.lif_state is not None else None

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.syn_state = None
        self.lif_state = None


class NorseBackend(OfficialTorchBackend):
    name = "norse"
    backend_module = "norse"
    backend_name_in_registry = "norse"
    meta = META

    _KNOWN_TYPES = (
        nir.Affine,
        nir.Linear,
        nir.Conv2d,
        nir.Flatten,
        nir.IF,
        nir.LIF,
        nir.CubaLIF,
        nir.SumPool2d,
    )
    _CHECK_NOTE = "（norse 映射不含该类型；运行期非神经元节点可退到通用 torch 实现）"

    def _make_unit(self, node: nir.NIRNode, dt: float, device: str) -> Optional[StepUnit]:
        if not isinstance(node, self._KNOWN_TYPES):
            return None
        if isinstance(node, nir.LIF):
            return NorseLIFUnit(node, dt, device)
        if isinstance(node, nir.IF):
            return NorseIFUnit(node, dt, device)
        if isinstance(node, nir.CubaLIF):
            return NorseCubaLIFUnit(node, dt, device)
        if isinstance(node, nir.Affine):
            w = np.asarray(node.weight, dtype=np.float32)
            b = np.asarray(node.bias, dtype=np.float32)
            mod = torch.nn.Linear(w.shape[1], w.shape[0], bias=True).to(device)
            mod.weight.data = torch.as_tensor(w, dtype=F32, device=device)
            mod.bias.data = torch.as_tensor(b, dtype=F32, device=device)
            return ModuleUnit(mod, spiking=False)
        if isinstance(node, nir.Linear):
            w = np.asarray(node.weight, dtype=np.float32)
            mod = torch.nn.Linear(w.shape[1], w.shape[0], bias=False).to(device)
            mod.weight.data = torch.as_tensor(w, dtype=F32, device=device)
            return ModuleUnit(mod, spiking=False)
        if isinstance(node, nir.Conv2d):
            return TorchConvUnit(node, 2, device)
        if isinstance(node, nir.SumPool2d):
            pads = _pair(node.padding, 2)
            if any(p != 0 for p in pads):
                return TorchPoolUnit(node, "sum", device)
            mod = torch.nn.LPPool2d(
                norm_type=1,
                kernel_size=tuple(_pair(node.kernel_size, 2)),
                stride=tuple(_pair(node.stride, 2)),
            )
            return ModuleUnit(mod, spiking=False)
        if isinstance(node, nir.Flatten):
            return ModuleUnit(torch.nn.Flatten(0, -1), spiking=False)
        return None


# 模块级实例（registry 加载器与 external_worker 都按约定取 BACKEND / META）
BACKEND = NorseBackend()
