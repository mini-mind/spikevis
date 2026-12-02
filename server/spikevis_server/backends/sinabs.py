"""Sinabs 后端适配（sinabs==2.0.3，语义对齐 NIR）。

使用 sinabs 自身的神经元层（sinabs.layers.LIF、IAF、ExpLeak），并在适配层
完成 NIR 语义对齐：
- LIF：tau_mem = tau / dt（秒→步数）、norm_input=True（alpha=exp(-dt/tau)，
  输入乘 1-alpha）、min_v_mem=None、输入喂 r*x + v_leak、初值 v_mem = v_leak；
- LI：ExpLeak(tau_mem=tau/dt, norm_input=True, min_v_mem=None)，输入喂
  r*x + v_leak，初值 v_mem = v_leak；
- IF：IAF(min_v_mem=None)，输入喂 r*dt*x，初值 v_mem = 0；
- 发放与复位：通过 sinabs 公开的 spike_fn 与 reset_fn 参数，对齐为单脉冲
  严格大于阈值（v > v_threshold，每步最多 1 个脉冲）与硬复位到 v_reset
  （规避 sinabs 内置 MembraneReset 在不发放时误加 reset_value 的缺陷）。

离散化：精确指数解（alpha = exp(-dt/tau)），与 reference 同属精确指数解族。
"""

from __future__ import annotations

from typing import Callable, Optional, Union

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
    name="sinabs",
    kind="framework",
    integration="official",
    discretization="exact",  # alpha = exp(-dt/tau)，精确指数解
    supports_custom=True,
    notes="sinabs 神经元适配（LIF / IAF / ExpLeak），按请求 dt 换算 tau=tau/dt 与单脉冲硬复位对齐，精确指数解离散化。",
    note_code="backend.sinabs.aligned",
)


def _node_shape(node: nir.NIRNode) -> tuple[int, ...]:
    ot = getattr(node, "output_type", None)
    if ot and ot.get("output") is not None:
        return tuple(int(s) for s in np.asarray(ot["output"]).reshape(-1))
    for attr in ("tau", "r", "v_threshold"):
        if hasattr(node, attr):
            return tuple(int(s) for s in np.asarray(getattr(node, attr)).shape)
    return (1,)


def _make_strict_single_spike_cls():
    """sinabs 公开 spike_fn 钩子：严格大于阈值（v > v_thr），每步最多 1 个脉冲。"""
    from sinabs.activation import SingleSpike

    class _StrictSingleSpike(SingleSpike):
        required_states = ["v_mem"]

        @staticmethod
        def forward(
            ctx,
            v_mem: torch.Tensor,
            spike_threshold: Union[float, torch.Tensor],
            surrogate_grad_fn: Callable,
        ):
            ctx.save_for_backward(v_mem.clone())
            ctx.spike_threshold = spike_threshold
            ctx.surrogate_grad_fn = surrogate_grad_fn
            return (v_mem > spike_threshold).to(v_mem.dtype)

    return _StrictSingleSpike


class _HardResetFn:
    """sinabs 公开 reset_fn 钩子：仅对发放神经元硬复位到 v_reset。

    sinabs 2.0.3 内置 MembraneReset 写的是 v*(spikes==0) + reset_value，
    不发放时也会误加 reset_value；这里改用 torch.where 精确硬复位。
    """

    def __init__(self, v_reset: torch.Tensor):
        self.v_reset = v_reset

    def __call__(self, spikes: torch.Tensor, state: dict, spike_threshold):
        _ = spike_threshold
        new_state = state.copy()
        new_state["v_mem"] = torch.where(
            spikes > 0.5, self.v_reset.to(state["v_mem"].device), state["v_mem"]
        )
        return new_state


class SinabsNeuronUnit(StepUnit):
    """sinabs LIF / IAF / ExpLeak 对齐封装：输入补 (1, 1, *feat) 维，状态精确初始化。"""

    def __init__(
        self,
        module: torch.nn.Module,
        shape: tuple[int, ...],
        in_scale: torch.Tensor,
        in_bias: Optional[torch.Tensor],
        init_v: torch.Tensor,
        spiking: bool,
    ):
        self.module = module
        self.shape = shape
        self.in_scale = in_scale
        self.in_bias = in_bias
        self.init_v = init_v
        self.spiking = spiking
        self.reset()

    def step(self, x: torch.Tensor) -> torch.Tensor:
        cur = self.in_scale * x
        if self.in_bias is not None:
            cur = cur + self.in_bias
        xin = cur.reshape(1, 1, *self.shape).to(F32)
        out = self.module(xin)
        return out.reshape(self.shape).to(F32)

    def get_v(self) -> Optional[torch.Tensor]:
        v = getattr(self.module, "v_mem", None)
        if torch.is_tensor(v):
            return v.reshape(self.shape)
        return None

    def is_spiking(self) -> bool:
        return self.spiking

    def reset(self) -> None:
        self.module.init_state_with_shape((1, *self.shape))
        self.module.v_mem = self.init_v.reshape(1, *self.shape).clone()


class SinabsBackend(OfficialTorchBackend):
    name = "sinabs"
    backend_module = "sinabs"
    backend_name_in_registry = "sinabs"
    meta = META

    _KNOWN_TYPES = (
        nir.Affine,
        nir.Conv1d,
        nir.Conv2d,
        nir.LI,
        nir.IF,
        nir.LIF,
        nir.SumPool2d,
        nir.Flatten,
    )
    _CHECK_NOTE = "（sinabs 映射不含该类型；运行期非神经元节点可退到通用 torch 实现）"

    def _make_unit(self, node: nir.NIRNode, dt: float, device: str) -> Optional[StepUnit]:
        import sinabs.layers as sl

        if not isinstance(node, self._KNOWN_TYPES):
            return None
        if isinstance(node, nir.LIF):
            shape = _node_shape(node)
            tau64 = np.asarray(node.tau, dtype=np.float64).reshape(shape)
            if np.any(tau64 <= 0):
                raise ValueError("tau 必须为正")
            tau_steps = _t((tau64 / float(dt)).astype(np.float32), device)
            v_thr = _t(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape), device)
            v_reset = _t(np.asarray(node.v_reset, dtype=np.float32).reshape(shape), device)
            v_leak = _t(np.asarray(node.v_leak, dtype=np.float32).reshape(shape), device)
            r = _t(np.asarray(node.r, dtype=np.float32).reshape(shape), device)
            mod = sl.LIF(
                tau_mem=tau_steps,
                tau_syn=None,
                spike_threshold=v_thr,
                spike_fn=_make_strict_single_spike_cls(),
                reset_fn=_HardResetFn(v_reset.reshape(1, *shape)),
                min_v_mem=None,
                norm_input=True,
            ).to(device)
            return SinabsNeuronUnit(
                mod, shape=shape, in_scale=r, in_bias=v_leak, init_v=v_leak, spiking=True
            )
        if isinstance(node, nir.LI):
            shape = _node_shape(node)
            tau64 = np.asarray(node.tau, dtype=np.float64).reshape(shape)
            if np.any(tau64 <= 0):
                raise ValueError("tau 必须为正")
            tau_steps = _t((tau64 / float(dt)).astype(np.float32), device)
            v_leak = _t(np.asarray(node.v_leak, dtype=np.float32).reshape(shape), device)
            r = _t(np.asarray(node.r, dtype=np.float32).reshape(shape), device)
            mod = sl.ExpLeak(
                tau_mem=tau_steps,
                min_v_mem=None,
                norm_input=True,
            ).to(device)
            return SinabsNeuronUnit(
                mod, shape=shape, in_scale=r, in_bias=v_leak, init_v=v_leak, spiking=False
            )
        if isinstance(node, nir.IF):
            shape = _node_shape(node)
            r_dt = _t(
                (np.asarray(node.r, dtype=np.float64) * float(dt))
                .astype(np.float32)
                .reshape(shape),
                device,
            )
            v_thr = _t(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape), device)
            v_reset = _t(np.asarray(node.v_reset, dtype=np.float32).reshape(shape), device)
            zeros = torch.zeros(shape, dtype=F32, device=device)
            mod = sl.IAF(
                spike_threshold=v_thr,
                spike_fn=_make_strict_single_spike_cls(),
                reset_fn=_HardResetFn(v_reset.reshape(1, *shape)),
                min_v_mem=None,
            ).to(device)
            return SinabsNeuronUnit(
                mod, shape=shape, in_scale=r_dt, in_bias=None, init_v=zeros, spiking=True
            )
        if isinstance(node, nir.Affine):
            w = np.asarray(node.weight, dtype=np.float32)
            b = np.asarray(node.bias, dtype=np.float32)
            mod = torch.nn.Linear(w.shape[1], w.shape[0], bias=True).to(device)
            mod.weight.data = torch.as_tensor(w, dtype=F32, device=device)
            mod.bias.data = torch.as_tensor(b, dtype=F32, device=device)
            return ModuleUnit(mod, spiking=False)
        if isinstance(node, nir.Conv1d):
            return TorchConvUnit(node, 1, device)
        if isinstance(node, nir.Conv2d):
            return TorchConvUnit(node, 2, device)
        if isinstance(node, nir.SumPool2d):
            return TorchPoolUnit(node, "sum", device)
        if isinstance(node, nir.Flatten):
            return ModuleUnit(torch.nn.Flatten(0, -1), spiking=False)
        return None


# 模块级实例（registry 加载器与 external_worker 都按约定取 BACKEND / META）
BACKEND = SinabsBackend()
