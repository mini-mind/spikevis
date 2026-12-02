"""rockpool 后端适配（rockpool==3.1.0，torch 底座，语义对齐 NIR）。

使用 rockpool 自身的模块（LIFNeuronTorch、LIFTorch、LinearTorch），经共享逐步执行器
完成 NIR 语义对齐：
- LIF：LIFNeuronTorch(tau_mem=tau, threshold=v_thr, bias=(1-alpha)*v_leak, dt=dt,
  spike_generation_fn=严格单脉冲, max_spikes_per_dt=1.0)，输入乘 (1-alpha)*r，
  初值 vmem = v_leak，发放后对 vmem 硬复位到 v_reset；
- CubaLIF：LIFTorch(tau_mem=tau_mem, tau_syn=tau_syn, threshold=v_thr,
  bias=(1-alpha)*v_leak, has_rec=False, dt=dt, spike_generation_fn=严格单脉冲,
  max_spikes_per_dt=1.0)，输入按 ((1-beta)/beta)*(1-alpha)*r*w_in 缩放以对齐
  NIR 双指数精确解，初值 vmem = v_leak、isyn = 0，复位仅作用于 vmem；
- Linear / Affine：rockpool.nn.modules.torch.LinearTorch；
- LI 与 Conv/Pool/IF/Flatten 等不在 rockpool 支持范围内：check 报 unsupported，
  run 明确报 graph-unsupported（不静默兜底）。

离散化：精确指数解（alpha = exp(-dt/tau)），与 reference 同属精确指数解族。
"""

from __future__ import annotations

from typing import Optional

import nir
import numpy as np
import torch

from ..contracts import BackendMeta
from ._torch_exec import (
    F32,
    OfficialTorchBackend,
    StepUnit,
    _t,
)

META = BackendMeta(
    name="rockpool",
    kind="framework",
    integration="official",
    discretization="exact",  # alpha = exp(-dt/tau)，精确指数解
    supports_custom=False,
    notes=(
        "rockpool 神经元适配（LIFNeuronTorch / LIFTorch / LinearTorch），按请求 dt "
        "与 NIR 语义对齐（输入缩放、v_leak、单脉冲严格大于、硬复位到 v_reset），精确指数解离散化。"
    ),
    note_code="backend.rockpool.aligned",
)


def _node_shape(node: nir.NIRNode) -> tuple[int, ...]:
    ot = getattr(node, "output_type", None)
    if ot and ot.get("output") is not None:
        return tuple(int(s) for s in np.asarray(ot["output"]).reshape(-1))
    for attr in ("tau", "tau_mem", "r", "v_threshold"):
        if hasattr(node, attr):
            return tuple(int(s) for s in np.asarray(getattr(node, attr)).shape)
    return (1,)


class _StrictSingleSpikePWL(torch.autograd.Function):
    """rockpool spike_generation_fn 钩子：严格大于阈值（v > v_thr），每步最多 1 个脉冲。"""

    @staticmethod
    def forward(
        ctx,
        x,
        threshold=torch.tensor(1.0),
        window=torch.tensor(0.5),
        max_spikes_per_dt=torch.tensor(1.0),
    ):
        _ = (ctx, window, max_spikes_per_dt)
        return (x > threshold).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        _ = (ctx, grad_output)
        return None, None, None, None


class RockpoolLinearUnit(StepUnit):
    """rockpool.nn.modules.torch.LinearTorch 封装（支持 Linear 与 Affine）。"""

    def __init__(self, node: nir.NIRNode, device: str):
        from rockpool.nn.modules.torch import LinearTorch

        w = np.asarray(node.weight, dtype=np.float32)  # NIR (out, in)
        n_out, n_in = w.shape
        has_bias = isinstance(node, nir.Affine) and node.bias is not None
        kw = {
            "shape": (n_in, n_out),
            "weight": torch.as_tensor(w.T.copy(), dtype=F32),
            "has_bias": has_bias,
        }
        if has_bias:
            kw["bias"] = torch.as_tensor(
                np.asarray(node.bias, dtype=np.float32).reshape(n_out), dtype=F32
            )
        self.mod = LinearTorch(**kw).to(device)
        self.n_in = n_in
        self.out_shape = (n_out,)

    def step(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.mod(x.reshape(1, 1, self.n_in))
        return out.reshape(self.out_shape).to(F32)


class RockpoolLIFUnit(StepUnit):
    """rockpool LIFNeuronTorch 对齐 NIR LIF（精确指数解 + 硬复位）。"""

    def __init__(self, node: nir.LIF, dt: float, device: str):
        from rockpool.nn.modules.torch import LIFNeuronTorch

        shape = _node_shape(node)
        n = int(np.prod(shape))
        tau64 = np.asarray(node.tau, dtype=np.float64).reshape(n)
        if np.any(tau64 <= 0):
            raise ValueError("tau 必须为正")
        rise = (-np.expm1(-float(dt) / tau64)).astype(np.float32)
        r = np.asarray(node.r, dtype=np.float32).reshape(n)
        v_leak = np.asarray(node.v_leak, dtype=np.float32).reshape(n)
        v_thr = np.asarray(node.v_threshold, dtype=np.float32).reshape(n)
        v_reset = np.asarray(node.v_reset, dtype=np.float32).reshape(n)
        self.shape = shape
        self.n = n
        self.in_scale = _t((rise * r), device)
        self.v_leak = _t(v_leak, device)
        self.v_reset = _t(v_reset, device)
        self.mod = LIFNeuronTorch(
            shape=(n,),
            tau_mem=torch.as_tensor(tau64.astype(np.float32)),
            threshold=torch.as_tensor(v_thr),
            bias=torch.as_tensor((rise * v_leak).astype(np.float32)),
            dt=float(dt),
            spike_generation_fn=_StrictSingleSpikePWL,
            max_spikes_per_dt=1.0,
        ).to(device)
        self.reset()

    def step(self, x: torch.Tensor) -> torch.Tensor:
        inp = (self.in_scale * x.reshape(self.n)).reshape(1, 1, self.n)
        spk, _, _ = self.mod(inp)
        spk_flat = spk.reshape(self.n).to(F32)
        # LIFNeuronTorch 内部为减法复位，单步结束后按 NIR 对齐为硬复位到 v_reset
        self.mod.vmem = torch.where(spk_flat > 0.5, self.v_reset, self.mod.vmem)
        return spk_flat.reshape(self.shape)

    def get_v(self) -> Optional[torch.Tensor]:
        return self.mod.vmem.reshape(self.shape)

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.mod.reset_state()
        self.mod.vmem = self.v_leak.clone()


class RockpoolCubaLIFUnit(StepUnit):
    """rockpool LIFTorch 对齐 NIR CubaLIF（双指数精确解 + 硬复位）。"""

    def __init__(self, node: nir.CubaLIF, dt: float, device: str):
        from rockpool.nn.modules.torch import LIFTorch

        shape = _node_shape(node)
        n = int(np.prod(shape))
        tau_mem64 = np.asarray(node.tau_mem, dtype=np.float64).reshape(n)
        tau_syn64 = np.asarray(node.tau_syn, dtype=np.float64).reshape(n)
        if np.any(tau_mem64 <= 0) or np.any(tau_syn64 <= 0):
            raise ValueError("tau_mem 与 tau_syn 必须为正")
        beta_syn = np.exp(-float(dt) / tau_syn64)
        if np.any(beta_syn <= 1e-12):
            raise ValueError("dt / tau_syn 过大，rockpool LIFTorch 无法补偿突触输入衰减")
        rise_mem = (-np.expm1(-float(dt) / tau_mem64))
        rise_syn = (-np.expm1(-float(dt) / tau_syn64))
        r = np.asarray(node.r, dtype=np.float64).reshape(n)
        w_in = np.asarray(node.w_in, dtype=np.float64).reshape(n)
        v_leak = np.asarray(node.v_leak, dtype=np.float32).reshape(n)
        v_thr = np.asarray(node.v_threshold, dtype=np.float32).reshape(n)
        v_reset = np.asarray(node.v_reset, dtype=np.float32).reshape(n)
        # LIFTorch: isyn = beta*(isyn + inp), vmem = alpha*vmem + isyn + bias
        in_scale = ((rise_syn / beta_syn) * rise_mem * r * w_in).astype(np.float32)
        self.shape = shape
        self.n = n
        self.in_scale = _t(in_scale, device)
        self.v_leak = _t(v_leak, device)
        self.v_reset = _t(v_reset, device)
        self.mod = LIFTorch(
            shape=(n,),
            tau_mem=torch.as_tensor(tau_mem64.astype(np.float32)),
            tau_syn=torch.as_tensor(tau_syn64.astype(np.float32)),
            threshold=torch.as_tensor(v_thr),
            bias=torch.as_tensor((rise_mem * v_leak).astype(np.float32)),
            has_rec=False,
            dt=float(dt),
            spike_generation_fn=_StrictSingleSpikePWL,
            max_spikes_per_dt=1.0,
        ).to(device)
        self.reset()

    def step(self, x: torch.Tensor) -> torch.Tensor:
        inp = (self.in_scale * x.reshape(self.n)).reshape(1, 1, self.n)
        spk, _, _ = self.mod(inp)
        spk_flat = spk.reshape(self.n).to(F32)
        # 仅复位膜电位 vmem，不动突触电流 isyn（NIR 语义）
        self.mod.vmem = torch.where(spk_flat > 0.5, self.v_reset, self.mod.vmem)
        return spk_flat.reshape(self.shape)

    def get_v(self) -> Optional[torch.Tensor]:
        return self.mod.vmem.reshape(self.shape)

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.mod.reset_state()
        self.mod.vmem = self.v_leak.clone()


class RockpoolBackend(OfficialTorchBackend):
    name = "rockpool"
    backend_module = "rockpool"
    backend_name_in_registry = "rockpool"
    meta = META
    notes = META.notes

    _KNOWN_TYPES = (
        nir.Linear,
        nir.Affine,
        nir.LIF,
        nir.CubaLIF,
    )
    _CHECK_NOTE = "（rockpool 适配支持 Linear / Affine / LIF / CubaLIF）"
    _ALLOW_GENERIC_FALLBACK = False

    def _make_unit(self, node: nir.NIRNode, dt: float, device: str) -> Optional[StepUnit]:
        if not isinstance(node, self._KNOWN_TYPES):
            return None
        if isinstance(node, (nir.Linear, nir.Affine)):
            return RockpoolLinearUnit(node, device)
        if isinstance(node, nir.LIF):
            return RockpoolLIFUnit(node, dt, device)
        if isinstance(node, nir.CubaLIF):
            return RockpoolCubaLIFUnit(node, dt, device)
        return None


# 模块级实例（registry 加载器与 external_worker 都按约定取 BACKEND / META）
BACKEND = RockpoolBackend()
