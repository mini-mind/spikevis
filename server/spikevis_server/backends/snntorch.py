"""snnTorch 后端适配（snntorch==1.0.0，语义对齐 NIR）。

使用 snnTorch 自身的神经元模块（snntorch.Leaky、snntorch.Synaptic），在适配层
按请求 dt 与 NIR 方程完整对齐：
- LIF：snn.Leaky(beta=1-dt/tau, threshold=v_thr-v_reset, reset_mechanism='zero',
  reset_delay=False)，输入经 (dt/tau)*(r*x + v_leak - v_reset) 缩放，状态
  u = v - v_reset（初值 v_leak - v_reset），上报膜电位换算回 NIR 原单位
  v = u + v_reset；
- IF：snn.Leaky(beta=1.0, threshold=v_thr-v_reset, reset_mechanism='zero',
  reset_delay=False)，输入乘 r*dt，初值 u = -v_reset（对应 v = 0），支持任意 r；
- CubaLIF：snn.Synaptic(alpha=1-dt/tau_syn, beta=1-dt/tau_mem, threshold=v_thr-v_reset,
  reset_mechanism='zero', reset_delay=False)，突触与膜电位偏置按 NIR 精确对齐，
  上报膜电位换算回 NIR 原单位；
- 发放判定：snnTorch 默认 ATan 代理梯度前向为 (mem - threshold > 0)，严格大于、
  每步最多 1 个脉冲、硬复位。

离散化：显式欧拉（beta = 1 - dt/tau，要求 dt <= tau）；与 reference 的精确指数解
保留真实离散化差异。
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
    name="snntorch",
    kind="framework",
    integration="official",
    discretization="euler",  # beta = 1 - dt/tau，按请求 dt 显式欧拉离散
    supports_custom=True,
    notes="snnTorch 神经元适配（Leaky / Synaptic），按请求 dt 与 NIR 语义对齐，显式欧拉离散化，膜电位以 NIR 原单位上报。",
    note_code="backend.snntorch.aligned",
)


def _node_shape(node: nir.NIRNode) -> tuple[int, ...]:
    ot = getattr(node, "output_type", None)
    if ot and ot.get("output") is not None:
        return tuple(int(s) for s in np.asarray(ot["output"]).reshape(-1))
    for attr in ("tau", "tau_mem", "r", "v_threshold"):
        if hasattr(node, attr):
            return tuple(int(s) for s in np.asarray(getattr(node, attr)).shape)
    return (1,)


class SnntorchLIFUnit(StepUnit):
    """snntorch.Leaky 对齐 NIR LIF（u = v - v_reset，初值 v_leak - v_reset）。"""

    def __init__(self, node: nir.LIF, dt: float, device: str):
        import snntorch as snn

        shape = _node_shape(node)
        tau64 = np.asarray(node.tau, dtype=np.float64).reshape(shape)
        if np.any(tau64 <= 0):
            raise ValueError("tau 必须为正")
        beta64 = 1.0 - float(dt) / tau64
        if np.any(beta64 < 0.0):
            raise ValueError(
                f"snntorch Leaky 要求 dt <= tau（实测 dt={dt} > min(tau)={tau64.min():.6g}，"
                "beta = 1 - dt/tau 为负会被 clamp 到 0）"
            )
        self.dt_over_tau = _t((float(dt) / tau64).astype(np.float32), device)
        self.r = _t(np.asarray(node.r, dtype=np.float32).reshape(shape), device)
        self.v_leak = _t(np.asarray(node.v_leak, dtype=np.float32).reshape(shape), device)
        self.v_reset = _t(np.asarray(node.v_reset, dtype=np.float32).reshape(shape), device)
        v_thr = _t(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape), device)
        self.bias_leak = self.v_leak - self.v_reset
        self.mod = snn.Leaky(
            beta=_t(beta64.astype(np.float32), device),
            threshold=v_thr - self.v_reset,
            reset_mechanism="zero",
            init_hidden=True,
            reset_delay=False,
        )
        self.reset()

    def step(self, x: torch.Tensor) -> torch.Tensor:
        inp = self.dt_over_tau * (self.r * x + self.bias_leak)
        return self.mod(inp)

    def get_v(self) -> Optional[torch.Tensor]:
        mem = getattr(self.mod, "mem", None)
        if torch.is_tensor(mem):
            return mem + self.v_reset
        return None

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.mod.mem = self.bias_leak.clone()


class SnntorchIFUnit(StepUnit):
    """snntorch.Leaky(beta=1.0) 对齐 NIR IF（v <- v + r*dt*x，初值 v = 0）。"""

    def __init__(self, node: nir.IF, dt: float, device: str):
        import snntorch as snn

        shape = _node_shape(node)
        self.r_dt = _t(
            (np.asarray(node.r, dtype=np.float64) * float(dt)).astype(np.float32).reshape(shape),
            device,
        )
        self.v_reset = _t(np.asarray(node.v_reset, dtype=np.float32).reshape(shape), device)
        v_thr = _t(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape), device)
        self.mod = snn.Leaky(
            beta=1.0,
            threshold=v_thr - self.v_reset,
            reset_mechanism="zero",
            init_hidden=True,
            reset_delay=False,
        )
        self.reset()

    def step(self, x: torch.Tensor) -> torch.Tensor:
        return self.mod(self.r_dt * x)

    def get_v(self) -> Optional[torch.Tensor]:
        mem = getattr(self.mod, "mem", None)
        if torch.is_tensor(mem):
            return mem + self.v_reset
        return None

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        # 初始膜电位 v=0 → 平移变量 u = -v_reset
        self.mod.mem = (-self.v_reset).clone()


class SnntorchCubaLIFUnit(StepUnit):
    """snntorch.Synaptic 对齐 NIR CubaLIF（含任意 r、w_in、v_leak、v_reset）。"""

    def __init__(self, node: nir.CubaLIF, dt: float, device: str):
        import snntorch as snn

        shape = _node_shape(node)
        tau_syn64 = np.asarray(node.tau_syn, dtype=np.float64).reshape(shape)
        tau_mem64 = np.asarray(node.tau_mem, dtype=np.float64).reshape(shape)
        if np.any(tau_syn64 <= 0) or np.any(tau_mem64 <= 0):
            raise ValueError("tau_syn 与 tau_mem 必须为正")
        alpha64 = 1.0 - float(dt) / tau_syn64
        beta64 = 1.0 - float(dt) / tau_mem64
        if np.any(alpha64 < 0.0) or np.any(beta64 < 0.0):
            raise ValueError(
                "snntorch Synaptic 要求 dt <= tau_syn 且 dt <= tau_mem（alpha/beta 须在 [0, 1] 内）"
            )
        dt_syn = _t((float(dt) / tau_syn64).astype(np.float32), device)
        dt_mem = _t((float(dt) / tau_mem64).astype(np.float32), device)
        r = _t(np.asarray(node.r, dtype=np.float32).reshape(shape), device)
        w_in = _t(np.asarray(node.w_in, dtype=np.float32).reshape(shape), device)
        v_leak = _t(np.asarray(node.v_leak, dtype=np.float32).reshape(shape), device)
        self.v_reset = _t(np.asarray(node.v_reset, dtype=np.float32).reshape(shape), device)
        v_thr = _t(np.asarray(node.v_threshold, dtype=np.float32).reshape(shape), device)
        self.u_init = v_leak - self.v_reset
        self.b_v = dt_mem * self.u_init
        self.in_bias = dt_syn * self.b_v
        self.in_scale = dt_syn * dt_mem * r * w_in
        self.mod = snn.Synaptic(
            alpha=_t(alpha64.astype(np.float32), device),
            beta=_t(beta64.astype(np.float32), device),
            threshold=v_thr - self.v_reset,
            reset_mechanism="zero",
            init_hidden=True,
            reset_delay=False,
        )
        self.reset()

    def step(self, x: torch.Tensor) -> torch.Tensor:
        return self.mod(self.in_bias + self.in_scale * x)

    def get_v(self) -> Optional[torch.Tensor]:
        mem = getattr(self.mod, "mem", None)
        if torch.is_tensor(mem):
            return mem + self.v_reset
        return None

    def is_spiking(self) -> bool:
        return True

    def reset(self) -> None:
        self.mod.syn = self.b_v.clone()
        self.mod.mem = self.u_init.clone()


class SnntorchBackend(OfficialTorchBackend):
    name = "snntorch"
    backend_module = "snntorch"
    backend_name_in_registry = "snntorch"
    meta = META

    _KNOWN_TYPES = (
        nir.Affine,
        nir.Linear,
        nir.Conv2d,
        nir.Flatten,
        nir.AvgPool2d,
        nir.IF,
        nir.LIF,
        nir.CubaLIF,
    )
    _CHECK_NOTE = "（snnTorch 映射不含该类型；运行期非神经元节点可退到通用 torch 实现）"

    def _make_unit(self, node: nir.NIRNode, dt: float, device: str) -> Optional[StepUnit]:
        if not isinstance(node, self._KNOWN_TYPES):
            return None
        if isinstance(node, nir.LIF):
            return SnntorchLIFUnit(node, dt, device)
        if isinstance(node, nir.IF):
            return SnntorchIFUnit(node, dt, device)
        if isinstance(node, nir.CubaLIF):
            return SnntorchCubaLIFUnit(node, dt, device)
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
        if isinstance(node, nir.AvgPool2d):
            return TorchPoolUnit(node, "avg", device)
        if isinstance(node, nir.Flatten):
            return ModuleUnit(torch.nn.Flatten(0, -1), spiking=False)
        return None


# 模块级实例（registry 加载器与 external_worker 都按约定取 BACKEND / META）
BACKEND = SnntorchBackend()
