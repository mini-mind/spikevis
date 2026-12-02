"""torch 系后端共用基座（内部共享库，不导出后端）：逐图执行器、状态管理、
按拓扑序步进、回边一步延迟。

设计（统一 NIR 语义对齐层）：
- 图级语义（拓扑序、多输入求和、回边读上一步输出、探针记录）由本模块统一
  负责，与 reference 后端共用同一套 graphplan，保证两边排序与回边判定一致；
- 每个框架适配器（OfficialTorchBackend 子类）提供：
  1) `_make_unit(node, dt, device)`：用该框架自身的神经元/层类构造对齐 NIR
     语义的 StepUnit（dt 按请求生效、tau 秒→步数换算、r/v_leak/v_reset 按
     NIR 生效、每步最多 1 个脉冲、阈值比较严格大于、硬复位、膜电位换算回 NIR
     原单位）。框架表达不了该节点参数时抛出异常（绝不静默产出错误结果）；
     不在框架映射表里的非神经元节点返回 None，由执行器用 torch 通用实现；
  2) `_KNOWN_TYPES`：该框架映射覆盖的 NIR 节点类型集合（check 分类）；
     `_CHECK_NOTE`：check 原因里的框架说明尾巴（可选）。
- 神经元模块的状态由 StepUnit 自持；执行器每步只喂一步的张量。
- 优先级：HTTP custom 模块 > register_node_mapping 注册的映射 > 框架适配 >
  torch 通用实现（若后端允许）。
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import nir
import numpy as np
import torch

from ..contracts import Backend, CheckResult, UnsupportedNode
from ..errors import APIError
from ..graphplan import ExecutionPlan, flatten_graph
from .registry import node_mapping
from ._numpy_router import (
    _conv_out_len,
    _pair,
    _static_shape_problem,
)  # 形状公式与静态校验与 mapped 族共用（冻结约定，权威定义在 _numpy_router.py）

F32 = torch.float32

_NEURON_TYPES = (nir.I, nir.IF, nir.LI, nir.LIF, nir.CubaLI, nir.CubaLIF)
_GENERIC_NON_NEURON_TYPES = (
    nir.Linear,
    nir.Affine,
    nir.Scale,
    nir.Flatten,
    nir.Threshold,
    nir.Delay,
    nir.Conv1d,
    nir.Conv2d,
    nir.AvgPool2d,
    nir.SumPool2d,
)


# ---------------------------------------------------------------- StepUnit

class StepUnit:
    """单节点适配器统一接口：框架模块 + 内部状态自持。"""

    def step(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def get_v(self) -> Optional[torch.Tensor]:
        """本步膜电位快照；框架拿不到就返回 None（记录里就不带 v 键）。"""
        return None

    def is_spiking(self) -> bool:
        """输出是否为脉冲（决定 run 记录里是否带 spikes 键）。"""
        return False

    def reset(self) -> None:
        """清内部状态（跨请求复用执行器前调用）。"""


class ModuleUnit(StepUnit):
    """包裹一个"逐步调用"的 torch 模块。

    调用约定（兼容常见框架神经元）：
    - `mod(x)` 返回张量：每步直接调用；
    - 若返回 (张量, 其余)：视为有状态模块（如 norse cell 的 (y, state)），
      之后每步改为 `mod(x, state)` 调用并保存 state。
    - 模块自带 spikevis_get_v() 时用它取膜电位；否则找 .v / .mem 张量属性。
    """

    def __init__(self, module: torch.nn.Module, spiking: bool = True):
        self.module = module
        self.spiking = spiking
        self.state: Any = _UNSET

    def step(self, x: torch.Tensor) -> torch.Tensor:
        if self.state is _UNSET:
            out = self.module(x)
        else:
            out = self.module(x, self.state)
        if isinstance(out, tuple) and len(out) >= 1 and torch.is_tensor(out[0]):
            if len(out) == 1:
                return out[0]
            self.state = out[1] if len(out) == 2 else out[1:]
            return out[0]
        if self.state is _UNSET and isinstance(out, torch.Tensor):
            return out
        return out  # 非张量返回当错误处理交给上层

    def get_v(self) -> Optional[torch.Tensor]:
        getter = getattr(self.module, "spikevis_get_v", None)
        if callable(getter):
            v = getter()
            return v if torch.is_tensor(v) else None
        for attr in ("v", "mem"):
            v = getattr(self.module, attr, None)
            if torch.is_tensor(v):
                return v
        return None

    def is_spiking(self) -> bool:
        return self.spiking

    def reset(self) -> None:
        self.state = _UNSET
        for name in ("reset", "reset_states"):
            fn = getattr(self.module, name, None)
            if callable(fn):
                fn()
                break


_UNSET = object()


class CustomUnit(StepUnit):
    """用户经 HTTP custom 提供的模块（make(node, dt) -> torch.nn.Module）。

    契约：forward(x) → 本步输出，状态模块自持；可选 reset() 或
    _spikevis_state_reset() 在每轮 run 前被调用；可选 spikevis_get_v()
    返回膜电位张量。
    """

    def __init__(self, module: torch.nn.Module, node_name: str):
        if not isinstance(module, torch.nn.Module):
            raise APIError(
                400,
                "custom-invalid",
                f"节点 {node_name} 的 custom make() 必须返回 torch.nn.Module",
            )
        self.module = module
        self.node_name = node_name

    def step(self, x: torch.Tensor) -> torch.Tensor:
        out = self.module(x)
        if not torch.is_tensor(out):
            raise APIError(
                400, "custom-invalid",
                f"custom 模块 {self.node_name} 的 forward 必须返回张量",
            )
        return out

    def get_v(self) -> Optional[torch.Tensor]:
        getter = getattr(self.module, "spikevis_get_v", None)
        if callable(getter):
            v = getter()
            return v if torch.is_tensor(v) else None
        return None

    def is_spiking(self) -> bool:
        return bool(getattr(self.module, "spikevis_is_spiking", True))

    def reset(self) -> None:
        for name in ("_spikevis_state_reset", "reset"):
            fn = getattr(self.module, name, None)
            if callable(fn):
                fn()
                break


def build_custom_module(source: str, node: nir.NIRNode, dt: float, node_name: str):
    """执行用户源码，取 make(node, dt) -> torch.nn.Module。

    源码在受限命名空间里 exec（只给 torch/nir/numpy/math），
    定义 `make` 才合法。
    """
    namespace: Dict[str, Any] = {
        "torch": torch,
        "nir": nir,
        "np": np,
        "numpy": np,
        "math": math,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "__name__": "spikevis_custom",
    }
    try:
        exec(compile(source, f"<custom:{node_name}>", "exec"), namespace)
    except APIError:
        raise
    except Exception as exc:
        raise APIError(
            400, "custom-invalid",
            f"节点 {node_name} 的 custom 源码执行失败: {type(exc).__name__}: {exc}",
        ) from exc
    make = namespace.get("make")
    if not callable(make):
        raise APIError(
            400, "custom-invalid",
            f"节点 {node_name} 的 custom 源码必须定义 make(node, dt) -> torch.nn.Module",
        )
    try:
        module = make(node, dt)
    except APIError:
        raise
    except Exception as exc:
        raise APIError(
            400, "custom-invalid",
            f"节点 {node_name} 的 make(node, dt) 调用失败: {type(exc).__name__}: {exc}",
        ) from exc
    return module


# ---------------------------------------------------------------- torch 通用节点

def torch_default_step(node: nir.NIRNode, x: torch.Tensor, dt: float) -> torch.Tensor:
    """非神经元节点的 torch 通用实现（形状约定与 reference 一致）。"""
    shape = tuple(int(s) for s in np.asarray(node.output_type["output"]).reshape(-1))
    dev = x.device
    if isinstance(node, nir.Output):
        return x
    if isinstance(node, nir.Linear):
        w = torch.as_tensor(np.asarray(node.weight), dtype=F32, device=dev)
        return (w @ x.reshape(-1)).reshape(shape)
    if isinstance(node, nir.Affine):
        w = torch.as_tensor(np.asarray(node.weight), dtype=F32, device=dev)
        b = torch.as_tensor(np.asarray(node.bias), dtype=F32, device=dev)
        return (w @ x.reshape(-1) + b).reshape(shape)
    if isinstance(node, nir.Scale):
        s = torch.as_tensor(np.asarray(node.scale), dtype=F32, device=dev).reshape(shape)
        return (x * s).to(F32)
    if isinstance(node, nir.Flatten):
        return x.reshape(shape)
    if isinstance(node, nir.Threshold):
        thr = torch.as_tensor(np.asarray(node.threshold), dtype=F32, device=dev).reshape(shape)
        return (x > thr).to(F32)
    raise APIError(400, "unknown-node", f"torch 通用实现不支持 {type(node).__name__}")


class TorchDelayUnit(StepUnit):
    """Delay 节点的 torch 环形缓冲实现（逐元素 round(delay/dt)，同 reference）。"""

    def __init__(self, node: nir.Delay, dt: float, device: str):
        delay = np.asarray(node.delay, dtype=np.float64)
        steps = np.maximum(np.rint(delay / float(dt)).astype(np.int64), 0)
        self.steps = torch.as_tensor(steps.reshape(-1), dtype=torch.int64, device=device)
        self.n_max = int(steps.max())
        self.size = self.n_max + 1 if self.n_max > 0 else 0
        self.buf: Optional[torch.Tensor] = None
        self.pos = 0

    def step(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 0:
            return x
        flat = x.reshape(1, -1)
        if self.buf is None:
            self.buf = torch.zeros(
                (self.size, flat.shape[1]), dtype=F32, device=x.device
            )
        self.buf[self.pos] = flat[0]
        idx = (self.pos - self.steps) % self.size
        out = self.buf[idx, torch.arange(flat.shape[1], device=x.device)]
        self.pos = (self.pos + 1) % self.size
        return out.reshape(x.shape).to(F32)

    def reset(self) -> None:
        self.buf = None
        self.pos = 0


class TorchConvUnit(StepUnit):
    """Conv1d/Conv2d 的 torch 实现；'same' 填充按冻结约定手工算好再卷。"""

    def __init__(self, node: Any, spatial_dims: int, device: str):
        self.node = node
        self.spatial = spatial_dims
        w = torch.as_tensor(np.asarray(node.weight), dtype=F32)
        self.weight = w.to(device)
        self.stride = _pair(node.stride, spatial_dims)
        self.dilation = _pair(node.dilation, spatial_dims)
        self.groups = int(getattr(node, "groups", None) or 1)
        bias = getattr(node, "bias", None)
        self.bias = (
            None if bias is None else torch.as_tensor(np.asarray(bias), dtype=F32).to(device)
        )
        self.padding = node.padding
        it = getattr(node, "input_type", None) or {}
        if it.get("input") is not None:
            self.in_shape: Optional[Tuple[int, ...]] = tuple(
                int(s) for s in np.asarray(it["input"]).reshape(-1)
            )
        else:
            self.in_shape = None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        s = self.spatial
        in_shape = self.in_shape if self.in_shape is not None else tuple(int(d) for d in x.shape)
        n = list(in_shape[1:])
        k = list(self.weight.shape[2:])
        is_same = isinstance(self.padding, str) and self.padding == "same"
        is_valid = isinstance(self.padding, str) and self.padding == "valid"
        pads, out_len = [], []
        for i in range(s):
            if is_same:
                total = self.dilation[i] * (k[i] - 1)
                pads.append((total // 2, total - total // 2))
                out_len.append(-(-n[i] // self.stride[i]))
            else:
                p = 0 if is_valid else _pair(self.padding, s)[i]
                pads.append((p, p))
                out_len.append(_conv_out_len(n[i], p, self.dilation[i], k[i], self.stride[i]))
        # x 已是设备上的 float32 张量，直接重塑，不做 numpy 往返
        if s == 1:
            xt = x.reshape(in_shape)[None]  # (1, C, N)
            xt = torch.nn.functional.pad(xt, (pads[0][0], pads[0][1]))
            y = torch.nn.functional.conv1d(
                xt, self.weight, self.bias, stride=self.stride[0],
                padding=0, dilation=self.dilation[0], groups=self.groups,
            )
        else:
            xt = x.reshape(in_shape)[None]  # (1, C, H, W)
            xt = torch.nn.functional.pad(xt, (pads[1][0], pads[1][1], pads[0][0], pads[0][1]))
            y = torch.nn.functional.conv2d(
                xt, self.weight, self.bias, stride=self.stride,
                padding=0, dilation=self.dilation, groups=self.groups,
            )
        return y[0].to(F32)


class TorchPoolUnit(StepUnit):
    """AvgPool2d / SumPool2d 的 torch 实现。

    AvgPool2d 用 count_include_pad=True（填充零计入平均，与冻结约定一致）；
    SumPool2d 用 (avg * 核面积) 得到和。
    """

    def __init__(self, node: Any, mode: str, device: str):
        self.mode = mode
        it = getattr(node, "input_type", None) or {}
        if it.get("input") is not None:
            self.in_shape: Optional[Tuple[int, ...]] = tuple(
                int(s) for s in np.asarray(it["input"]).reshape(-1)
            )
        else:
            self.in_shape = None
        self.kernel = _pair(node.kernel_size, 2)
        self.stride = _pair(node.stride, 2)
        self.padding = _pair(node.padding, 2)
        self.device = device

    def step(self, x: torch.Tensor) -> torch.Tensor:
        in_shape = self.in_shape if self.in_shape is not None else tuple(int(d) for d in x.shape)
        xt = x.reshape(in_shape)[None].to(F32)
        y = torch.nn.functional.avg_pool2d(
            xt,
            kernel_size=tuple(self.kernel),
            stride=tuple(self.stride),
            padding=tuple(self.padding),
            count_include_pad=True,   # 填充零计入平均（除数恒为核面积）
        )
        if self.mode == "sum":
            y = y * float(self.kernel[0] * self.kernel[1])
        return y[0].to(F32)


# ---------------------------------------------------------------- 执行器

class TorchGraphExecutor:
    """共享逐步执行器：编译一次，喂 (1,T,·) 数据，吐探针记录。"""

    def __init__(
        self,
        graph: nir.NIRGraph,
        dt: float,
        device: str,
        unit_builder: Callable[[nir.NIRNode, float], Optional[StepUnit]],
        custom_sources: Optional[Dict[str, str]] = None,
    ):
        flat_nodes, flat_edges = flatten_graph(graph)
        # type_check=False：不在构造期重跑推断/校验；随后手动 infer_types()
        # 只补缺失的形状（已定义的 output_type 不会被覆写）
        self.graph_flat = nir.NIRGraph(
            nodes=dict(flat_nodes), edges=list(flat_edges), type_check=False
        )
        try:
            self.graph_flat.infer_types()
        except APIError:
            raise
        except Exception as exc:
            raise APIError(400, "bad-nir", f"图形状推断失败: {exc}") from exc
        self.plan = ExecutionPlan(self.graph_flat)
        self.nodes = self.graph_flat.nodes
        self.dt = dt
        self.device = device
        self.custom_sources = custom_sources or {}
        self.unit_builder = unit_builder
        self.units: Dict[str, StepUnit] = {}
        self._build_units()

    def _build_units(self) -> None:
        for name, node in self.nodes.items():
            if isinstance(node, (nir.Input, nir.Output)):
                continue
            if name in self.custom_sources:
                module = build_custom_module(
                    self.custom_sources[name], node, self.dt, name
                )
                self.units[name] = CustomUnit(module, name)
                continue
            override = node_mapping(getattr(self.unit_builder, "backend_name", ""), type(node))
            if override is not None:
                try:
                    module = override(node, self.dt)
                except APIError:
                    raise
                except Exception as exc:
                    raise APIError(
                        400, "node-convert-failed",
                        f"节点 {name}（{type(node).__name__}）经注册映射转换失败: "
                        f"{type(exc).__name__}: {exc}",
                    ) from exc
                self.units[name] = ModuleUnit(
                    module, spiking=isinstance(node, (nir.LIF, nir.IF, nir.CubaLIF))
                )
                continue
            try:
                unit = self.unit_builder(node, self.dt)
            except APIError:
                raise
            except Exception as exc:
                # 框架官方映射对该节点/参数不接受：如实报 400，带上框架原话
                raise APIError(
                    400, "node-convert-failed",
                    f"后端 {getattr(self.unit_builder, 'backend_name', '?')} 无法转换"
                    f"节点 {name}（{type(node).__name__}）: {type(exc).__name__}: {exc}",
                ) from exc
            if unit is not None:
                self.units[name] = unit
                continue
            # torch 通用兜底
            if isinstance(node, (nir.LI, nir.LIF)):
                self.units[name] = _GenericLIF(node, self.dt, self.device, cuba=False)
            elif isinstance(node, (nir.CubaLI, nir.CubaLIF)):
                self.units[name] = _GenericLIF(node, self.dt, self.device, cuba=True)
            elif isinstance(node, (nir.I, nir.IF)):
                self.units[name] = _GenericIF(node, self.dt, self.device)
            elif isinstance(node, nir.Delay):
                self.units[name] = TorchDelayUnit(node, self.dt, self.device)
            elif isinstance(node, nir.Conv1d):
                self.units[name] = TorchConvUnit(node, 1, self.device)
            elif isinstance(node, nir.Conv2d):
                self.units[name] = TorchConvUnit(node, 2, self.device)
            elif isinstance(node, nir.AvgPool2d):
                self.units[name] = TorchPoolUnit(node, "avg", self.device)
            elif isinstance(node, nir.SumPool2d):
                self.units[name] = TorchPoolUnit(node, "sum", self.device)
            else:
                # Linear/Affine/Scale/Flatten/Identity/Threshold 等纯张量节点
                # 不建 unit，逐步直接调 torch_default_step
                pass

    def feat_shape(self, name: str) -> Tuple[int, ...]:
        node = self.nodes[name]
        ot = node.output_type
        if ot is None or ot.get("output") is None:
            raise APIError(400, "bad-nir", f"节点 {name} 的输出形状未知")
        shape = tuple(int(s) for s in np.asarray(ot["output"]).reshape(-1))
        if any(s <= 0 for s in shape):
            raise APIError(400, "bad-nir", f"节点 {name} 输出形状非法: {shape}")
        return shape

    def run(
        self,
        data: Dict[str, np.ndarray],
        probes: List[str],
        deadline: Optional[float] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        steps = int(next(iter(data.values())).shape[1])
        for unit in self.units.values():
            unit.reset()

        cur: Dict[str, torch.Tensor] = {}
        prev: Dict[str, torch.Tensor] = {
            name: torch.zeros(self.feat_shape(name), dtype=F32, device=self.device)
            for name in self.nodes
        }
        data_t: Dict[str, torch.Tensor] = {}
        for name, arr in data.items():
            feat = self.feat_shape(name)
            data_t[name] = torch.as_tensor(
                arr.reshape((1, steps, *feat)), dtype=F32, device=self.device
            )

        rec: Dict[str, np.ndarray] = {}
        vrec: Dict[str, np.ndarray] = {}
        for p in probes:
            n_flat = int(np.prod(self.feat_shape(p)))
            rec[p] = np.zeros((1, steps, n_flat), dtype=np.float32)
            if p in self.units:
                vrec[p] = np.zeros((1, steps, n_flat), dtype=np.float32)

        for t in range(steps):
            if deadline is not None and time.monotonic() > deadline:
                raise APIError(503, "busy", f"仿真超过 timeout_s（在第 {t} 步中止）")
            cur = {}
            with torch.no_grad():
                for name in self.plan.order:
                    node = self.nodes[name]
                    if isinstance(node, nir.Input):
                        cur[name] = data_t[name][0, t]
                        continue
                    x = self._gather(name, cur, prev)
                    unit = self.units.get(name)
                    if unit is not None:
                        y = unit.step(x)
                    else:
                        y = torch_default_step(node, x, self.dt)
                    y = y.to(F32)
                    # 框架模块的输出秩可能与图声明不同（如 Flatten），元素数
                    # 一致时按声明形状归一；不一致才是真错误
                    declared = self.feat_shape(name)
                    if tuple(y.shape) != declared:
                        if y.numel() == int(np.prod(declared)):
                            y = y.reshape(declared)
                        else:
                            raise APIError(
                                400, "node-output-shape",
                                f"节点 {name} 输出形状 {tuple(y.shape)} 与图声明 "
                                f"{declared} 不一致（元素数也不同）",
                            )
                    cur[name] = y
            prev = cur
            for p in probes:
                rec[p][0, t] = cur[p].detach().cpu().numpy().reshape(-1).astype(np.float32)
                if p in vrec:
                    v = self.units[p].get_v()
                    if v is not None and torch.is_tensor(v):
                        vrec[p][0, t] = (
                            v.detach().cpu().numpy().reshape(-1).astype(np.float32)
                        )

        out: Dict[str, Dict[str, np.ndarray]] = {}
        for p in probes:
            entry: Dict[str, np.ndarray] = {"output": rec[p]}
            if p in vrec:
                entry["v"] = vrec[p]
            unit = self.units.get(p)
            if unit is not None and unit.is_spiking():
                entry["spikes"] = rec[p]
            out[p] = entry
        return out

    def _input_shape(self, name: str) -> Tuple[int, ...]:
        it = getattr(self.nodes[name], "input_type", None)
        if it is None or it.get("input") is None:
            raise APIError(400, "bad-nir", f"节点 {name} 的输入形状未知")
        shape = tuple(int(s) for s in np.asarray(it["input"]).reshape(-1))
        if any(s <= 0 for s in shape):
            raise APIError(400, "bad-nir", f"节点 {name} 输入形状非法: {shape}")
        return shape

    def _gather(self, name: str, cur: Dict[str, torch.Tensor], prev: Dict[str, torch.Tensor]) -> torch.Tensor:
        """收集入边值：求和发生在节点的输入形状上（Linear 输入≠输出）。"""
        shape = self._input_shape(name)
        total: Optional[torch.Tensor] = None
        for src in sorted(self.plan.fwd_preds[name]):
            val = cur.get(src)
            if val is None:
                raise APIError(500, "internal", f"求值顺序错误：{src} -> {name}")
            total = val if total is None else total + val
        for src in sorted(self.plan.back_preds[name]):
            val = prev[src]
            total = val if total is None else total + val
        if total is None:
            total = torch.zeros(shape, dtype=F32, device=self.device)
        if tuple(total.shape) != shape:
            raise APIError(
                400, "bad-nir",
                f"节点 {name} 入边形状 {tuple(total.shape)} 与输入形状 {shape} 不一致",
            )
        return total.to(F32)


class _GenericLIF(StepUnit):
    """LI/LIF/CubaLI/CubaLIF 的 torch 通用兜底实现（语义同 reference 后端）。

    精确解输入项乘 (1-a)（-expm1 算），I/IF 走 Euler v += R*x*dt。"""

    def __init__(self, node: Any, dt: float, device: str, cuba: bool):
        shape = tuple(int(s) for s in np.asarray(node.output_type["output"]).reshape(-1))
        self.shape = shape
        self.cuba = cuba
        self.spiking = isinstance(node, (nir.LIF, nir.CubaLIF))
        if cuba:
            self.decay_syn = _t(np.exp(-dt / np.asarray(node.tau_syn, np.float64)), device)
            self.rise_syn = _t(-np.expm1(-dt / np.asarray(node.tau_syn, np.float64)), device)
            self.decay_mem = _t(np.exp(-dt / np.asarray(node.tau_mem, np.float64)), device)
            self.rise_mem = _t(-np.expm1(-dt / np.asarray(node.tau_mem, np.float64)), device)
            self.w_in = _t(np.asarray(node.w_in, np.float32), device)
        else:
            self.decay = _t(np.exp(-dt / np.asarray(node.tau, np.float64)), device)
            self.rise = _t(-np.expm1(-dt / np.asarray(node.tau, np.float64)), device)
        self.r = _t(np.asarray(node.r, np.float32), device)
        self.v_leak = _t(np.asarray(node.v_leak, np.float32), device)
        self.spiking_threshold = None
        self.v_reset = None
        if self.spiking:
            self.spiking_threshold = _t(np.asarray(node.v_threshold, np.float32), device)
            self.v_reset = _t(np.asarray(node.v_reset, np.float32), device)
        self.v = self.v_leak.clone()
        self.i = torch.zeros(shape, dtype=F32, device=device) if cuba else None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        if self.cuba:
            self.i = (self.i * self.decay_syn + self.w_in * x * self.rise_syn).to(F32)
            v = (self.v_leak + (self.v - self.v_leak) * self.decay_mem
                 + self.r * self.i * self.rise_mem).to(F32)
        else:
            v = (self.v_leak + (self.v - self.v_leak) * self.decay
                 + self.r * x * self.rise).to(F32)
        if self.spiking:
            z = (v > self.spiking_threshold).to(F32)  # 严格大于
            v = torch.where(z > 0.5, self.v_reset, v).to(F32)  # 硬复位
        self.v = v
        return z if self.spiking else v

    def get_v(self) -> Optional[torch.Tensor]:
        return self.v

    def is_spiking(self) -> bool:
        return self.spiking

    def reset(self) -> None:
        self.v = self.v_leak.clone()
        if self.i is not None:
            self.i = torch.zeros_like(self.i)


class _GenericIF(StepUnit):
    """I/IF 的 torch 通用兜底（无衰减；初始 v=0；IF 严格大于+硬复位）。"""

    def __init__(self, node: Any, dt: float, device: str):
        shape = tuple(int(s) for s in np.asarray(node.output_type["output"]).reshape(-1))
        self.shape = shape
        self.spiking = isinstance(node, nir.IF)
        self.dt32 = float(np.float32(dt))  # Euler 步长，保持 float32
        self.r = _t(np.asarray(node.r, np.float32), device)
        self.spiking_threshold = (
            _t(np.asarray(node.v_threshold, np.float32), device) if self.spiking else None
        )
        self.v_reset = (
            _t(np.asarray(node.v_reset, np.float32), device) if self.spiking else None
        )
        self.v = torch.zeros(shape, dtype=F32, device=device)

    def step(self, x: torch.Tensor) -> torch.Tensor:
        v = (self.v + self.r * x * self.dt32).to(F32)
        if self.spiking:
            z = (v > self.spiking_threshold).to(F32)
            v = torch.where(z > 0.5, self.v_reset, v).to(F32)
        self.v = v
        return z if self.spiking else v

    def get_v(self) -> Optional[torch.Tensor]:
        return self.v

    def is_spiking(self) -> bool:
        return self.spiking

    def reset(self) -> None:
        self.v = torch.zeros_like(self.v)


def _t(arr: np.ndarray, device: str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(arr, dtype=np.float32), dtype=F32, device=device)


# ---------------------------------------------------------------- 后端基类

# 形状/尺寸相关关键词：check 失败原因分类用
_SHAPE_WORDS = ("shape", "size", "dimension", "mat1", "mat2", "expect", "mismatch")


def _copy_graph(graph: nir.NIRGraph) -> nir.NIRGraph:
    """深拷贝图：走官方序列化进出（防框架导入原地改图/改参数）。"""
    from ..protocol import graph_from_bytes, graph_to_bytes

    return graph_from_bytes(graph_to_bytes(graph))


def _copy_graph_node(node: nir.NIRNode) -> nir.NIRNode:
    """深拷贝单个节点（走官方 to_dict/from_dict，保留已推断的 input_type/output_type）。"""
    copied = nir.dict2NIRNode(node.to_dict())
    if getattr(node, "input_type", None) is not None:
        copied.input_type = {k: (None if v is None else np.asarray(v).copy()) for k, v in node.input_type.items()}
    if getattr(node, "output_type", None) is not None:
        copied.output_type = {k: (None if v is None else np.asarray(v).copy()) for k, v in node.output_type.items()}
    return copied


class OfficialTorchBackend(Backend):
    """torch 系框架后端基类。子类设置 name / backend_module / meta 并实现
    _make_unit(node, dt, device)（用框架自身神经元类做 NIR 语义对齐）。

    执行统一走共享逐步执行器 TorchGraphExecutor：每个框架支持的节点都经过
    同一套语义对齐层（dt、tau、r、v_leak、v_reset、单脉冲、严格大于、硬复位、
    膜电位原单位），任意节点可探针、回边一步延迟、支持多输入与嵌套子图。
    """

    name = "abstract-torch"
    backend_module = ""            # pip 包名（版本号用 importlib.metadata 查）
    backend_name_in_registry = ""  # register_node_mapping 用的键
    # 该框架对齐层已知能处理的 NIR 节点类型（check 分类用）
    _KNOWN_TYPES: Tuple[type, ...] = ()
    # check 原因的框架说明尾巴
    _CHECK_NOTE: str = ""
    # run 时遇到不在 _KNOWN_TYPES 的节点是否允许用 torch 通用实现兜底
    _ALLOW_GENERIC_FALLBACK: bool = True

    # ---- 子类钩子
    def _make_unit(self, node: nir.NIRNode, dt: float, device: str) -> Optional[StepUnit]:
        """单节点 → StepUnit；不在该框架映射表里的返回 None，参数不支持则抛异常。"""
        raise NotImplementedError

    def _known_types(self) -> Tuple[type, ...]:
        """该框架映射覆盖的 NIR 节点类型（check 分类用）。"""
        return self._KNOWN_TYPES

    def _check_note(self) -> str:
        return self._CHECK_NOTE

    # ---- 通用实现
    def available(self) -> Tuple[bool, Optional[str]]:
        try:
            mod = __import__(self.backend_module, fromlist=["x"])
            _ = getattr(mod, "__version__", None)  # 触发一次属性访问
            return True, None
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def version(self) -> Optional[str]:
        try:
            import importlib.metadata as im

            return im.version(self.backend_module)
        except Exception:
            return None

    def _check_generic_non_neuron(self, node: nir.NIRNode) -> Optional[str]:
        """校验非神经元节点能否由通用 torch 实现正确执行。返回失败原因，None = 支持。"""
        if not isinstance(node, _GENERIC_NON_NEURON_TYPES):
            return (
                f"{self.name} 后端与通用 torch 实现均不支持节点类型 "
                f"{type(node).__name__}"
            )
        reason = _static_shape_problem(node)
        if reason is not None:
            return reason
        try:
            if isinstance(node, nir.Delay):
                TorchDelayUnit(node, 1e-3, "cpu")
            elif isinstance(node, nir.Conv1d):
                TorchConvUnit(node, 1, "cpu")
            elif isinstance(node, nir.Conv2d):
                TorchConvUnit(node, 2, "cpu")
            elif isinstance(node, nir.AvgPool2d):
                TorchPoolUnit(node, "avg", "cpu")
            elif isinstance(node, nir.SumPool2d):
                TorchPoolUnit(node, "sum", "cpu")
        except APIError as exc:
            return exc.message
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"
        return None

    def check(self, graph: nir.NIRGraph) -> CheckResult:
        supported: List[str] = []
        unsupported: List[UnsupportedNode] = []
        notes: List[str] = []
        note_codes: List[Dict[str, Any]] = []
        try:
            flat_nodes, flat_edges = flatten_graph(graph)
        except APIError as exc:
            return CheckResult(ok=False, error=exc.message, error_code=exc.message_code, error_params=exc.message_params)
        g_flat = nir.NIRGraph(
            nodes=dict(flat_nodes), edges=list(flat_edges), type_check=False
        )
        try:
            g_flat.infer_types()
        except Exception:
            pass  # 形状不合法由下方逐节点校验报出
        known = self._known_types()
        for name, node in g_flat.nodes.items():
            if isinstance(node, (nir.Input, nir.Output)):
                continue
            if isinstance(node, nir.NIRGraph):
                unsupported.append(
                    UnsupportedNode(name, "NIRGraph", "嵌套子图拉平失败", reason_code="unsupported.flattenFailed")
                )
                continue
            if isinstance(node, known):
                shape_err = _static_shape_problem(node)
                if shape_err is not None:
                    unsupported.append(
                        UnsupportedNode(
                            name, type(node).__name__, shape_err,
                            reason_code="unsupported.shapeMismatch",
                            reason_params={"detail": shape_err},
                        )
                    )
                    continue
                try:
                    unit = self._make_unit(_copy_graph_node(node), dt=1e-3, device="cpu")
                    if unit is None:
                        unsupported.append(
                            UnsupportedNode(
                                name,
                                type(node).__name__,
                                f"{self.name} 后端无法转换节点类型 {type(node).__name__}",
                                reason_code="unsupported.cannotConvert",
                                reason_params={"backend": self.name, "type": type(node).__name__},
                            )
                        )
                        continue
                    supported.append(name)
                except APIError as exc:
                    unsupported.append(
                        UnsupportedNode(
                            name, type(node).__name__, exc.message,
                            reason_code=exc.message_code or "unsupported.frameworkError",
                            reason_params=exc.message_params or {"detail": exc.message},
                        )
                    )
                except Exception as exc:
                    msg = str(exc)
                    detail = f"{type(exc).__name__}: {msg}"
                    if any(w in msg.lower() for w in _SHAPE_WORDS):
                        reason = f"形状不匹配：{detail}"
                        rc = "unsupported.shapeMismatch"
                    else:
                        reason = detail
                        rc = "unsupported.frameworkError"
                    unsupported.append(
                        UnsupportedNode(
                            name, type(node).__name__, reason,
                            reason_code=rc,
                            reason_params={"detail": detail},
                        )
                    )
                continue
            # 神经元节点必须由框架自己的模块计算：不在 _KNOWN_TYPES 一律判不支持
            if isinstance(node, _NEURON_TYPES) or not self._ALLOW_GENERIC_FALLBACK:
                unsupported.append(
                    UnsupportedNode(
                        name,
                        type(node).__name__,
                        f"{self.name} 后端不支持节点类型 "
                        f"{type(node).__name__}" + self._check_note(),
                        reason_code="unsupported.typeNotSupported",
                        reason_params={"backend": self.name, "type": type(node).__name__},
                    )
                )
                continue
            # 非神经元节点在 run 时会回退到通用 torch 实现：校验其确实能正确执行
            fallback_err = self._check_generic_non_neuron(node)
            if fallback_err is not None:
                unsupported.append(
                    UnsupportedNode(
                        name, type(node).__name__, fallback_err,
                        reason_code="unsupported.frameworkError",
                        reason_params={"detail": fallback_err},
                    )
                )
                continue
            supported.append(name)
            notes.append(
                f"节点 {name}（{type(node).__name__}）由通用 torch 实现执行，"
                f"非 {self.name} 框架自带模块"
            )
            note_codes.append({
                "code": "check.genericTorchFallback",
                "params": {"node": name, "type": type(node).__name__, "backend": self.name},
            })
        ok = len(unsupported) == 0
        error: Optional[str] = None
        error_code: Optional[str] = None
        error_params: Optional[Dict[str, Any]] = None
        if not ok:
            if len(unsupported) == 1:
                error = unsupported[0].reason
                error_code = unsupported[0].reason_code
                error_params = unsupported[0].reason_params
            else:
                error = "存在不可执行的节点"
                error_code = "check.hasUnsupportedNodes"
        return CheckResult(
            ok=ok,
            supported=supported,
            unsupported=unsupported,
            error=error,
            error_code=error_code,
            error_params=error_params,
            notes=notes,
            note_codes=note_codes,
        )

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
        """经共享逐步执行器按请求 dt 跑图，全部节点通过语义对齐层。"""
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise APIError(400, "bad-request", "CUDA 不可用，本服务按 CPU 跑")
        if not self._ALLOW_GENERIC_FALLBACK and not custom_sources:
            flat_nodes, _ = flatten_graph(graph)
            known = self._known_types()
            bad = [
                f"{name}({type(node).__name__})"
                for name, node in flat_nodes.items()
                if not isinstance(node, (nir.Input, nir.Output))
                and not isinstance(node, known)
            ]
            if bad:
                raise APIError(
                    400,
                    "graph-unsupported",
                    f"{self.name} 后端不支持图中的节点: {', '.join(bad)}",
                )
        return self._run_per_node(
            graph, data, dt, probes, device, deadline, custom_sources, info
        )

    def _run_per_node(
        self, graph, data, dt, probes, device, deadline, custom_sources, info,
        fallback_reason: Optional[str] = None,
    ):
        _ = fallback_reason
        builder = _UnitBuilder(self, device=device)
        executor = TorchGraphExecutor(
            graph, dt=dt, device=device, unit_builder=builder,
            custom_sources=custom_sources,
        )
        records = executor.run(data, probes=probes, deadline=deadline)
        if info is not None:
            note = getattr(self, "notes", None) or (
                self.meta.notes if self.meta is not None else None
            )
            info["notes"] = note
            code = getattr(self.meta, "note_code", "") if self.meta is not None else ""
            if code:
                info["note_code"] = code
                info["note_params"] = dict(self.meta.note_params)
        return records


# 兼容别名：旧代码/文档沿用旧基类名
TorchBackendBase = OfficialTorchBackend


class _UnitBuilder:
    """把 TorchBackendBase._make_unit 包装成执行器要的 unit_builder。"""

    def __init__(self, backend: TorchBackendBase, device: str):
        self.backend = backend
        self.backend_name = backend.backend_name_in_registry or backend.name
        self.device = device

    def __call__(self, node: nir.NIRNode, dt: float) -> Optional[StepUnit]:
        return self.backend._make_unit(node, dt, device=self.device)
