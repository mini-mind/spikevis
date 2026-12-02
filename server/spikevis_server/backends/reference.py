"""reference 后端：纯 numpy 的参照实现（自带，永远可用）。

语义按冻结的参照约定逐条实现（与 JS 参考引擎逐位对拍用的是同一条约定）：
- 单步内按拓扑序求值；某节点有多条入边时把输入求和；
- 回边（同一强连通分量内的边、自环）读"上一步"输出，第 0 步读零；
- LIF/LI 精确指数解（NIR 方程 tau*v' = (v_leak - v) + R*I，x 是电流，
  输入项乘 (1-a)）：v <- v_leak + (v - v_leak)*a + R*x*(1-a)，
  a = exp(-dt/tau)，(1-a) 用 -expm1(-dt/tau) 算；
- CubaLIF/CubaLI：i <- i*a_syn + w_in*x*(1-a_syn)，
  v <- v_leak + (v - v_leak)*a_mem + R*i*(1-a_mem)；
- I/IF 无衰减（Euler）：v <- v + R*x*dt；
- 发放判定严格大于阈值（v > v_thr），发放后硬复位到 v_reset；
- 初始膜电位：LIF/LI/CubaLIF/CubaLI 取 v_leak，IF/I 取 0；初始电流 i=0；
- Linear y = W x；Affine y = W x + b；Scale 逐元素乘；
- Threshold 严格大于阈值输出 0/1；
- Delay 逐元素 round(delay/dt) 步环形缓冲（0.5 按银行家舍入，负值按 0）；
- Conv 的 'same'：每维总填充 = dilation*(k-1)，输出 = ceil(n/stride)，
  左侧 floor(总填充/2)，右侧取余；'valid'/整数左右对称各 p，按卷积公式；
- AvgPool2d 的填充按零计入平均（除数恒为核大小），SumPool2d 求和；
- 全程 float32；衰减系数用 float64 算好后转 float32 再参与运算。

嵌套 NIRGraph（子图）会被拉平成一层执行（见 graphplan.flatten_graph）。

架构位置：本后端属于 mapped 族（基类与共享 numpy 路由见 _mapped_exec.py
与 _numpy_router.py，逐字搬运自本文件原实现）；check() 与探针缓冲/记录
组装继承自基类。run() 刻意保留自己的单趟拓扑循环——它是跨后端对比的
参照基准与逐位回归锚，不并入波次骨架（数学等价但求值路径不同）。
brian2/nengo/brainpy/torch 执行器的 numpy 路由函数（_feat_shape/
_gather_inputs/_apply_node 等）权威定义在 _numpy_router.py。
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import nir
import numpy as np

from ..contracts import BackendMeta
from ..errors import APIError
from ._mapped_exec import MappedBackend, _flatten_with_plan
from ._numpy_router import (
    _apply_node,
    _feat_shape,
    _gather_inputs,
    _make_delay_buffer,
)

META = BackendMeta(
    name="reference",
    kind="reference",
    integration="mapped",
    discretization="exact",  # 精确指数解（1-a 用 -expm1 算）
    supports_custom=False,
    notes="纯 numpy 参照实现，语义与冻结约定一致。",
    note_code="backend.reference.aligned",
)


class ReferenceBackend(MappedBackend):
    name = "reference"
    notes = META.notes
    meta = META

    # 本后端能执行的节点类型（决定 check 的"类型不支持"判定）
    # 注意：nir 1.0.8 没有公开的 Identity 类（ir.graph 里有但未导出、
    # 序列化不支持），HTTP 边界上不可能出现，故不列入。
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
        return True, None  # 只依赖 numpy，永远可用

    def version(self) -> Optional[str]:
        return "reference-1.0 (numpy)"

    # ------------------------------------------------------------ run
    def run(
        self,
        graph: nir.NIRGraph,
        data: Dict[str, np.ndarray],
        dt: float,
        probes: list,
        device: str = "cpu",
        deadline: Optional[float] = None,
        custom_sources: Optional[Dict[str, str]] = None,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        assert device == "cpu", "reference 后端只跑 CPU"
        # custom_sources：reference 不支持 custom 模块（app 层已拒绝非空值），
        # 这里收下只为与 torch 后端签名一致；info 里回填 notes。
        _ = custom_sources
        if info is not None:
            info.setdefault("notes", None)
            info.setdefault("note_code", self.meta.note_code)
            info.setdefault("note_params", dict(self.meta.note_params))
        flat_nodes, nodes, plan = _flatten_with_plan(graph)
        steps = int(next(iter(data.values())).shape[1])

        # ---- 逐步状态
        cur: Dict[str, np.ndarray] = {}     # 本步已求值节点的输出（特征形状）
        prev: Dict[str, np.ndarray] = {     # 上一步完整输出（回边用；0 步全零）
            name: np.zeros(_feat_shape(node), dtype=np.float32)
            for name, node in nodes.items()
        }
        vstate: Dict[str, np.ndarray] = {}  # 神经元膜电位
        istate: Dict[str, np.ndarray] = {}  # Cuba 系突触电流
        delay_buf: Dict[str, Tuple[np.ndarray, int, int]] = {}  # node -> (buf, pos, size)

        for name, node in nodes.items():
            if isinstance(node, (nir.LI, nir.LIF, nir.CubaLI, nir.CubaLIF)):
                vstate[name] = np.asarray(node.v_leak, dtype=np.float32).reshape(
                    _feat_shape(node)
                )
            elif isinstance(node, (nir.I, nir.IF)):
                vstate[name] = np.zeros(_feat_shape(node), dtype=np.float32)
            if isinstance(node, (nir.CubaLI, nir.CubaLIF)):
                istate[name] = np.zeros(_feat_shape(node), dtype=np.float32)
            if isinstance(node, nir.Delay):
                delay_buf[name] = _make_delay_buffer(node, dt, _feat_shape(node))

        # ---- 探针缓冲
        probe_set = list(probes)
        rec, vrec = self._probe_buffers(nodes, probe_set, steps)

        # ---- 主循环
        for t in range(steps):
            if deadline is not None and time.monotonic() > deadline:
                raise APIError(503, "busy", f"仿真超过 timeout_s（在第 {t} 步中止）")
            cur = {}
            for name in plan.order:
                node = nodes[name]
                if isinstance(node, nir.Input):
                    cur[name] = data[name][0, t].reshape(_feat_shape(node))
                    continue
                x = _gather_inputs(name, node, plan, cur, prev)
                y = _apply_node(name, node, x, vstate, istate, delay_buf, dt)
                cur[name] = y
            prev = cur  # 本步完整输出交给下一步的回边
            for p in probe_set:
                rec[p][0, t] = cur[p].reshape(-1)
                if p in vrec:
                    vrec[p][0, t] = vstate[p].reshape(-1)

        return self._records_out(nodes, probe_set, rec, vrec)


# 模块级实例（registry 加载器按约定取 BACKEND / META）
BACKEND = ReferenceBackend()
