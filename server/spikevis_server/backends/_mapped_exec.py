"""自写映射后端共用骨架（内部共享库，不导出后端）。

适用族：上游没有官方 NIR 入口、由本仓库自写映射的后端（reference 是参照
基准、brian2/nengo/brainpy 是"神经元由框架算"三个实现）。共用的部分只有
"确实相同的代码"，逐条：

- ``check()``：逐节点静态校验（类型表 + 参数形状），四份原实现逐字一致
  （只有后端名出现在消息里），抽成基类方法；
- ``_flatten_with_plan()``：拉平 + 类型推断补漏 + 执行计划，四份原实现
  逐字一致；
- ``_wave_of_neuron()``：波次规划（神经元在本步内对其它神经元输出的依赖
  深度），brian2/nengo/brainpy 三份逐字一致；
- ``run()`` 骨架（``MappedBackend``）：波次推进主循环——每步先推进第 k
  波次的神经元（子类钩子 ``_advance_wave``），再算 f==k 的无状态节点
  （numpy 路由，复用 reference 的纯 numpy 前向）；探针缓冲、回边一步延迟
  （prev 读上一步）、记录组装逐字一致。子类只实现：神经元会话的构建
  （``_prepare``）/单波次推进（``_advance_wave``）/释放（``_release``）。
- reference 的 run 不进这个骨架：它是单趟拓扑序、神经元也走 numpy 的参照
  实现，循环结构与波次骨架不同，保留原实现当逐位回归锚（check 与公共
  前置/收尾部分照常共用）。

数值不变性纪律：抽取只搬运代码，不改任何求值顺序/浮点运算；tests/ 里各
后端与参照的差值断言是回归锚，重构前后 records 必须逐位一致。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import nir
import numpy as np

from ..contracts import Backend, CheckResult, UnsupportedNode
from ..errors import APIError
from ..graphplan import ExecutionPlan, flatten_graph
from ._numpy_router import (
    _apply_node as _ref_apply,  # 只借用无状态分支（神经元分支不会走到）
    _feat_shape,
    _gather_inputs,
    _make_delay_buffer,
    _static_shape_problem,
)

F32 = np.float32

# 神经元/发放型节点类型（四个 mapped 后端与 reference 同表）
_NEURON_TYPES = (nir.I, nir.IF, nir.LI, nir.LIF, nir.CubaLI, nir.CubaLIF)
_SPIKING_TYPES = (nir.IF, nir.LIF, nir.CubaLIF)


# ---------------------------------------------------------------- 公共函数

def _flatten_with_plan(graph: nir.NIRGraph):
    """拉平 + 类型推断补漏 + 执行计划（四份原实现逐字一致的公共前置）。"""
    flat_nodes, flat_edges = flatten_graph(graph)
    # type_check=False：不在构造期重跑推断/校验；随后手动 infer_types()
    # 只补缺失的形状（已定义的 output_type 不会被覆写）
    graph_flat = nir.NIRGraph(
        nodes=dict(flat_nodes), edges=list(flat_edges), type_check=False
    )
    try:
        graph_flat.infer_types()
    except APIError:
        raise
    except Exception as exc:
        raise APIError(400, "bad-nir", f"图形状推断失败: {exc}") from exc
    plan = ExecutionPlan(graph_flat)
    return flat_nodes, graph_flat.nodes, plan


def _wave_of_neuron(nodes: Dict[str, nir.NIRNode], plan: ExecutionPlan,
                    ) -> Tuple[Dict[str, int], Dict[str, int]]:
    """给每个节点算 f：本步输出依赖的"最深神经元波次"（brian2/nengo/brainpy
    三份逐字一致）。

    - 神经元 n：f(n) = 1 + max(f(前向前驱)，缺省 -1)——它要等前驱波次跑完；
    - 其余节点：f = max(f(前向前驱)，缺省 -1)（回边读上一步，不计入）。
    返回 (神经元名 -> wave, 其余节点名 -> f)。plan.order 是拓扑序，前向前驱
    一定先出现，可以单趟算完。
    """
    f: Dict[str, int] = {}
    wave: Dict[str, int] = {}
    for name in plan.order:
        node = nodes[name]
        preds = [p for p in plan.fwd_preds.get(name, ()) if p in f]
        base = max((f[p] for p in preds), default=-1)
        if isinstance(node, _NEURON_TYPES):
            wave[name] = base + 1
            f[name] = base + 1
        else:
            f[name] = base
    return wave, f


# ---------------------------------------------------------------- 基类

class MappedBackend(Backend):
    """自写映射后端基类：神经元由框架算 + 无状态节点走 numpy 路由 + 波次推进。

    子类提供：``meta``（BackendMeta）、``_TYPES``（check 类型表）、三个钩子
    （_prepare / _advance_wave / _release，nengo 还覆盖 _pre_run）。
    """

    name = "abstract-mapped"
    _TYPES: Tuple[type, ...] = ()
    # assert 消息尾巴（nengo/brainpy 的原文带环境说明，用类属性保留原话）
    _CPU_NOTE: Optional[str] = None

    # ------------------------------------------------------------ check
    def check(self, graph: nir.NIRGraph) -> CheckResult:
        """逐节点静态校验：类型是否实现、参数形状是否匹配（四份原实现一致）。"""
        supported: List[str] = []
        unsupported: List[UnsupportedNode] = []
        try:
            flat_nodes, _flat_edges = flatten_graph(graph)
        except APIError as exc:
            return CheckResult(ok=False, error=exc.message, error_code=exc.message_code, error_params=exc.message_params)
        for name, node in flat_nodes.items():
            if isinstance(node, nir.NIRGraph):
                unsupported.append(
                    UnsupportedNode(name, "NIRGraph", "嵌套子图拉平失败", reason_code="unsupported.flattenFailed")
                )
                continue
            if not isinstance(node, self._TYPES):
                unsupported.append(
                    UnsupportedNode(
                        name,
                        type(node).__name__,
                        f"{self.name} 后端未实现节点类型 {type(node).__name__}",
                        reason_code="unsupported.typeNotImplemented",
                        reason_params={"backend": self.name, "type": type(node).__name__},
                    )
                )
                continue
            if isinstance(node, (nir.Input, nir.Output)):
                continue  # 结构节点，不需要校验
            reason = _static_shape_problem(node)
            if reason is not None:
                unsupported.append(
                    UnsupportedNode(
                        name, type(node).__name__, reason,
                        reason_code="unsupported.shapeMismatch",
                        reason_params={"detail": reason},
                    )
                )
                continue
            supported.append(name)
        ok = len(unsupported) == 0
        return CheckResult(
            ok=ok,
            supported=supported,
            unsupported=unsupported,
            error=None if ok else "存在不可执行的节点",
            error_code=None if ok else "check.hasUnsupportedNodes",
        )

    # ------------------------------------------------------------ run 骨架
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
        assert device == "cpu", self._cpu_note()
        # custom_sources：mapped 后端不支持 custom 模块（app 层已拒绝非空值），
        # 收下只为与 reference 的签名一致；info 里回填 notes。
        _ = custom_sources
        if info is not None:
            info.setdefault("notes", getattr(self, "notes", None))
            if getattr(self, "meta", None) is not None and self.meta.note_code:
                info.setdefault("note_code", self.meta.note_code)
                info.setdefault("note_params", dict(self.meta.note_params))
        self._pre_run(graph)

        flat_nodes, nodes, plan = _flatten_with_plan(graph)
        steps = int(next(iter(data.values())).shape[1])

        # ---- 波次规划；神经元按波次推进，无状态节点按 f 插在波次之间
        wave, f_of = _wave_of_neuron(nodes, plan)
        max_wave = max(wave.values(), default=-1)
        wave_members: Dict[int, List[str]] = {}
        for name in plan.order:  # 确定性顺序
            if name in wave:
                wave_members.setdefault(wave[name], []).append(name)

        # ---- 神经元膜电位贯穿主循环（brainpy 在 _prepare 里按参照约定填初值）
        vstate: Dict[str, np.ndarray] = {}
        session = self._prepare(nodes, plan, wave_members, max_wave, dt, vstate)
        try:
            # ---- 无状态 Delay 节点的环形缓冲（与 reference 同约定）
            delay_buf: Dict[str, Tuple[np.ndarray, int, int]] = {}
            for name, node in nodes.items():
                if isinstance(node, nir.Delay):
                    delay_buf[name] = _make_delay_buffer(node, dt, _feat_shape(node))

            # ---- 探针缓冲
            probe_set = list(probes)
            rec, vrec = self._probe_buffers(nodes, probe_set, steps)

            # ---- 逐步主循环：k = -1..max_wave，先推进第 k 波次神经元，
            # 再算 f==k 的无状态节点（依赖此时已全部就绪）。
            cur: Dict[str, np.ndarray] = {}
            prev: Dict[str, np.ndarray] = {
                name: np.zeros(_feat_shape(node), dtype=np.float32)
                for name, node in nodes.items()
            }
            for t_i in range(steps):
                if deadline is not None and time.monotonic() > deadline:
                    raise APIError(
                        503, "busy", f"仿真超过 timeout_s（在第 {t_i} 步中止）"
                    )
                cur = {}
                for k in range(-1, max_wave + 1):
                    if k >= 0:
                        self._advance_wave(
                            session, nodes, plan, wave_members.get(k, ()),
                            k, t_i, cur, prev, vstate, dt,
                        )
                    self._eval_stateless(
                        nodes, plan, wave, f_of, k, t_i, cur, prev,
                        delay_buf, data, dt,
                    )
                prev = cur
                for p in probe_set:
                    rec[p][0, t_i] = cur[p].reshape(-1)
                    if p in vrec:
                        vrec[p][0, t_i] = vstate[p].reshape(-1)

            return self._records_out(nodes, probe_set, rec, vrec)
        finally:
            self._release(session)

    # ------------------------------------------------------------ 子类钩子

    def _cpu_note(self) -> str:
        return self._CPU_NOTE or f"{self.name} 后端只跑 CPU"

    def _pre_run(self, graph: nir.NIRGraph) -> None:
        """run 前置检查（nengo 的整图判定在这里，其余子类不覆盖）。"""

    def _prepare(
        self,
        nodes: Dict[str, nir.NIRNode],
        plan: ExecutionPlan,
        wave_members: Dict[int, List[str]],
        max_wave: int,
        dt: float,
        vstate: Dict[str, np.ndarray],
    ) -> Any:
        """构建神经元会话（每 run 一次）。返回值原样传回 _advance_wave/_release。

        vstate 是骨架贯穿主循环的膜电位 dict（brainpy 在这里按参照约定填
        初值；brian2/nengo 的神经元状态在框架自己的组/信号里，不使用它）。"""
        return None

    def _advance_wave(
        self,
        session: Any,
        nodes: Dict[str, nir.NIRNode],
        plan: ExecutionPlan,
        members: List[str],
        k: int,
        t_i: int,
        cur: Dict[str, np.ndarray],
        prev: Dict[str, np.ndarray],
        vstate: Dict[str, np.ndarray],
        dt: float,
    ) -> None:
        """推进第 k 波次的神经元：输入从 (cur, prev) 收集，输出写 cur，
        膜电位（复位后的值，与参照的探针约定一致）写 vstate。"""
        raise NotImplementedError

    def _release(self, session: Any) -> None:
        """释放会话资源（nengo 在这里关 Simulator）。"""

    # ------------------------------------------------------------ 公共步骤

    def _probe_buffers(
        self, nodes: Dict[str, nir.NIRNode], probe_set: List[str], steps: int
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        rec: Dict[str, np.ndarray] = {}
        vrec: Dict[str, np.ndarray] = {}
        for p in probe_set:
            node = nodes[p]
            n_flat = int(np.prod(_feat_shape(node)))
            rec[p] = np.zeros((1, steps, n_flat), dtype=np.float32)
            if isinstance(node, _NEURON_TYPES):
                vrec[p] = np.zeros((1, steps, n_flat), dtype=np.float32)
        return rec, vrec

    def _eval_stateless(
        self,
        nodes: Dict[str, nir.NIRNode],
        plan: ExecutionPlan,
        wave: Dict[str, int],
        f_of: Dict[str, int],
        k: int,
        t_i: int,
        cur: Dict[str, np.ndarray],
        prev: Dict[str, np.ndarray],
        delay_buf: Dict[str, Tuple[np.ndarray, int, int]],
        data: Dict[str, np.ndarray],
        dt: float,
    ) -> None:
        """算 f==k 的无状态节点（它们的依赖 = 波次 ≤ k 的本步输出，此时已
        全部就绪）。复用 reference 的纯 numpy 前向（形状规则与参照一致）。"""
        for name in plan.order:
            if name in wave or f_of[name] != k:
                continue
            node = nodes[name]
            if isinstance(node, nir.Input):
                cur[name] = data[name][0, t_i].reshape(_feat_shape(node))
                continue
            x = _gather_inputs(name, node, plan, cur, prev)
            cur[name] = _ref_apply(name, node, x, {}, {}, delay_buf, dt)

    def _records_out(
        self,
        nodes: Dict[str, nir.NIRNode],
        probe_set: List[str],
        rec: Dict[str, np.ndarray],
        vrec: Dict[str, np.ndarray],
    ) -> Dict[str, Dict[str, np.ndarray]]:
        out: Dict[str, Dict[str, np.ndarray]] = {}
        for p in probe_set:
            entry: Dict[str, np.ndarray] = {"output": rec[p]}
            if p in vrec:
                entry["v"] = vrec[p]
            if isinstance(nodes[p], _SPIKING_TYPES):
                entry["spikes"] = rec[p]
            out[p] = entry
        return out

