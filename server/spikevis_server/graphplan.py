"""图执行计划：给一张 NIRGraph 算出确定性的逐步求值顺序。

参考后端（numpy）与 torch 系后端共用同一套排序，保证两边在多输入求和、
回边一步延迟上的语义一致。

约定（与冻结的参照语义一致）：
- 同一步内按拓扑序求值；前向边读到的是"本步"已算出的值；
- 回边（同强连通分量内部的边、自环）读到的是"上一步"的输出，第 0 步读零；
- 用 Tarjan 强连通分量把图缩成 DAG，再按分量拓扑序展开；分量内部按节点名
  排序展开，保证确定性。这样"哪些边算回边"有唯一答案：两端落在同一分量
  即回边（包括自环）。

嵌套子图会被 flatten_graph 拉平：子图内部 Input/Output 节点只当端口用，
外部边接入/引出端口；多端口或端口悬空都明确报错，不猜。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import nir

from .errors import APIError


def flatten_graph(
    graph: nir.NIRGraph,
) -> Tuple[Dict[str, nir.NIRNode], List[Tuple[str, str]]]:
    """把嵌套 NIRGraph 拉平成一层：返回 (平铺节点表, 平铺边表)。

    - 子图内部节点重命名为 "<外名>/<内名>"；
    - 子图内部的 Input/Output 节点只当端口，不进平铺结果：
      外部边 (a, sg) 接到子图的 Input 端口，(sg, b) 从 Output 端口引出；
      子图有多个端口时全部并联（多输入求和语义不变）；
    - 顶层图的 Input/Output 节点保留为真实节点（Input 是数据入口）。
    """
    flat: Dict[str, nir.NIRNode] = {}
    edges: List[Tuple[str, str]] = []
    _flatten_into(graph, "", True, flat, edges)
    _check_port_wiring(flat, edges)
    return flat, edges


def _add_flat_node(flat: Dict[str, nir.NIRNode], name: str, node: nir.NIRNode) -> None:
    if name in flat:
        raise APIError(400, "bad-nir", f"拉平后节点撞名: {name!r}")


def _flatten_into(
    graph: nir.NIRGraph,
    prefix: str,
    is_root: bool,
    flat: Dict[str, nir.NIRNode],
    edges: List[Tuple[str, str]],
) -> Tuple[List[str], List[str]]:
    """递归展开 graph 到 flat/edges。返回 (输入端口平铺名, 输出端口平铺名)。"""
    sub_ports: Dict[str, Tuple[List[str], List[str]]] = {}
    in_ports: List[str] = []
    out_ports: List[str] = []

    for name, node in graph.nodes.items():
        fname = prefix + name
        if isinstance(node, nir.NIRGraph):
            ip, op = _flatten_into(node, fname + "/", False, flat, edges)
            if not ip:
                raise APIError(400, "bad-nir", f"子图 {name!r} 无内部 Input 端口，无法接线")
            if not op:
                raise APIError(400, "bad-nir", f"子图 {name!r} 无内部 Output 端口，无法接线")
            sub_ports[name] = (ip, op)
        else:
            if isinstance(node, (nir.Input, nir.Output)) and not is_root:
                # 非顶层图的 Input/Output 只当端口，不进平铺表
                if isinstance(node, nir.Input):
                    in_ports.append(fname)
                else:
                    out_ports.append(fname)
                continue
            if fname in flat:
                raise APIError(400, "bad-nir", f"拉平后节点撞名: {fname!r}")
            flat[fname] = node
            if isinstance(node, nir.Input):
                in_ports.append(fname)
            elif isinstance(node, nir.Output):
                out_ports.append(fname)

    for a, b in graph.edges:
        sources = _resolve_edge_side(
            a, graph, sub_ports, prefix, is_root, want_input_port=False
        )
        targets = _resolve_edge_side(
            b, graph, sub_ports, prefix, is_root, want_input_port=True
        )
        for s in sources:
            for t in targets:
                edges.append((s, t))
    return in_ports, out_ports


def _resolve_edge_side(
    name: str,
    graph: nir.NIRGraph,
    sub_ports: Dict[str, Tuple[List[str], List[str]]],
    prefix: str,
    is_root: bool,
    want_input_port: bool,
) -> List[str]:
    """解析一条边的端点（本层局部名），返回它连接的平铺节点名列表。

    普通节点 → [平铺名]；子图 → 其全部端口平铺名（源端用 Output 端口，
    目标端用 Input 端口）。
    """
    if name in sub_ports:
        ip, op = sub_ports[name]
        return list(ip if want_input_port else op)
    if name not in graph.nodes:
        return []  # 结构校验（nir.read 时）已保证端点存在，这里兜底忽略
    node = graph.nodes[name]
    if isinstance(node, nir.NIRGraph):
        return []  # 未登记端口的子图（前面已报错，兜底）
    return [prefix + name]


def _check_port_wiring(
    flat: Dict[str, nir.NIRNode], edges: List[Tuple[str, str]]
) -> None:
    """端口连通性检查：子图端口必须内外都有线（防静默断线）。

    端口节点不在平铺表里；若它只出现在"源"端（内部从端口引线，但无外部
    边喂它）或只在"目标"端（内部数据送进端口，但无外部边引出），都算悬空。
    """
    srcs: Set[str] = set()
    dsts: Set[str] = set()
    for a, b in edges:
        srcs.add(a)
        dsts.add(b)
    all_names = set(flat.keys())
    dangling = []
    for n in sorted((srcs | dsts) - all_names):
        if n in srcs and n not in dsts:
            dangling.append(n)
        elif n in dsts and n not in srcs:
            dangling.append(n)
    if dangling:
        raise APIError(
            400,
            "bad-nir",
            "子图端口悬空（有内部连线但无外部边接入/引出）: " + ", ".join(dangling),
        )


class ExecutionPlan:
    """一次编译、多步复用的执行计划。"""

    def __init__(self, graph: nir.NIRGraph):
        self.graph = graph
        self.order: List[str] = []                  # 逐步求值的节点顺序
        self.back_preds: Dict[str, Set[str]] = {}   # node -> 回边前驱
        self.fwd_preds: Dict[str, Set[str]] = {}    # node -> 前向边前驱
        self._compile()

    def _compile(self) -> None:
        nodes = list(self.graph.nodes.keys())
        node_set = set(nodes)
        edges = [(a, b) for a, b in self.graph.edges if a in node_set and b in node_set]

        succs: Dict[str, List[str]] = {n: [] for n in nodes}
        for a, b in edges:
            succs[a].append(b)

        scc_of = _tarjan_scc(nodes, succs)
        comp_members: Dict[int, List[str]] = {}
        for n, c in scc_of.items():
            comp_members.setdefault(c, []).append(n)

        # 分量拓扑序（缩点 DAG，入度法，按编号排序保证可复现）
        comp_succs: Dict[int, Set[int]] = {}
        for a, b in edges:
            ca, cb = scc_of[a], scc_of[b]
            if ca != cb:
                comp_succs.setdefault(ca, set()).add(cb)
        comp_order = _topo_order_components(set(comp_members.keys()), comp_succs)

        self.order = []
        for c in comp_order:
            self.order.extend(sorted(comp_members[c]))

        # 边分类：同一分量内部 = 回边（读上一步）；否则前向边（读本步）
        self.back_preds = {n: set() for n in nodes}
        self.fwd_preds = {n: set() for n in nodes}
        for a, b in edges:
            if scc_of[a] == scc_of[b]:
                self.back_preds[b].add(a)
            else:
                self.fwd_preds[b].add(a)

    def is_back_pred(self, src: str, dst: str) -> bool:
        """src→dst 这条边是否按回边处理。"""
        return src in self.back_preds.get(dst, ())


def _tarjan_scc(nodes: List[str], succs: Dict[str, List[str]]) -> Dict[str, int]:
    """迭代版 Tarjan，返回 node -> 分量编号。"""
    index_of: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    on_stack: Set[str] = set()
    stack: List[str] = []
    scc_of: Dict[str, int] = {}
    counter = 0
    scc_counter = 0

    for root in nodes:
        if root in index_of:
            continue
        work: List[Tuple[str, int]] = [(root, 0)]
        while work:
            node, pi = work[-1]
            if pi == 0:
                index_of[node] = counter
                lowlink[node] = counter
                counter += 1
                stack.append(node)
                on_stack.add(node)
            advanced = False
            for i in range(pi, len(succs[node])):
                nxt = succs[node][i]
                if nxt not in index_of:
                    work[-1] = (node, i + 1)
                    work.append((nxt, 0))
                    advanced = True
                    break
                elif nxt in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[nxt])
            if advanced:
                continue
            work.pop()
            if lowlink[node] == index_of[node]:
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    scc_of[w] = scc_counter
                    if w == node:
                        break
                scc_counter += 1
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
    return scc_of


def _topo_order_components(
    comps: Set[int], comp_succs: Dict[int, Set[int]]
) -> List[int]:
    """缩点 DAG 的确定性拓扑序（入度法，每次取最小编号）。"""
    indeg: Dict[int, int] = {c: 0 for c in comps}
    for c, outs in comp_succs.items():
        for o in outs:
            indeg[o] += 1
    ready = sorted([c for c, d in indeg.items() if d == 0])
    order: List[int] = []
    while ready:
        c = ready.pop(0)
        order.append(c)
        for o in sorted(comp_succs.get(c, ())):
            indeg[o] -= 1
            if indeg[o] == 0:
                ready.append(o)
                ready.sort()
    if len(order) != len(comps):
        raise ValueError("component graph has a cycle; SCC condensation bug")
    return order
