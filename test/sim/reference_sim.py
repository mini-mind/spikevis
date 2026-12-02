#!/usr/bin/env python3
"""NIR 图仿真的 numpy 独立参照（对拍用，不照抄 JS 引擎的代码结构）。

输入：.nir 模型（本模块用 h5py 手工解析，不依赖 nir 库的解析语义）+ 输入数组
     （test/output/sim/<模型>.input.json + <模型>.input.bin，float32 拼接）。
输出：records .npz（每个节点的 output 与 v，float32，布局 [t*N + i]），附 meta。

仿真语义（与 src/core/sim/engine.js 头注释逐条一致，判读以此为准）：
 1. 单步内按拓扑顺序求值；多入边求和；无入边输入为 0；
 2. Kahn 拓扑排序（就绪集合取字典序最小），成环遗留节点按字典序接尾；
    源排在目标之后的边是回边，本步读上一步源输出（第 0 步读 0）；
 3. 神经元按分段恒定电流的精确指数解更新。输入 x 的语义是步内恒定电流，不是每步
    已积分的电荷（NIR 方程 τ·v̇ = (v_leak − v) + R·I）。系数在 float64 算完转
    float32，1−a 用 −expm1(−dt/τ) 计算防抵消：
      LI/LIF  v←v_leak+(v−v_leak)·a+R·x·(1−a)，a=exp(−dt/τ)；
      Cuba    i←i·a_syn+w_in·x·(1−a_syn)，v←v_leak+(v−v_leak)·a_mem+R·i·(1−a_mem)；
      I/IF    无时间常数，步内精确积分：v←v+R·x·dt。
    发放判定严格大于阈值，发放后硬复位 v←v_reset，输出 1；
    初始 v=v_leak（I/IF 为 0），初始 i=0；
 4. Linear/Affine y=W·x(+b)（weight [out,in]）；Scale 逐元素；Threshold x>thr?1:0；
    Input/Output 恒等；Flatten 只改形状；Delay 逐元素 d=floor(delay/dt+0.5) 环形缓冲；
 5. Conv1d/Conv2d 直接卷积（stride/dilation/groups/bias；'same' 总填充=d·(k−1)、
    左 floor(总/2)、输出 ceil(n/s)；整数 p 两侧各 p；'valid' 为 0）；
    AvgPool2d/SumPool2d 填充 0 计入平均（count_include_pad）；
 6. NIRGraph 子图递归：内部 Input 收外部输入，第一个（字典序）内部 Output 的值
    作为子图输出；节点名点号限定；
 7. float32 计算：参数读入转 float32，状态 float32，阈值比较按 float32。

用法：CUDA_VISIBLE_DEVICES= .venv/bin/python test/sim/reference_sim.py \\
      <model.nir> <input.json> <out.npz>
"""

import json
import os
import sys

import h5py
import numpy as np


# ---------------------------------------------------------------------------
# .nir 手工解析（h5py，独立实现）
# ---------------------------------------------------------------------------

def _dec(x):
    return x.decode('utf-8') if isinstance(x, bytes) else x


def read_node_group(group, where='root'):
    """读一个节点组：type / 字段数据集 / nodes / edges。"""
    node = {'type': _dec(group['type'][()]), 'fields': {}, 'children': None, 'edges': None}
    for key in group.keys():
        item = group[key]
        if key in ('type',):
            continue
        if isinstance(item, h5py.Dataset):
            node['fields'][key] = item[()]
        elif isinstance(item, h5py.Group):
            if key == 'nodes':
                node['children'] = {name: read_node_group(item[name], f'{where}.{name}')
                                    for name in item.keys()}
            elif key == 'metadata':
                pass  # 元数据与仿真无关
            else:
                raise ValueError(f'{where}: 不认识的子组 {key}')
    if node['type'] == 'NIRGraph':
        node['edges'] = [(_dec(a), _dec(b)) for a, b in group['edges'][()]]
        if node['children'] is None:
            raise ValueError(f'{where}: NIRGraph 缺少 nodes 组')
    return node


def load_graph(path):
    """读 .nir → { version, graph }，graph 与 JS 侧 read.js 的结构同构（字段是 numpy 数组）。"""
    with h5py.File(path, 'r') as f:
        version = _dec(f['version'][()])
        graph = read_node_group(f['node'])
    return {'version': version, 'graph': graph}


def field_f32(node, name, default=None):
    """节点字段 → float32 数组；缺省给 default（官方缺省语义由调用方保证）。"""
    if name in node['fields']:
        return np.asarray(node['fields'][name], dtype=np.float32)
    if default is not None:
        return np.asarray(default, dtype=np.float32)
    raise KeyError(f"节点 {node['type']} 缺少字段 {name}")


def field_f32_flat(node, name, default=None):
    """同 field_f32，但压成扁平一维（逐元素运算用）。"""
    return field_f32(node, name, default).reshape(-1)


def field_shape(node, name):
    """整数字段（shape 等）→ int64 数组。"""
    return np.asarray(node['fields'][name]).astype(np.int64)


def field_str(node, name):
    """字符串字段 → python str；不是单元素字符串时返回 None。"""
    v = node['fields'].get(name)
    if v is None:
        return None
    if isinstance(v, bytes):
        return v.decode('utf-8')
    if isinstance(v, str):
        return v
    arr = np.asarray(v).reshape(-1)
    if arr.size == 1:
        x = arr[0]
        if isinstance(x, bytes):
            return x.decode('utf-8')
        if isinstance(x, str):
            return x
    return None


# ---------------------------------------------------------------------------
# 图展平与排序
# ---------------------------------------------------------------------------

def flatten_graph(graph_node, prefix, nodes, edges, subgraphs):
    """递归展平：子图内部 Input 收外部入边，第一个（字典序）内部 Output 作子图输出。"""
    if len(graph_node['children']) == 0:
        raise ValueError('图为空（没有任何节点）')
    for name, child in graph_node['children'].items():
        q = f'{prefix}.{name}' if prefix else name
        if child['type'] == 'NIRGraph':
            flatten_graph(child, q, nodes, edges, subgraphs)
            inner_in = sorted(n for n, c in child['children'].items() if c['type'] == 'Input')
            inner_out = sorted(n for n, c in child['children'].items() if c['type'] == 'Output')
            if not inner_in:
                raise ValueError(f'子图 {q} 没有内部 Input 节点')
            if not inner_out:
                raise ValueError(f'子图 {q} 没有内部 Output 节点')
            subgraphs[q] = {
                'inputs': [f'{q}.{n}' for n in inner_in],
                'output': f'{q}.{inner_out[0]}',
            }
        else:
            nodes[q] = child
    for a, b in graph_node['edges']:
        qa = f'{prefix}.{a}' if prefix else a
        qb = f'{prefix}.{b}' if prefix else b
        src = subgraphs[qa]['output'] if qa in subgraphs else qa
        dsts = subgraphs[qb]['inputs'] if qb in subgraphs else [qb]
        if src not in nodes:
            raise ValueError(f"边 ({a}, {b}) 的源 {a} 不存在")
        for dst in dsts:
            if dst not in nodes:
                raise ValueError(f"边 ({a}, {b}) 的目标 {b} 不存在")
            edges.append([src, dst])


def topo_order(names, edges):
    """Kahn：就绪集合每次取字典序最小；剩余（环上）节点按字典序接尾。"""
    seen = set()
    uniq = []
    for a, b in edges:
        if (a, b) in seen:
            continue
        seen.add((a, b))
        uniq.append((a, b))
    indeg = {n: 0 for n in names}
    outs = {n: [] for n in names}
    for a, b in uniq:
        indeg[b] += 1
        outs[a].append(b)
    order = []
    ready = sorted(n for n in names if indeg[n] == 0)
    while ready:
        n = ready.pop(0)
        order.append(n)
        for m in outs[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
                ready.sort()
    order.extend(sorted(n for n in names if n not in order))
    return order, uniq


# ---------------------------------------------------------------------------
# 形状推导
# ---------------------------------------------------------------------------

def prod(shape):
    p = 1
    for x in shape:
        p *= int(x)
    return p


def as_per_dim(x, i, default=1):
    """标量按维度重复；数组取第 i 维。"""
    if np.isscalar(x):
        return int(x)
    x = np.asarray(x).reshape(-1)
    if x.size == 1:
        return int(x[0])
    return int(x[i]) if i < x.size else default


def pad_per_side(padding, i):
    """padding 第 i 维的每侧填充：标量重复，数组取维（仅数值形态，字符串不走这里）。"""
    if np.isscalar(padding):
        return int(padding)
    padding = np.asarray(padding).reshape(-1)
    if padding.size == 1:
        return int(padding[0])
    return int(padding[i])


def padded_out_dim(n, pad, dil, k, stride):
    return int(np.floor((n + 2 * pad - dil * (k - 1) - 1) / stride + 1))


def _padding_of(nd):
    """padding 字段：'same'/'valid' 给 str，数值给 np 数组，缺失给 None。"""
    s = field_str(nd, 'padding')
    if s in ('same', 'valid'):
        return s
    raw = nd['fields'].get('padding')
    if raw is None:
        raise KeyError(f"节点 {nd['type']} 缺少字段 padding")
    return np.asarray(raw)


def same_pad_out(n, stride, dil, k):
    return int(np.ceil(n / stride))


def derive_shape(name, nd, in_shape):
    """单节点形状推导（含核对），返回输出形状；语义与 engine.js 一致。"""
    t = nd['type']
    if t == 'Input':
        s = [int(x) for x in field_shape(nd, 'shape')]
        if in_shape is not None and list(in_shape) != s:
            raise ValueError(f'{name} (Input) 声明形状 {s} 与入边 {list(in_shape)} 不一致')
        return s
    if t == 'Output':
        # 恒等出口：以实际流入为准（官方非方形核推断缺陷时声明形状偏小）
        if in_shape is not None:
            return list(in_shape)
        return [int(x) for x in field_shape(nd, 'shape')]
    if t in ('Delay', 'Threshold', 'Scale', 'I', 'IF', 'LI', 'LIF', 'CubaLI', 'CubaLIF'):
        key = {'Delay': 'delay', 'Threshold': 'threshold', 'Scale': 'scale', 'I': 'r',
               'IF': 'r', 'LI': 'r', 'LIF': 'r', 'CubaLI': 'v_leak', 'CubaLIF': 'v_threshold'}[t]
        s = list(field_f32(nd, key).shape)
        if in_shape is not None and list(in_shape) != s:
            raise ValueError(f'{name} ({t}) 参数形状 {s} 与入边 {list(in_shape)} 不一致')
        return s
    if t in ('Linear', 'Affine'):
        w = np.asarray(nd['fields']['weight'])
        if w.ndim != 2:
            raise ValueError(f'{name} ({t}) 只支持二维权重')
        out_d, in_d = w.shape
        if in_shape is not None:
            if prod(in_shape) != in_d:
                raise ValueError(f'{name} ({t}) 期望输入 {in_d} 个元素，入边 {list(in_shape)}')
            return [out_d]
        return None
    if t == 'Conv1d':
        w = np.asarray(nd['fields']['weight'])  # [Cout, CinG, K]
        if in_shape is None:
            return None
        c, n = (int(x) for x in in_shape)
        groups = int(np.asarray(nd['fields']['groups']).reshape(-1)[0])
        if c != w.shape[1] * groups:
            raise ValueError(f'{name} (Conv1d) 输入通道不符')
        padding = _padding_of(nd)
        stride = as_per_dim(np.asarray(nd['fields']['stride']), 0)
        dil = as_per_dim(np.asarray(nd['fields']['dilation']), 0)
        if isinstance(padding, str) and padding == 'same':
            out = same_pad_out(n, stride, dil, w.shape[2])
        else:
            pad = 0 if (isinstance(padding, str) and padding == 'valid') else pad_per_side(padding, 0)
            out = padded_out_dim(n, pad, dil, w.shape[2], stride)
        return [w.shape[0], out]
    if t == 'Conv2d':
        w = np.asarray(nd['fields']['weight'])  # [Cout, CinG, kH, kW]
        if in_shape is None:
            return None
        c, h, wd = (int(x) for x in in_shape)
        groups = int(np.asarray(nd['fields']['groups']).reshape(-1)[0])
        if c != w.shape[1] * groups:
            raise ValueError(f'{name} (Conv2d) 输入通道不符')
        padding = _padding_of(nd)
        stride = [as_per_dim(np.asarray(nd['fields']['stride']), 0), as_per_dim(np.asarray(nd['fields']['stride']), 1)]
        dil = [as_per_dim(np.asarray(nd['fields']['dilation']), 0), as_per_dim(np.asarray(nd['fields']['dilation']), 1)]
        outs = []
        for dim_i, (nn, kk, dd, ss) in enumerate(zip((h, wd), w.shape[2:], dil, stride)):
            if isinstance(padding, str) and padding == 'same':
                outs.append(same_pad_out(nn, ss, dd, kk))
            elif isinstance(padding, str) and padding == 'valid':
                outs.append(padded_out_dim(nn, 0, dd, kk, ss))
            else:
                outs.append(padded_out_dim(nn, pad_per_side(padding, dim_i), dd, kk, ss))
        return [w.shape[0], outs[0], outs[1]]
    if t in ('SumPool2d', 'AvgPool2d'):
        if in_shape is None:
            return None
        c, h, wd = (int(x) for x in in_shape)
        k = [as_per_dim(np.asarray(nd['fields']['kernel_size']), 0), as_per_dim(np.asarray(nd['fields']['kernel_size']), 1)]
        s = [as_per_dim(np.asarray(nd['fields']['stride']), 0), as_per_dim(np.asarray(nd['fields']['stride']), 1)]
        p = [pad_per_side(np.asarray(nd['fields']['padding']), 0), pad_per_side(np.asarray(nd['fields']['padding']), 1)]
        return [c, padded_out_dim(h, p[0], 1, k[0], s[0]), padded_out_dim(wd, p[1], 1, k[1], s[1])]
    if t == 'Flatten':
        if in_shape is None:
            return None
        start = int(np.asarray(nd['fields'].get('start_dim', 1)).reshape(-1)[0])
        end = int(np.asarray(nd['fields'].get('end_dim', -1)).reshape(-1)[0])
        in_shape = [int(x) for x in in_shape]
        start_shape = [] if start == 0 else in_shape[:start]
        middle = prod(in_shape[start:]) if end == -1 else prod(in_shape[start:end + 1])
        end_shape = [] if (end == -1 or end == len(in_shape) - 1) else in_shape[end + 1:]
        out = [*start_shape, middle, *end_shape]
        if prod(out) != prod(in_shape):
            raise ValueError(f'{name} (Flatten) 元素数不一致')
        return out
    raise ValueError(f'未知节点类型 {t}（{name}）')


# ---------------------------------------------------------------------------
# 仿真本体
# ---------------------------------------------------------------------------

NEURON_WITH_V = {'I', 'IF', 'LI', 'LIF', 'CubaLI', 'CubaLIF'}
SPIKING = {'IF', 'LIF', 'CubaLIF'}


def compile_ref(graph):
    """展平 + 排序 + 形状传播，返回 { order, edges, nodes, shape_in, shape_out }。
    graph 可传 { version, graph } 包装或图节点本体。"""
    if isinstance(graph, dict) and 'graph' in graph and 'type' not in graph:
        graph = graph['graph']
    nodes = {}
    edges = []
    subgraphs = {}
    flatten_graph(graph, '', nodes, edges, subgraphs)
    order, uniq = topo_order(sorted(nodes.keys()), edges)
    order_idx = {n: i for i, n in enumerate(order)}
    in_edges = {n: [] for n in order}
    for a, b in uniq:
        in_edges[b].append(a)

    # 形状不动点：Input 种子 + 参数种子 + 沿边传播
    shape_out = {}
    for n in order:
        if nodes[n]['type'] == 'Input':
            shape_out[n] = [int(x) for x in field_shape(nodes[n], 'shape')]
    changed = True
    while changed:
        changed = False
        for n in order:
            if n in shape_out:
                continue
            merged = None
            ok = True
            for s in in_edges[n]:
                so = shape_out.get(s)
                if so is None:
                    ok = False
                    break
                if merged is None:
                    merged = so
                elif merged != so:
                    raise ValueError(f'{n} 多条入边形状不一致：{merged} vs {so}')
            if not ok:
                merged = None  # 与引擎一致：入边不全时只靠参数种子推形状
            got = derive_shape(n, nodes[n], merged)
            if got is not None:
                shape_out[n] = got
                changed = True
    for n in order:
        if n not in shape_out:
            raise ValueError(f'{n} 的形状推不出来')
    shape_in = {}
    in_srcs = {}
    for n in order:
        merged = None
        for s in in_edges[n]:
            so = shape_out[s]
            if merged is None:
                merged = so
            elif merged != so:
                raise ValueError(f'{n} 多条入边形状不一致')
        shape_in[n] = merged
        in_srcs[n] = in_edges[n]
    return {
        'order': order,
        'edges': uniq,
        'nodes': nodes,
        'shape_in': shape_in,
        'shape_out': shape_out,
        'in_srcs': in_srcs,
        'back': {(a, b) for a, b in uniq if order_idx[a] > order_idx[b]},
    }


def simulate(graph, dt, steps, inputs):
    """仿真。inputs: {Input名: float32 数组（长度 steps*prod(shape)）}。
    返回 records: {名: {shape, output, v?}}（float32，布局 [t*N+i]）。"""
    cp = compile_ref(graph)
    order = cp['order']
    nodes = cp['nodes']
    shape_out = cp['shape_out']
    shape_in = cp['shape_in']

    # 输入核对
    for n in order:
        if nodes[n]['type'] != 'Input':
            continue
        want = steps * prod(shape_out[n])
        if n not in inputs:
            inputs[n] = np.zeros(want, dtype=np.float32)
        elif inputs[n].shape[0] != want:
            raise ValueError(f"Input {n} 数据长度 {inputs[n].shape[0]} != steps*prod(shape)={want}")

    # dt 相关量
    coeffs_mem = {}
    coeffs_syn = {}
    inp_mem = {}   # 1−a_mem（输入项系数）
    inp_syn = {}   # 1−a_syn（Cuba 突触输入项系数）
    state_v = {}
    state_i = {}
    delay_steps = {}
    delay_bufs = {}
    for n in order:
        nd = nodes[n]
        t = nd['type']
        shape = shape_out[n]
        n_elem = prod(shape)
        if t in ('LI', 'LIF'):
            tau = field_f32_flat(nd, 'tau')
            # float64 里算 exp 与 −expm1（1−a），再存 float32
            coeffs_mem[n] = np.exp(np.float64(-dt) / tau.astype(np.float64)).astype(np.float32)
            inp_mem[n] = (-np.expm1(np.float64(-dt) / tau.astype(np.float64))).astype(np.float32)
            state_v[n] = field_f32_flat(nd, 'v_leak').copy()
        elif t in ('CubaLI', 'CubaLIF'):
            tau_mem = field_f32_flat(nd, 'tau_mem')
            tau_syn = field_f32_flat(nd, 'tau_syn')
            coeffs_mem[n] = np.exp(np.float64(-dt) / tau_mem.astype(np.float64)).astype(np.float32)
            coeffs_syn[n] = np.exp(np.float64(-dt) / tau_syn.astype(np.float64)).astype(np.float32)
            inp_mem[n] = (-np.expm1(np.float64(-dt) / tau_mem.astype(np.float64))).astype(np.float32)
            inp_syn[n] = (-np.expm1(np.float64(-dt) / tau_syn.astype(np.float64))).astype(np.float32)
            state_v[n] = field_f32_flat(nd, 'v_leak').copy()
            state_i[n] = np.zeros(n_elem, dtype=np.float32)
        elif t in ('I', 'IF'):
            state_v[n] = np.zeros(n_elem, dtype=np.float32)
        elif t == 'Delay':
            delay = field_f32_flat(nd, 'delay')
            d_arr = np.floor(delay.astype(np.float64) / np.float64(dt) + 0.5).astype(np.int64)
            delay_steps[n] = d_arr
            delay_bufs[n] = [np.zeros(max(int(d), 1), dtype=np.float32) for d in d_arr]

    cur = {n: np.zeros(prod(shape_out[n]), dtype=np.float32) for n in order}
    prev = {n: np.zeros(prod(shape_out[n]), dtype=np.float32) for n in order}
    records = {}
    for n in order:
        rec = {'shape': list(shape_out[n]), 'output': np.zeros(steps * prod(shape_out[n]), dtype=np.float32)}
        if nodes[n]['type'] in NEURON_WITH_V:
            rec['v'] = np.zeros(steps * prod(shape_out[n]), dtype=np.float32)
        records[n] = rec

    for t in range(steps):
        for n in order:
            nd = nodes[n]
            typ = nd['type']
            n_elem = prod(shape_out[n])
            # 输入求和（按边顺序逐个累加，float32；宽度按输入元素数）
            n_in = prod(shape_in[n]) if cp['in_srcs'][n] else n_elem
            x = np.zeros(n_in, dtype=np.float32)
            for s in cp['in_srcs'][n]:
                buf = prev[s] if (s, n) in cp['back'] else cur[s]
                x += buf
            # 逐类型计算（方程直写）
            if typ == 'Input':
                # 外部输入 + 内部入边之和（子图 Input 也可能收内部边）
                seg = inputs[n][t * n_elem:(t + 1) * n_elem].astype(np.float32)
                cur[n] = x + seg
            elif typ in ('Output', 'Flatten'):
                cur[n] = x.copy()
            elif typ == 'Scale':
                cur[n] = x * field_f32_flat(nd, 'scale')
            elif typ == 'Threshold':
                thr = field_f32_flat(nd, 'threshold')
                cur[n] = (x > thr).astype(np.float32)
            elif typ == 'Delay':
                outs = np.empty(n_elem, dtype=np.float32)
                for i in range(n_elem):
                    d = int(delay_steps[n][i])
                    if d == 0:
                        outs[i] = x[i]
                    else:
                        buf = delay_bufs[n][i]
                        pos = t % d
                        outs[i] = buf[pos]
                        buf[pos] = x[i]
                cur[n] = outs
            elif typ == 'I':
                state_v[n] = state_v[n] + field_f32_flat(nd, 'r') * x * np.float32(dt)
                cur[n] = state_v[n]
            elif typ == 'IF':
                v = state_v[n] + field_f32_flat(nd, 'r') * x * np.float32(dt)
                thr = field_f32_flat(nd, 'v_threshold')
                reset = field_f32_flat(nd, 'v_reset', np.zeros(thr.shape, dtype=np.float32))
                z = (v > thr).astype(np.float32)
                state_v[n] = np.where(z > 0, reset, v)
                cur[n] = z
            elif typ == 'LI':
                r = field_f32_flat(nd, 'r')
                v_leak = field_f32_flat(nd, 'v_leak')
                state_v[n] = v_leak + (state_v[n] - v_leak) * coeffs_mem[n] + r * x * inp_mem[n]
                cur[n] = state_v[n]
            elif typ == 'LIF':
                r = field_f32_flat(nd, 'r')
                v_leak = field_f32_flat(nd, 'v_leak')
                thr = field_f32_flat(nd, 'v_threshold')
                reset = field_f32_flat(nd, 'v_reset', np.zeros(thr.shape, dtype=np.float32))
                v = v_leak + (state_v[n] - v_leak) * coeffs_mem[n] + r * x * inp_mem[n]
                z = (v > thr).astype(np.float32)
                state_v[n] = np.where(z > 0, reset, v)
                cur[n] = z
            elif typ == 'CubaLI':
                r = field_f32_flat(nd, 'r')
                v_leak = field_f32_flat(nd, 'v_leak')
                w_in = field_f32_flat(nd, 'w_in', np.ones(state_v[n].shape, dtype=np.float32))
                i_new = state_i[n] * coeffs_syn[n] + w_in * x * inp_syn[n]
                state_i[n] = i_new
                state_v[n] = v_leak + (state_v[n] - v_leak) * coeffs_mem[n] + r * i_new * inp_mem[n]
                cur[n] = state_v[n]
            elif typ == 'CubaLIF':
                r = field_f32_flat(nd, 'r')
                v_leak = field_f32_flat(nd, 'v_leak')
                w_in = field_f32_flat(nd, 'w_in', np.ones(state_i[n].shape, dtype=np.float32))
                thr = field_f32_flat(nd, 'v_threshold')
                reset = field_f32_flat(nd, 'v_reset', np.zeros(thr.shape, dtype=np.float32))
                i_new = state_i[n] * coeffs_syn[n] + w_in * x * inp_syn[n]
                state_i[n] = i_new
                v = v_leak + (state_v[n] - v_leak) * coeffs_mem[n] + r * i_new * inp_mem[n]
                z = (v > thr).astype(np.float32)
                state_v[n] = np.where(z > 0, reset, v)
                cur[n] = z
            elif typ == 'Linear':
                w64 = np.asarray(nd['fields']['weight'], dtype=np.float64)
                x64 = x.astype(np.float64)
                out_d, in_d = w64.shape
                acc = np.zeros(out_d, dtype=np.float64)
                for k in range(in_d):
                    acc += w64[:, k] * x64[k]
                cur[n] = acc.astype(np.float32)
            elif typ == 'Affine':
                w64 = np.asarray(nd['fields']['weight'], dtype=np.float64)
                b = field_f32(nd, 'bias')
                x64 = x.astype(np.float64)
                out_d, in_d = w64.shape
                acc = np.zeros(out_d, dtype=np.float64)
                for k in range(in_d):
                    acc += w64[:, k] * x64[k]
                cur[n] = acc.astype(np.float32) + b
            elif typ == 'Conv1d':
                cur[n] = conv1d_ref(nd, x, shape_in[n], shape_out[n])
            elif typ == 'Conv2d':
                cur[n] = conv2d_ref(nd, x, shape_in[n], shape_out[n])
            elif typ in ('SumPool2d', 'AvgPool2d'):
                cur[n] = pool2d_ref(nd, x, shape_in[n], shape_out[n], avg=(typ == 'AvgPool2d'))
            else:
                raise ValueError(f'未知节点类型 {typ}（{n}）')
            # 记录
            rec = records[n]
            rec['output'][t * n_elem:(t + 1) * n_elem] = cur[n]
            if 'v' in rec:
                rec['v'][t * n_elem:(t + 1) * n_elem] = state_v[n]
        # 本步结果固化
        for n in order:
            prev[n] = cur[n].copy()
    return records


def _conv_padding_params(nd, n_dim):
    """（padding, stride[], dilation[]）：padding 为 'same'/'valid' 字符串或数值数组。"""
    padding = _padding_of(nd)
    stride = [as_per_dim(np.asarray(nd['fields']['stride']), i) for i in range(n_dim)]
    dil = [as_per_dim(np.asarray(nd['fields']['dilation']), i) for i in range(n_dim)]
    return padding, stride, dil


def _conv_side_pad(padding, i, dil, k):
    """单维 (左填充, 右填充)。'same'：总填充 d·(k−1)，左 floor(总/2)；整数 p 两侧各 p；'valid' 为 0。"""
    if isinstance(padding, str) and padding == 'same':
        total = dil * (k - 1)
        left = total // 2
        return left, total - left
    if isinstance(padding, str) and padding == 'valid':
        return 0, 0
    if np.isscalar(padding):
        return int(padding), int(padding)
    p = pad_per_side(padding, i)
    return p, p


def conv1d_ref(nd, x, in_shape, out_shape):
    """Conv1d 直接卷积（切片移位累加，float64 乘加）。x: 展平 (C, L)。"""
    w64 = np.asarray(nd['fields']['weight'], dtype=np.float64)  # [Cout, CinG, K]
    bias64 = field_f32(nd, 'bias').astype(np.float64)
    cout, cin_g, k = w64.shape
    groups = int(np.asarray(nd['fields']['groups']).reshape(-1)[0])
    cin, n = int(in_shape[0]), int(in_shape[1])
    cout_o, l_out = int(out_shape[0]), int(out_shape[1])
    padding, stride, dil = _conv_padding_params(nd, 1)
    pad_l, pad_r = _conv_side_pad(padding, 0, dil[0], k)
    xp = np.zeros((cin, pad_l + n + pad_r), dtype=np.float64)
    xp[:, pad_l:pad_l + n] = x.reshape(cin, n).astype(np.float64)
    acc = np.zeros((cout_o, l_out), dtype=np.float64)
    for o in range(cout_o):
        g0 = (o // (cout_o // groups)) * cin_g
        for ci in range(cin_g):
            for kk in range(k):
                start = kk * dil[0]
                acc[o] += w64[o, ci, kk] * xp[g0 + ci, start:start + (l_out - 1) * stride[0] + 1:stride[0]]
    return (acc + bias64[:, None]).astype(np.float32).reshape(-1)


def conv2d_ref(nd, x, in_shape, out_shape):
    """Conv2d 直接卷积（切片移位累加，float64 乘加）。x: 展平 (C, H, W)。"""
    w64 = np.asarray(nd['fields']['weight'], dtype=np.float64)  # [Cout, CinG, kH, kW]
    bias64 = field_f32(nd, 'bias').astype(np.float64)
    cout, cin_g, k_h, k_w = w64.shape
    groups = int(np.asarray(nd['fields']['groups']).reshape(-1)[0])
    cin, h, wd = (int(v) for v in in_shape)
    cout_o, h_out, w_out = (int(v) for v in out_shape)
    padding, stride, dil = _conv_padding_params(nd, 2)
    pt, pb = _conv_side_pad(padding, 0, dil[0], k_h)
    pl, pr = _conv_side_pad(padding, 1, dil[1], k_w)
    xp = np.zeros((cin, pt + h + pb, pl + wd + pr), dtype=np.float64)
    xp[:, pt:pt + h, pl:pl + wd] = x.reshape(cin, h, wd).astype(np.float64)
    acc = np.zeros((cout_o, h_out, w_out), dtype=np.float64)
    for o in range(cout_o):
        g0 = (o // (cout_o // groups)) * cin_g
        for ci in range(cin_g):
            for ky in range(k_h):
                ys = ky * dil[0]
                for kx in range(k_w):
                    xs = kx * dil[1]
                    acc[o] += (w64[o, ci, ky, kx]
                               * xp[g0 + ci,
                                    ys:ys + (h_out - 1) * stride[0] + 1:stride[0],
                                    xs:xs + (w_out - 1) * stride[1] + 1:stride[1]])
    return (acc + bias64[:, None, None]).astype(np.float32).reshape(-1)


def pool2d_ref(nd, x, in_shape, out_shape, avg):
    """AvgPool2d/SumPool2d（填充按零计入平均，count_include_pad）。x: 展平 (C, H, W)。"""
    cin, h, wd = (int(v) for v in in_shape)
    cout, h_out, w_out = (int(v) for v in out_shape)
    k = [as_per_dim(np.asarray(nd['fields']['kernel_size']), 0), as_per_dim(np.asarray(nd['fields']['kernel_size']), 1)]
    s = [as_per_dim(np.asarray(nd['fields']['stride']), 0), as_per_dim(np.asarray(nd['fields']['stride']), 1)]
    p = [pad_per_side(np.asarray(nd['fields']['padding']), 0), pad_per_side(np.asarray(nd['fields']['padding']), 1)]
    xp = np.zeros((cin, p[0] + h + p[0], p[1] + wd + p[1]), dtype=np.float64)
    xp[:, p[0]:p[0] + h, p[1]:p[1] + wd] = x.reshape(cin, h, wd).astype(np.float64)
    acc = np.zeros((cout, h_out, w_out), dtype=np.float64)
    for ky in range(k[0]):
        for kx in range(k[1]):
            acc += xp[:, ky:ky + (h_out - 1) * s[0] + 1:s[0],
                      kx:kx + (w_out - 1) * s[1] + 1:s[1]]
    if avg:
        acc /= float(k[0] * k[1])
    return acc.astype(np.float32).reshape(-1)


# ---------------------------------------------------------------------------
# 输入输出（input.json/bin 与 records npz）
# ---------------------------------------------------------------------------

def load_inputs_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    bin_path = os.path.join(os.path.dirname(json_path), meta['bin'])
    raw = np.fromfile(bin_path, dtype=np.float32)
    inputs = {}
    for name, spec in meta['inputs'].items():
        seg = raw[spec['offset']:spec['offset'] + spec['count']]
        inputs[name] = seg.copy()
    return meta['dt'], int(meta['steps']), inputs


def save_records_npz(records, dt, steps, npz_path):
    meta = {
        'dt': dt,
        'steps': steps,
        'names': sorted(records.keys()),
        'shapes': {k: records[k]['shape'] for k in records},
        'keys': {k: [x for x in ('output', 'v') if x in records[k]] for k in records},
    }
    arrays = {'meta.json': np.array(json.dumps(meta))}
    for k in meta['names']:
        arrays[f'out:{k}'] = records[k]['output']
        if 'v' in records[k]:
            arrays[f'v:{k}'] = records[k]['v']
    np.savez(npz_path, **arrays)


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    model_path, input_json, out_npz = argv[1:4]
    graph = load_graph(model_path)
    dt, steps, inputs = load_inputs_json(input_json)
    records = simulate(graph, dt, steps, inputs)
    save_records_npz(records, dt, steps, out_npz)
    print(f'reference_sim: {os.path.basename(model_path)} -> {os.path.basename(out_npz)} '
          f'(dt={dt}, steps={steps}, nodes={len(records)})')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
