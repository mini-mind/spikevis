#!/usr/bin/env python3
"""ONNX 导入转换的 python 侧对数总跑批（npm test 链的最后一段）。

前置：先跑 node 测试（node --test，npm test 的第一段）。它把 parseOnnxModel 的结果
dump 到 test/output/onnx_ref.json，并把转换产物写到 test/output/onnx_converted_*.nir。

本脚本用 .venv 里的 onnx + nir 官方库**独立**核对（不共享 node 的解码代码）：

1. ONNX 层：用 onnx 库独立解码同一批 test/fixtures/onnx/*.onnx，与 node dump 比对——
   算子序列、每个 initializer（含 Constant 内联张量）的 dims 与数据 md5 checksum、
   graph 输入/输出形状；结构判据用本脚本内写死的声明值（= gen_onnx_samples.py
   头注释，跑前写死）。
2. NIR 层：用官方 nir 库读回 node 写出的 onnx_converted_*.nir，核对节点名/类型/
   边（含顺序）、reluAsLif 变体的 tau/v_threshold 逐位值（float32 精确比较）。
3. 拒绝路径：node dump 的 rejected 清单必须 == 声明清单，且对应 .nir 文件不存在。
4. BN 折叠对拍（compare_bn_fold_layer，conv_bn fixture）：原 ONNX 模型 numpy 前向
   vs 折叠权重直接前向（权重取自官方 nir 库读回的 onnx_converted_conv_bn.nir）
   逐元素相对差 <= 1e-5；折叠权重对公式 W·s / (b−mean)·s+beta 逐元素 <= 1e-6；
   阴性对照：漏乘 gamma 的错折叠必须差 > 1e-2。
5. maxPoolAsAvg 读回（compare_maxpool_layer）：nir 库读回 onnx_converted_maxpool.nir，
   核对节点类型/边/AvgPool2d 字段（对声明值与 node dump 两边）；阴性对照见主函数第 3 处。
6. 阴性对照（三处）：故意改错一个 checksum 必须报出差异；故意改错一条 NIR 边
   必须报出差异；故意改错 maxpool 的 AvgPool2d 字段必须报出差异。

环境注记（2026-11-29 实测）：本环境的 onnx 1.23.2 wheel 未注册 op schema
（onnx.defs 为空），onnx.checker 报 "No Op registered"，shape_inference 静默返回空。
因此形状判据用声明值，数据侧用 numpy_helper 独立解码比对 checksum——这条链对
"JS 解析器解码值 == onnx 库解码值" 仍是逐位对数。

任一步不满足退出码非 0。
"""

import hashlib
import json
import os
import sys

import numpy as np
import nir
import onnx
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'test', 'output')
FIXTURES = os.path.join(ROOT, 'test', 'fixtures', 'onnx')
DUMP = os.path.join(OUT, 'onnx_ref.json')


def md5_of_array(arr):
    """与 node 侧 dataMd5 同约定：C 连续、小端字节序的元素字节 md5 hex。"""
    le = arr.astype(arr.dtype.newbyteorder('<')) if arr.dtype.byteorder != '<' or arr.dtype.kind == 'f' else arr
    return hashlib.md5(np.ascontiguousarray(le).tobytes()).hexdigest()


# 结构判据（= gen_onnx_samples.py 头注释，跑前写死）
DECLARED = {
    'linear_only': {
        'ops': ['Gemm'],
        'outputs': {'y': [2, 2]},
        'rejected': None,
        'nir_file': 'onnx_converted_linear_only.nir',
        'nir_children': {'x': 'Input', 'gemm1': 'Affine', 'y': 'Output'},
        'nir_edges': [['x', 'gemm1'], ['gemm1', 'y']],
    },
    'mlp_relu': {
        'ops': ['Constant', 'Gemm', 'ReLU', 'Gemm', 'Add', 'ReLU'],
        'outputs': {'logits': [4, 3]},
        'rejected': None,
        'nir_file': 'onnx_converted_mlp_relu.nir',
        'nir_children': {'x': 'Input', 'gemm1': 'Affine', 'relu1': 'Threshold',
                         'gemm2': 'Affine', 'relu2': 'Threshold', 'logits': 'Output'},
        'nir_edges': [['x', 'gemm1'], ['gemm1', 'relu1'], ['relu1', 'gemm2'],
                      ['gemm2', 'relu2'], ['relu2', 'logits']],
    },
    'matmul_add': {
        'ops': ['MatMul', 'Add'],
        'outputs': {'y': [3, 4]},
        'rejected': None,
        'nir_file': 'onnx_converted_matmul_add.nir',
        'nir_children': {'x': 'Input', 'matmul1': 'Affine', 'h': 'Output'},
        'nir_edges': [['x', 'matmul1'], ['matmul1', 'h']],
    },
    'conv_avgpool': {
        'ops': ['Conv', 'AveragePool'],
        'outputs': {'p': [2, 2, 3, 3]},
        'rejected': None,
        'nir_file': 'onnx_converted_conv_avgpool.nir',
        'nir_children': {'x': 'Input', 'conv1': 'Conv2d', 'avgpool1': 'AvgPool2d', 'p': 'Output'},
        'nir_edges': [['x', 'conv1'], ['conv1', 'avgpool1'], ['avgpool1', 'p']],
    },
    'unsupported_sample': {
        'ops': ['Gemm', 'Softmax'],
        'outputs': {'y': [4, 5]},
        'rejected': ['Softmax'],
        'nir_file': None,
        'nir_children': None,
        'nir_edges': None,
    },
    'conv_pool': {
        'ops': ['Conv', 'MaxPool', 'Conv', 'AveragePool', 'Tanh'],
        'outputs': {'y': [1, 2, 1, 1]},
        'rejected': ['MaxPool', 'Tanh'],
        'nir_file': None,
        'nir_children': None,
        'nir_edges': None,
    },
    'relu_lif_demo': {
        'ops': ['Constant', 'Gemm', 'ReLU', 'Gemm', 'Add', 'ReLU'],
        'outputs': {'logits': [4, 3]},
        'rejected': None,
        'nir_file': 'onnx_converted_relu_lif_demo.nir',
        'nir_children': {'x': 'Input', 'gemm1': 'Affine', 'relu1': 'LIF',
                         'gemm2': 'Affine', 'relu2': 'LIF', 'logits': 'Output'},
        'nir_edges': [['x', 'gemm1'], ['gemm1', 'relu1'], ['relu1', 'gemm2'],
                      ['gemm2', 'relu2'], ['relu2', 'logits']],
        # reluAsLif 变体参数（float32 逐位精确；0.03/0.8 按 f32 取整比较）
        'lif': {'relu1': {'tau': np.float32(0.03), 'v_threshold': np.float32(0.8), 'shape': (8,)},
                'relu2': {'tau': np.float32(0.03), 'v_threshold': np.float32(0.8), 'shape': (3,)}},
    },
    # B2 新增：BN 折叠判据主 fixture（默认转换 = 两个 BN 都折叠）
    'conv_bn': {
        'ops': ['Conv', 'BatchNormalization', 'ReLU', 'Flatten', 'Gemm', 'BatchNormalization'],
        'outputs': {'y': [1, 5]},
        'rejected': None,
        'nir_file': 'onnx_converted_conv_bn.nir',
        # 输出节点名 = 改接后的最终张量名 'g'（与 matmul_add 产出 'h' 的约定一致）
        'nir_children': {'x': 'Input', 'conv1': 'Conv2d', 'relu1': 'Threshold',
                         'flatten1': 'Flatten', 'gemm1': 'Affine', 'g': 'Output'},
        'nir_edges': [['x', 'conv1'], ['conv1', 'relu1'], ['relu1', 'flatten1'],
                      ['flatten1', 'gemm1'], ['gemm1', 'g']],
    },
    # B2 新增：MaxPool 默认拒绝（maxPoolAsAvg 产物单独在 compare_maxpool_layer 核对）
    'maxpool': {
        'ops': ['Conv', 'MaxPool', 'Flatten', 'Gemm'],
        'outputs': {'y': [1, 4]},
        'rejected': ['MaxPool'],
        'nir_file': None,
        'nir_children': None,
        'nir_edges': None,
    },
    # B2 新增：BN 输出被两个节点消费 -> 折叠拒绝（错误码 bn-unfoldable，node 侧以
    # rejected=['BatchNormalization'] + rejectCode 记入 dump）
    'bn_multi_consumer': {
        'ops': ['Conv', 'BatchNormalization', 'ReLU', 'Flatten'],
        'outputs': {'r': [1, 3, 4, 4], 'f': [1, 48]},
        'rejected': ['BatchNormalization'],
        'nir_file': None,
        'nir_children': None,
        'nir_edges': None,
    },
}

# maxpool fixture 的 maxPoolAsAvg=true 产物判据（跑前写死，= gen_onnx_samples.py 头注释第 9 节）
MAXPOOL_AS_AVG_DECLARED = {
    'nir_file': 'onnx_converted_maxpool.nir',
    'nir_children': {'x': 'Input', 'conv1': 'Conv2d', 'maxpool1': 'AvgPool2d',
                     'flatten1': 'Flatten', 'gemm1': 'Affine', 'y': 'Output'},
    'nir_edges': [['x', 'conv1'], ['conv1', 'maxpool1'], ['maxpool1', 'flatten1'],
                  ['flatten1', 'gemm1'], ['gemm1', 'y']],
    'avgpool': {'kernel_size': [2, 2], 'stride': [2, 2], 'padding': [0, 0]},
    'warning': {'code': 'maxpool-as-avg', 'node': 'maxpool1'},
}

# conv_bn 数值判据（跑前写死）：
#   - 原 ONNX 模型 numpy 前向 vs 折叠权重直接前向：逐元素相对差 <= 1e-5
#   - 折叠权重 vs 公式 W·s / (b−mean)·s+beta（float64 算完 cast f32）：逐元素 <= 1e-6
#   - 阴性对照（漏乘 gamma）：错折叠权重 vs 实际折叠权重 相对差 > 1e-2
BN_FOLD_TOL_FORWARD = 1e-5
BN_FOLD_TOL_FORMULA = 1e-6
BN_FOLD_NEGATIVE_MIN = 1e-2

# conv_bn 输入用生成器同款查表（确定性；TABLE 见 gen_onnx_samples.py）
BN_TABLE = [0.5, -1.25, 0.25, -0.375, 1.5, -2.0, 0.125, 3.0]


def bn_input_array(shape, offset=40):
    """conv_bn 的确定性输入张量（查表循环取值，float32）。"""
    n = int(np.prod(shape))
    vals = [BN_TABLE[(offset + i) % len(BN_TABLE)] for i in range(n)]
    return np.array(vals, dtype=np.float32).reshape(shape)


def compare_onnx_layer(dump, failures):
    """用 onnx 库独立解码 fixtures，与 node dump 比对（含阴性对照返回值）。"""
    details = []
    for name, declared in DECLARED.items():
        entry = dump['fixtures'][name]
        model = onnx.load(os.path.join(FIXTURES, f'{name}.onnx'))
        graph = model.graph

        # 1. 算子序列：onnx 库 == node dump == 声明
        ops = [n.op_type for n in graph.node]
        if ops != entry['ops']:
            details.append(f'{name}: ops mismatch onnx={ops} node={entry["ops"]}')
        if ops != declared['ops']:
            details.append(f'{name}: ops mismatch vs declared={declared["ops"]}')

        # 2. graph 输出形状：onnx 库 == node dump == 声明
        out_shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in graph.output}
        node_outs = {v['name']: v['shape'] for v in entry['outputs']}
        if out_shapes != node_outs:
            details.append(f'{name}: output shapes onnx={out_shapes} node={node_outs}')
        if out_shapes != declared['outputs']:
            details.append(f'{name}: output shapes vs declared={declared["outputs"]}')

        # 3. initializer checksum（numpy_helper 独立解码，md5 与 node dump 比对）
        for init in graph.initializer:
            arr = numpy_helper.to_array(init)
            digest = md5_of_array(arr)
            ref = entry['initializers'].get(init.name)
            if ref is None:
                details.append(f'{name}: initializer {init.name} missing in node dump')
                continue
            if digest != ref['md5']:
                details.append(f'{name}: initializer {init.name} md5 {digest} != node {ref["md5"]}')
            if list(arr.shape) != ref['dims']:
                details.append(f'{name}: initializer {init.name} dims {list(arr.shape)} != node {ref["dims"]}')
        if set(entry['initializers']) != {i.name for i in graph.initializer}:
            details.append(f'{name}: initializer name set differs from node dump')

        # 4. Constant 内联张量：onnx 库从 node attribute 解出，与 node dump 的 constantTensors 比对
        const_refs = dict(entry.get('constantTensors') or {})
        const_seen = set()
        for n in graph.node:
            if n.op_type != 'Constant':
                continue
            for a in n.attribute:
                if a.name == 'value':
                    arr = numpy_helper.to_array(a.t)
                    digest = md5_of_array(arr)
                    out_name = n.output[0]
                    const_seen.add(out_name)
                    ref = const_refs.get(out_name)
                    if ref is None:
                        details.append(f'{name}: constant {out_name} missing in node dump')
                    elif digest != ref['md5']:
                        details.append(f'{name}: constant {out_name} md5 mismatch')
        if const_seen != set(const_refs):
            details.append(f'{name}: constant tensor set differs from node dump')

        # 5. 拒绝清单 == 声明
        if entry['rejected'] != declared['rejected']:
            details.append(f'{name}: rejected {entry["rejected"]} != declared {declared["rejected"]}')
        if declared['rejected'] is not None:
            nir_path = os.path.join(OUT, declared['nir_file'] or '(none)')
            if os.path.exists(nir_path):
                details.append(f'{name}: rejected fixture must not produce a nir file, found {nir_path}')

    return details


def compare_nir_layer(dump, failures):
    """官方 nir 库读回 node 写出的 .nir，核对节点/边/LIF 参数。返回差异数据（供阴性对照复用）。"""
    details = []
    for name, declared in DECLARED.items():
        if declared['nir_file'] is None:
            continue
        g = nir.read(os.path.join(OUT, declared['nir_file']))
        types = {k: type(v).__name__ for k, v in g.nodes.items()}
        if types != declared['nir_children']:
            details.append(f'{name}: nir node types {types} != declared {declared["nir_children"]}')
        # relu_lif_demo 落盘的是 reluAsLif 变体，node dump 里对应 nirLif；其余用 nir
        dump_nir = dump['fixtures'][name].get('nirLif') or dump['fixtures'][name]['nir']
        if types != dump_nir['children']:
            details.append(f'{name}: nir node types differ from node dump')
        edges = [[str(a), str(b)] for a, b in g.edges]
        if edges != declared['nir_edges']:
            details.append(f'{name}: nir edges {edges} != declared {declared["nir_edges"]}')
        if edges != dump_nir['edgePairs']:
            details.append(f'{name}: nir edges differ from node dump')

        # relu_lif_demo 的 LIF 参数逐位核对（float32 精确）
        if 'lif' in declared:
            for node_name, want in declared['lif'].items():
                node = g.nodes[node_name]
                tau = np.asarray(node.tau)
                vth = np.asarray(node.v_threshold)
                if tau.dtype != np.float32 or tau.shape != want['shape']:
                    details.append(f'{name}: {node_name} tau dtype/shape {tau.dtype}/{tau.shape} != float32/{want["shape"]}')
                if not (tau == want['tau']).all():
                    details.append(f'{name}: {node_name} tau values != {want["tau"]}')
                if not (vth == want['v_threshold']).all():
                    details.append(f'{name}: {node_name} v_threshold != {want["v_threshold"]}')
                if not (np.asarray(node.r) == 1).all():
                    details.append(f'{name}: {node_name} r != 1')
                if not (np.asarray(node.v_leak) == 0).all():
                    details.append(f'{name}: {node_name} v_leak != 0')
                if not (np.asarray(node.v_reset) == 0).all():
                    details.append(f'{name}: {node_name} v_reset != 0')
                # 与 node dump 里的参数值比对（float32 精确）
                want_dump = dump['fixtures'][name]['nirLif']['params'][node_name]
                if tau.ravel()[0] != np.float32(want_dump['tau']) or vth.ravel()[0] != np.float32(want_dump['v_threshold']):
                    details.append(f'{name}: {node_name} params differ from node dump')
    return details


def conv2d_valid_stride1(x, w, b):
    """numpy 参考 Conv（valid、stride=1、无 group/dilation；fixtures 都是这个形态）。

    float32 累加，与"折叠权重直接前向"共用同一实现——两者对比隔离出的是折叠差异，
    不是卷积实现差异。
    """
    batch, _, h, wd = x.shape
    oc, _, kh, kw = w.shape
    oh, ow = h - kh + 1, wd - kw + 1
    out = np.zeros((batch, oc, oh, ow), dtype=np.float32)
    for o in range(oc):
        acc = np.zeros((batch, oh, ow), dtype=np.float32)
        for ic in range(x.shape[1]):
            for ky in range(kh):
                for kx in range(kw):
                    acc += x[:, ic, ky:ky + oh, kx:kx + ow] * w[o, ic, ky, kx]
        out[:, o] = acc + np.float32(b[o] if b is not None else 0.0)
    return out


def bn_infer(x, g, beta, mu, var, eps=1e-5):
    """推理模式 BatchNormalization（按通道参数；通道 = 第 1 轴，兼容 2d/4d 激活）。"""
    tail = (1, -1) + (1,) * (x.ndim - 2)  # 4d -> (1,C,1,1)，2d -> (1,C)
    out = (x - mu.reshape(tail)) / np.sqrt(var.reshape(tail) + np.float32(eps)) \
        * g.reshape(tail) + beta.reshape(tail)
    return out.astype(np.float32)


def bn_factor(g, var, eps=1e-5):
    """折叠因子 s = gamma / sqrt(var + eps)，float64 域（与 node 侧同一公式）。"""
    return g.astype(np.float64) / np.sqrt(var.astype(np.float64) + np.float64(eps))


def max_rel_diff(a, b):
    """逐元素相对差的最大值（分母取参照的绝对值，下限 1e-12 防除零）。"""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = np.maximum(np.abs(b64), 1e-12)
    return float(np.max(np.abs(a64 - b64) / denom))


def compare_bn_fold_layer(dump, failures):
    """conv_bn 的 BN 折叠对拍：ONNX 原模型 numpy 前向 vs 折叠权重直接前向。

    折叠权重取自官方 nir 库读回的 onnx_converted_conv_bn.nir（node 侧转换产物），
    不共享 node 的折叠代码。返回差异数据（阴性对照复用）。
    """
    details = []
    model = onnx.load(os.path.join(FIXTURES, 'conv_bn.onnx'))
    init = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in model.graph.initializer}
    w1, b1 = init['W1'], init['b1']
    g1, beta1, mu1, var1 = init['g1'], init['beta1'], init['mu1'], init['var1']
    w2, g2, beta2, mu2, var2 = init['W2'], init['g2'], init['beta2'], init['mu2'], init['var2']
    eps = 1e-5  # fixture 里 BatchNormalization 的 epsilon（f32 存储，f64 参与计算）

    x = bn_input_array((1, 2, 6, 6))
    # 原模型前向：Conv -> BN -> ReLU -> Flatten -> Gemm -> BN
    ref = conv2d_valid_stride1(x, w1, b1)
    ref = np.maximum(bn_infer(ref, g1, beta1, mu1, var1, eps), 0.0)
    ref = ref.reshape(1, -1)
    ref = ref @ w2
    ref = bn_infer(ref, g2, beta2, mu2, var2, eps)

    # 折叠权重直接前向：权重来自 nir 库读回（node 折叠产物）
    g = nir.read(os.path.join(OUT, 'onnx_converted_conv_bn.nir'))
    conv, gemm = g.nodes['conv1'], g.nodes['gemm1']
    w1f = np.asarray(conv.weight, dtype=np.float32).reshape(w1.shape)
    b1f = np.asarray(conv.bias, dtype=np.float32)
    w2f = np.asarray(gemm.weight, dtype=np.float32).reshape(w2.T.shape)  # NIR [out,in]
    b2f = np.asarray(gemm.bias, dtype=np.float32)
    got = conv2d_valid_stride1(x, w1f, b1f)
    got = np.maximum(got, 0.0).reshape(1, -1)
    got = got @ w2f.T + b2f

    d_fwd = max_rel_diff(got, ref)
    if not (d_fwd <= BN_FOLD_TOL_FORWARD):
        details.append(f'conv_bn: folded forward vs original onnx forward rel diff {d_fwd:.3e} > {BN_FOLD_TOL_FORWARD}')

    # 折叠权重对公式（float64 算完 cast f32）
    s1 = bn_factor(g1, var1, eps)
    s2 = bn_factor(g2, var2, eps)
    want_w1 = (w1.astype(np.float64) * s1.reshape(-1, 1, 1, 1)).astype(np.float32)
    want_b1 = ((b1.astype(np.float64) - mu1) * s1 + beta1).astype(np.float32)
    want_w2 = (w2.T.astype(np.float64) * s2.reshape(-1, 1)).astype(np.float32)
    want_b2 = (beta2 - mu2 * s2).astype(np.float32)
    d_w1 = max_rel_diff(w1f, want_w1)
    d_b1 = max_rel_diff(b1f, want_b1)
    d_w2 = max_rel_diff(w2f, want_w2)
    d_b2 = max_rel_diff(b2f, want_b2)
    for name, d in (('conv weight', d_w1), ('conv bias', d_b1), ('gemm weight', d_w2), ('gemm bias', d_b2)):
        if not (d <= BN_FOLD_TOL_FORMULA):
            details.append(f'conv_bn: folded {name} vs formula rel diff {d:.3e} > {BN_FOLD_TOL_FORMULA}')

    # 阴性对照数据：漏乘 gamma 的错折叠（s 只剩 1/sqrt(var+eps)）
    ng1 = 1.0 / np.sqrt(var1.astype(np.float64) + np.float64(eps))
    ng2 = 1.0 / np.sqrt(var2.astype(np.float64) + np.float64(eps))
    wrong = {
        'conv weight': (w1.astype(np.float64) * ng1.reshape(-1, 1, 1, 1)).astype(np.float32),
        'conv bias': ((b1.astype(np.float64) - mu1) * ng1 + beta1).astype(np.float32),
        'gemm weight': (w2.T.astype(np.float64) * ng2.reshape(-1, 1)).astype(np.float32),
        'gemm bias': (beta2 - mu2 * ng2).astype(np.float32),
    }
    return details, got, ref, wrong


def compare_maxpool_layer(dump, failures):
    """maxpool fixture 的 maxPoolAsAvg 产物：官方 nir 库读回，对声明值与 node dump 双边核对。"""
    details = []
    path = os.path.join(OUT, MAXPOOL_AS_AVG_DECLARED['nir_file'])
    g = nir.read(path)
    types = {k: type(v).__name__ for k, v in g.nodes.items()}
    if types != MAXPOOL_AS_AVG_DECLARED['nir_children']:
        details.append(f'maxpool(maxPoolAsAvg): nir node types {types} != declared')
    edges = [[str(a), str(b)] for a, b in g.edges]
    if edges != MAXPOOL_AS_AVG_DECLARED['nir_edges']:
        details.append(f'maxpool(maxPoolAsAvg): nir edges {edges} != declared')
    ref = dump['fixtures']['maxpool'].get('nirMaxpoolAsAvg') or {}
    if types != ref.get('children'):
        details.append('maxpool(maxPoolAsAvg): nir node types differ from node dump')
    if edges != ref.get('edgePairs'):
        details.append('maxpool(maxPoolAsAvg): nir edges differ from node dump')

    ap = g.nodes['maxpool1']
    got = {
        'kernel_size': [int(v) for v in np.asarray(ap.kernel_size).ravel()],
        'stride': [int(v) for v in np.asarray(ap.stride).ravel()],
        'padding': [int(v) for v in np.asarray(ap.padding).ravel()],
    }
    if got != MAXPOOL_AS_AVG_DECLARED['avgpool']:
        details.append(f'maxpool(maxPoolAsAvg): AvgPool2d fields {got} != declared {MAXPOOL_AS_AVG_DECLARED["avgpool"]}')
    if got != ref.get('avgpool'):
        details.append('maxpool(maxPoolAsAvg): AvgPool2d fields differ from node dump')

    warnings = ref.get('warnings') or []
    if len(warnings) != 1 or warnings[0].get('code') != MAXPOOL_AS_AVG_DECLARED['warning']['code'] \
            or warnings[0].get('node') != MAXPOOL_AS_AVG_DECLARED['warning']['node']:
        details.append(f'maxpool(maxPoolAsAvg): warnings {warnings} != declared single maxpool-as-avg')
    return details, got


def main():
    if not os.path.exists(DUMP):
        print('onnx_ref.json missing; run `node --test` first (it dumps test/output/onnx_ref.json)')
        return 1

    with open(DUMP, 'r', encoding='utf-8') as f:
        dump = json.load(f)

    failures = []

    onnx_details = compare_onnx_layer(dump, failures)
    nir_details = compare_nir_layer(dump, failures)
    failures.extend(onnx_details)
    failures.extend(nir_details)

    # BN 折叠对拍（conv_bn）与阴性对照（漏乘 gamma，权重级 + 前向级）
    bn_details, bn_got, bn_ref, bn_wrong = compare_bn_fold_layer(dump, failures)
    failures.extend(bn_details)
    g = nir.read(os.path.join(OUT, 'onnx_converted_conv_bn.nir'))
    bn_actual = {
        'conv weight': np.asarray(g.nodes['conv1'].weight),
        'conv bias': np.asarray(g.nodes['conv1'].bias),
        'gemm weight': np.asarray(g.nodes['gemm1'].weight),
        'gemm bias': np.asarray(g.nodes['gemm1'].bias),
    }
    for name, wrong_w in bn_wrong.items():
        d_neg = max_rel_diff(bn_actual[name], wrong_w)
        if not (d_neg > BN_FOLD_NEGATIVE_MIN):
            failures.append(f'negative control FAILED: conv_bn {name} without gamma only differs {d_neg:.3e} (must > {BN_FOLD_NEGATIVE_MIN})')
    # 前向级阴性对照：漏乘 gamma 的错折叠权重直接前向 vs 原模型输出
    x = bn_input_array((1, 2, 6, 6))
    fwd_wrong = conv2d_valid_stride1(x, bn_wrong['conv weight'], bn_wrong['conv bias'])
    fwd_wrong = np.maximum(fwd_wrong, 0.0).reshape(1, -1) @ bn_wrong['gemm weight'].T + bn_wrong['gemm bias']
    d_fwd_neg = max_rel_diff(fwd_wrong, bn_ref)
    if not (d_fwd_neg > BN_FOLD_NEGATIVE_MIN):
        failures.append(f'negative control FAILED: conv_bn forward without gamma only differs {d_fwd_neg:.3e} (must > {BN_FOLD_NEGATIVE_MIN})')

    # maxPoolAsAvg 读回与阴性对照（改错一个 AvgPool2d 字段必须报出差异）
    mp_details, mp_got = compare_maxpool_layer(dump, failures)
    failures.extend(mp_details)
    corrupted3 = json.loads(json.dumps(dump))
    corrupted3['fixtures']['maxpool']['nirMaxpoolAsAvg']['avgpool']['kernel_size'] = [3, 3]
    neg3 = compare_maxpool_layer(corrupted3, [])
    if not any('AvgPool2d fields differ from node dump' in d for d in neg3[0]):
        failures.append('negative control FAILED: corrupted AvgPool2d field went unnoticed')

    # 阴性对照 1：改错一个 checksum，必须报出差异
    corrupted = json.loads(json.dumps(dump))
    first_key = sorted(corrupted['fixtures']['linear_only']['initializers'])[0]
    corrupted['fixtures']['linear_only']['initializers'][first_key]['md5'] = '0' * 32
    neg1 = compare_onnx_layer(corrupted, [])
    if not any('md5' in d for d in neg1):
        failures.append('negative control FAILED: corrupted initializer checksum went unnoticed')

    # 阴性对照 2：改错一条 NIR 边，必须报出差异
    corrupted2 = json.loads(json.dumps(dump))
    corrupted2['fixtures']['linear_only']['nir']['edgePairs'][0][1] = 'y'
    neg2 = compare_nir_layer(corrupted2, [])
    if not any('edges differ from node dump' in d or 'nir edges' in d for d in neg2):
        failures.append('negative control FAILED: corrupted nir edge went unnoticed')

    if failures:
        print('\nONNX CROSS CHECKS FAILED:')
        for f_ in failures:
            print(' -', f_)
        return 1
    print('\nALL ONNX CROSS CHECKS PASSED '
          f'({len(DECLARED)} fixtures: onnx-lib decode vs node dump, nir-lib read-back, '
          'bn-fold forward vs original-onnx forward, maxpool-as-avg read-back, 4 negative controls)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
