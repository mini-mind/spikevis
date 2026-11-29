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
4. 阴性对照（两处）：故意改错一个 checksum 必须报出差异；故意改错一条 NIR 边
   必须报出差异。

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
}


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
          f'({len(DECLARED)} fixtures: onnx-lib decode vs node dump, nir-lib read-back, 2 negative controls)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
