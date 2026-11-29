#!/usr/bin/env python3
"""
复杂 NIR 测试锚点模型生成器（2026-11-29 起为"测试链现场生成"的唯一事实源）。

背景（换新锚点裁定）：旧锚点 complex_nir_test_model.nir 是 nir 1.0.6 时代跑本脚本
旧版写出的二进制（含无种子的随机权重），逐位复现已证实不可行；2026-11-29 用户裁决
换新锚点——本脚本用钉住的 nir 1.0.8 API + 固定种子现场生成，旧二进制已删除。

确定性约定（判据，跑前写死）：
- 种子 np.random.seed(20261129)：numpy 对 legacy RandomState 的 MT19937 流有跨版本
  兼容承诺，权重序列只由种子决定。
- 结构与元数据全部硬编码（12 节点 / 11 边 / 算子清单），不依赖随机数。
- 每次调用只写一个文件：本进程的首次 HDF5 写字节逐位可复现（实测 5 进程同哈希）；
  同进程内的第二次写会因 h5py 内部状态产生不同字节，故本脚本禁止任何二次写。
  由此，下方 FROZEN_SHA256 对"文件原始字节"成立，尾部自校验直接比对原始字节。
- 环境绑定：哈希对 uv.lock 锁定的 nir==1.0.8 + h5py + numpy 有效；升级任一依赖
  须重跑本脚本核对哈希，不一致先定位（官方行为变更）再更新冻结值并披露。
- 冻结值本身在生成路径无关性下成立（写到任何文件名字节相同，实测）。

用法：.venv/bin/python test/create_complex_nir.py
（写出到本脚本同目录的 complex_nir_test_model.nir，与 npm test 链首的调用一致。）
"""

import hashlib
import os
import sys

import numpy as np

np.random.seed(20261129)

from nir import (  # noqa: E402  （种子必须在 import 后任何随机消费前设好）
    Affine, Delay, I, IF, Input, LIF, LI, Linear, NIRGraph, Output, Scale,
    Threshold, read, write,
)

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'complex_nir_test_model.nir')

# 新锚点冻结哈希：由本脚本（nir==1.0.8，种子 20261129）写出后实测，改任何
# 结构/权重/元数据/依赖版本都会失配并在此非零退出。
FROZEN_SHA256 = 'de798780716bdc86f555f5e9986cf1effb0ce09ec334d28621e9e5b34343173e'


def create_complex_nir_model():
    """创建一个包含多种 NIR 算子的复杂测试模型（结构与旧锚点一致，权重为种子化新值）"""
    input_node = Input(
        input_type={'input': np.array([784], dtype=np.int32)},  # int32：与旧锚点的 shape dtype 判据一致（旧版 nir 写出为 i32）
        metadata={'name': 'input_layer', 'description': 'MNIST图像输入'},
    )
    linear1 = Linear(
        weight=np.random.randn(512, 784).astype(np.float32),
        metadata={'name': 'linear1', 'description': '第一层线性变换'},
    )
    scale1 = Scale(
        scale=np.random.randn(512).astype(np.float32),
        metadata={'name': 'scale1', 'description': '缩放层'},
    )
    affine1 = Affine(
        weight=np.random.randn(256, 512).astype(np.float32),
        bias=np.random.randn(256).astype(np.float32),
        metadata={'name': 'affine1', 'description': '第一层仿射变换'},
    )
    threshold1 = Threshold(
        threshold=np.random.randn(256).astype(np.float32),
        metadata={'name': 'threshold1', 'description': '阈值层'},
    )
    delay1 = Delay(
        delay=np.random.randn(256).astype(np.float32),
        metadata={'name': 'delay1', 'description': '延迟层'},
    )
    lif1 = LIF(
        tau=np.random.randn(256).astype(np.float32) * 20.0 + 20.0,
        r=np.random.randn(256).astype(np.float32) * 0.5 + 1.0,
        v_leak=np.random.randn(256).astype(np.float32) * 0.1,
        v_threshold=np.random.randn(256).astype(np.float32) * 0.5 + 1.0,
        v_reset=np.random.randn(256).astype(np.float32) * 0.1,
        metadata={'name': 'lif1', 'description': 'LIF神经元层'},
    )
    li1 = LI(
        tau=np.random.randn(256).astype(np.float32) * 20.0 + 20.0,
        r=np.random.randn(256).astype(np.float32) * 0.5 + 1.0,
        v_leak=np.random.randn(256).astype(np.float32) * 0.1,
        metadata={'name': 'li1', 'description': 'LI神经元层'},
    )
    if1 = IF(
        r=np.random.randn(256).astype(np.float32) * 0.5 + 1.0,
        v_threshold=np.random.randn(256).astype(np.float32) * 0.5 + 1.0,
        v_reset=np.random.randn(256).astype(np.float32) * 0.1,
        metadata={'name': 'if1', 'description': 'IF神经元层'},
    )
    integrator1 = I(
        r=np.random.randn(256).astype(np.float32) * 0.5 + 1.0,
        metadata={'name': 'integrator1', 'description': '积分器层'},
    )
    output_layer = Affine(
        weight=np.random.randn(10, 256).astype(np.float32),
        bias=np.random.randn(10).astype(np.float32),
        metadata={'name': 'output_layer', 'description': '最终输出层'},
    )
    output_node = Output(
        output_type={'output': np.array([10], dtype=np.int32)},  # 同上，int32
        metadata={'name': 'output_node', 'description': '模型输出'},
    )

    nodes = {
        'input': input_node,
        'linear1': linear1,
        'scale1': scale1,
        'affine1': affine1,
        'threshold1': threshold1,
        'delay1': delay1,
        'lif1': lif1,
        'li1': li1,
        'if1': if1,
        'integrator1': integrator1,
        'output_layer': output_layer,
        'output': output_node,
    }
    edges = [
        ('input', 'linear1'),            # 784 -> 512
        ('linear1', 'scale1'),           # 512 -> 512
        ('scale1', 'affine1'),           # 512 -> 256
        ('affine1', 'threshold1'),       # 256 -> 256
        ('threshold1', 'delay1'),        # 256 -> 256
        ('delay1', 'lif1'),              # 256 -> 256
        ('lif1', 'li1'),                 # 256 -> 256
        ('li1', 'if1'),                  # 256 -> 256
        ('if1', 'integrator1'),          # 256 -> 256
        ('integrator1', 'output_layer'), # 256 -> 10
        ('output_layer', 'output'),      # 10 -> 10
    ]
    return NIRGraph(
        nodes=nodes,
        edges=edges,
        metadata={
            'name': 'complex_nir_test_model',
            'description': '包含多种NIR算子的复杂测试模型',
            'author': 'NIR Test Suite',
            'version': '1.0.0',
            'created_date': '2024-01-01',
            'operators': [
                'Input', 'Linear', 'Scale', 'Affine', 'Threshold', 'Delay',
                'LIF', 'LI', 'IF', 'I', 'Output',
            ],
        },
    )


def main():
    graph = create_complex_nir_model()
    write(OUT_PATH, graph)  # 本进程首次且唯一一次 HDF5 写（见头注释确定性约定）

    raw = open(OUT_PATH, 'rb').read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != FROZEN_SHA256:
        # 自校验失败即硬失败：环境漂移或生成器被改，绝不带病进测试链（P48）
        print(f'自校验失败：写出 sha256 {digest} != 冻结值 {FROZEN_SHA256}', file=sys.stderr)
        sys.exit(1)

    loaded = read(OUT_PATH)  # 官方库默认读回自检（含类型检查）
    assert len(loaded.nodes) == 12, f'读回节点数 {len(loaded.nodes)} != 12'
    print(f'create_complex_nir: 写出 {OUT_PATH} ({len(raw)} 字节), sha256 校验通过, 官方读回 12 节点/11 边')


if __name__ == '__main__':
    main()
