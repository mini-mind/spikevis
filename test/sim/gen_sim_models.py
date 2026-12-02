#!/usr/bin/env python3
"""用官方 nir 库确定性生成对拍模型，写到 test/output/sim/（已 gitignore）。

五个模型：
  sample_chain.nir  Input(4) -> Linear(8,4) -> LIF -> Linear(2,8) -> Output
  cuba_conv.nir     Input(2,8,8) -> Conv2d(4,2,3,3,padding='same') -> CubaLIF
                    -> AvgPool2d(2,2) -> Flatten(start_dim=0) -> Affine(3,·) -> Output
  all_types_sim.nir 19 种节点全覆盖（每种节点至少出现在一条可执行路径上）
  recurrent.nir     LIF -> Linear -> 回到同一 LIF 的自环（环上回边读上一步输出）
  nonsquare_conv.nir 非方形核 Conv2d（官方 1.0.8 形状推断按 weight.shape[2] 推
                    所有空间维，声明的 Output 形状与真实执行不一致；引擎与 numpy
                    参照都按真实核尺寸执行，两者一致即可）

全部权重来自 np.random.default_rng(20261130)，脚本幂等（每次运行产出相同文件）。

用法：CUDA_VISIBLE_DEVICES= .venv/bin/python test/sim/gen_sim_models.py
"""

import os
import sys

import numpy as np

import nir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'test', 'output', 'sim')

SEED = 20261130


def f32(x):
    return np.asarray(x, dtype=np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ------------------------------------------------------------------
    # (a) sample_chain：Input(4) -> Linear(8,4) -> LIF -> Linear(2,8) -> Output
    # ------------------------------------------------------------------
    nodes = {
        'input': nir.Input(input_type=np.array([4])),
        'linear1': nir.Linear(weight=rng.uniform(-0.4, 0.4, size=(8, 4)).astype(np.float32)),
        'lif1': nir.LIF(
            tau=f32(rng.uniform(0.02, 0.05, size=(8,))),
            r=f32(rng.uniform(0.8, 1.2, size=(8,))),
            v_leak=np.zeros(8, dtype=np.float32),
            v_threshold=np.full(8, 0.2, dtype=np.float32),
            v_reset=np.full(8, 0.05, dtype=np.float32),
        ),
        'linear2': nir.Linear(weight=rng.uniform(-0.5, 0.5, size=(2, 8)).astype(np.float32)),
        'output': nir.Output(output_type=np.array([2])),
    }
    edges = [('input', 'linear1'), ('linear1', 'lif1'), ('lif1', 'linear2'), ('linear2', 'output')]
    nir.write(os.path.join(OUT, 'sample_chain.nir'), nir.NIRGraph(nodes=nodes, edges=edges))
    print('wrote sample_chain.nir')

    # ------------------------------------------------------------------
    # (b) cuba_conv：Conv2d('same') -> CubaLIF -> AvgPool2d -> Flatten -> Affine
    # ------------------------------------------------------------------
    conv_w = rng.uniform(-0.3, 0.3, size=(4, 2, 3, 3)).astype(np.float32)
    conv = nir.Conv2d(
        input_shape=(8, 8), weight=conv_w, stride=1, padding='same',
        dilation=1, groups=1, bias=np.full(4, 0.05, dtype=np.float32),
    )
    cuba_shape = (4, 8, 8)
    nodes = {
        'input': nir.Input(input_type=np.array([2, 8, 8])),
        'conv2d1': conv,
        'cubalif1': nir.CubaLIF(
            tau_syn=f32(rng.uniform(0.008, 0.02, size=cuba_shape)),
            tau_mem=f32(rng.uniform(0.03, 0.06, size=cuba_shape)),
            r=np.ones(cuba_shape, dtype=np.float32),
            v_leak=np.zeros(cuba_shape, dtype=np.float32),
            v_threshold=np.full(cuba_shape, 0.1, dtype=np.float32),
            v_reset=np.full(cuba_shape, 0.02, dtype=np.float32),
        ),
        'avgpool1': nir.AvgPool2d(
            kernel_size=np.array([2, 2]), stride=np.array([2, 2]), padding=np.array([0, 0]),
        ),
        # start_dim=0：把 (4,4,4) 整体压成 (64,)，供 Affine(3,64) 使用
        'flatten1': nir.Flatten(input_type=np.array([4, 4, 4]), start_dim=0, end_dim=-1),
        'affine1': nir.Affine(
            weight=rng.uniform(-0.2, 0.2, size=(3, 64)).astype(np.float32),
            bias=rng.uniform(-0.05, 0.05, size=(3,)).astype(np.float32),
        ),
        'output': nir.Output(output_type=np.array([3])),
    }
    edges = [
        ('input', 'conv2d1'), ('conv2d1', 'cubalif1'), ('cubalif1', 'avgpool1'),
        ('avgpool1', 'flatten1'), ('flatten1', 'affine1'), ('affine1', 'output'),
    ]
    nir.write(os.path.join(OUT, 'cuba_conv.nir'), nir.NIRGraph(nodes=nodes, edges=edges))
    print('wrote cuba_conv.nir')

    # ------------------------------------------------------------------
    # (c) all_types_sim：19 种节点全覆盖，每种至少在一条可执行路径上
    #     分支 1：Input(4) -> Delay -> Threshold -> LI -> Output
    #       （Threshold 阈值 0.8，输入含精确 0.8 → 阴性对照"严格大于改大于等于"必变红）
    #     分支 2：Input(3) -> IF -> Scale -> CubaLI -> Output
    #       （IF r=500、恒输入 1.0：新语义 Δv=r·x·dt 舍入到精确 1.0，
    #        v 走 1,2,3,… 在 2.0 精确撞阈值 → ge 对照必变红）
    #     分支 3：Input(2,4,4) -> Conv2d -> SumPool2d -> Flatten -> I -> Output
    #     分支 4：Input(1,5) -> Conv1d -> CubaLIF -> Affine -> Output
    #     分支 5：Input(2) -> 子图[Input -> Linear -> LIF -> Output] -> Linear -> Output
    # ------------------------------------------------------------------
    sub_nodes = {
        'sin': nir.Input(input_type=np.array([2])),
        'slin': nir.Linear(weight=f32(rng.uniform(0.1, 0.5, size=(2, 2)))),
        'slif': nir.LIF(
            tau=np.full(2, 0.03, dtype=np.float32),
            r=np.ones(2, dtype=np.float32),
            v_leak=np.zeros(2, dtype=np.float32),
            v_threshold=np.full(2, 0.3, dtype=np.float32),
            v_reset=np.zeros(2, dtype=np.float32),
        ),
        'sout': nir.Output(output_type=np.array([2])),
    }
    subgraph = nir.NIRGraph(
        nodes=sub_nodes,
        edges=[('sin', 'slin'), ('slin', 'slif'), ('slif', 'sout')],
    )
    nodes = {
        'in4': nir.Input(input_type=np.array([4])),
        'delay1': nir.Delay(delay=f32([0.007, 0.0, 0.013, 0.004])),
        'thr1': nir.Threshold(threshold=np.full(4, 0.8, dtype=np.float32)),
        'li1': nir.LI(
            tau=np.full(4, 0.03, dtype=np.float32),
            r=np.ones(4, dtype=np.float32),
            v_leak=np.full(4, 0.1, dtype=np.float32),
        ),
        'out4': nir.Output(output_type=np.array([4])),
        'in3': nir.Input(input_type=np.array([3])),
        'if1': nir.IF(
            r=np.full(3, 500.0, dtype=np.float32),
            v_threshold=np.full(3, 2.0, dtype=np.float32),
            v_reset=np.zeros(3, dtype=np.float32),
        ),
        'scale1': nir.Scale(scale=f32([2.0, 0.5, 1.5])),
        'cubali1': nir.CubaLI(
            tau_syn=np.full(3, 0.015, dtype=np.float32),
            tau_mem=np.full(3, 0.04, dtype=np.float32),
            r=np.full(3, 0.8, dtype=np.float32),
            v_leak=np.full(3, 0.05, dtype=np.float32),
            w_in=np.ones(3, dtype=np.float32),
        ),
        'out3a': nir.Output(output_type=np.array([3])),
        'in2x4': nir.Input(input_type=np.array([2, 4, 4])),
        'conv2d1': nir.Conv2d(
            input_shape=(4, 4), weight=rng.uniform(-0.15, 0.35, size=(3, 2, 3, 3)).astype(np.float32),
            stride=1, padding='valid', dilation=1, groups=1,
            bias=np.full(3, 0.05, dtype=np.float32),
        ),
        'sumpool1': nir.SumPool2d(
            kernel_size=np.array([2, 2]), stride=np.array([2, 2]), padding=np.array([0, 0]),
        ),
        'flatten1': nir.Flatten(input_type=np.array([3, 1, 1]), start_dim=0, end_dim=-1),
        'i1': nir.I(r=f32([1.2, 0.7, 1.0])),
        'out3b': nir.Output(output_type=np.array([3])),
        'in1x5': nir.Input(input_type=np.array([1, 5])),
        'conv1d1': nir.Conv1d(
            input_shape=5, weight=rng.uniform(-0.2, 0.4, size=(2, 1, 3)).astype(np.float32),
            stride=1, padding='valid', dilation=1, groups=1,
            bias=np.full(2, 0.05, dtype=np.float32),
        ),
        'cubalif1': nir.CubaLIF(
            tau_syn=np.full((2, 3), 0.01, dtype=np.float32),
            tau_mem=np.full((2, 3), 0.03, dtype=np.float32),
            r=np.ones((2, 3), dtype=np.float32),
            v_leak=np.zeros((2, 3), dtype=np.float32),
            v_threshold=np.full((2, 3), 0.2, dtype=np.float32),
            v_reset=np.full((2, 3), 0.05, dtype=np.float32),
        ),
        # (2,3) -> (6,)，供 Affine(4,6) 使用
        'flatten2': nir.Flatten(input_type=np.array([2, 3]), start_dim=0, end_dim=-1),
        'affine1': nir.Affine(
            weight=rng.uniform(-0.3, 0.3, size=(4, 6)).astype(np.float32),
            bias=np.zeros(4, dtype=np.float32),
        ),
        'out4c': nir.Output(output_type=np.array([4])),
        'in2': nir.Input(input_type=np.array([2])),
        'sub1': subgraph,
        'linear1': nir.Linear(weight=rng.uniform(-0.4, 0.4, size=(3, 2)).astype(np.float32)),
        'out3c': nir.Output(output_type=np.array([3])),
    }
    edges = [
        ('in4', 'delay1'), ('delay1', 'thr1'), ('thr1', 'li1'), ('li1', 'out4'),
        ('in3', 'if1'), ('if1', 'scale1'), ('scale1', 'cubali1'), ('cubali1', 'out3a'),
        ('in2x4', 'conv2d1'), ('conv2d1', 'sumpool1'), ('sumpool1', 'flatten1'),
        ('flatten1', 'i1'), ('i1', 'out3b'),
        ('in1x5', 'conv1d1'), ('conv1d1', 'cubalif1'), ('cubalif1', 'flatten2'),
        ('flatten2', 'affine1'), ('affine1', 'out4c'),
        ('in2', 'sub1'), ('sub1', 'linear1'), ('linear1', 'out3c'),
    ]
    nir.write(os.path.join(OUT, 'all_types_sim.nir'), nir.NIRGraph(nodes=nodes, edges=edges))
    print('wrote all_types_sim.nir')

    # ------------------------------------------------------------------
    # (d) recurrent：LIF -> Linear -> 回到同一 LIF（回边读上一步输出）
    # ------------------------------------------------------------------
    nodes = {
        'input': nir.Input(input_type=np.array([3])),
        'lif1': nir.LIF(
            tau=np.full(3, 0.04, dtype=np.float32),
            r=np.full(3, 1.0, dtype=np.float32),
            v_leak=np.zeros(3, dtype=np.float32),
            # 新语义下稳态 v ≈ r·x̄ ≈ 0.15-0.25（+尖峰瞬态），阈值取 0.2 保发放
            v_threshold=np.full(3, 0.2, dtype=np.float32),
            v_reset=np.zeros(3, dtype=np.float32),
        ),
        'linear1': nir.Linear(weight=f32(rng.uniform(0.0, 0.4, size=(3, 3)))),
        'output': nir.Output(output_type=np.array([3])),
    }
    edges = [('input', 'lif1'), ('lif1', 'linear1'), ('linear1', 'lif1'), ('lif1', 'output')]
    nir.write(os.path.join(OUT, 'recurrent.nir'), nir.NIRGraph(nodes=nodes, edges=edges))
    print('wrote recurrent.nir')

    # ------------------------------------------------------------------
    # (e) nonsquare_conv：非方形核 Conv2d，单独成图。
    #     官方按 weight.shape[2]=3 推所有空间维 → 声明输出 (3,4,4)；
    #     真实卷积输出是 (3,4,5)（H: 6-3+1=4，W: 6-2+1=5）。
    #     Output 的声明形状取官方推断值，文件可被官方 read 正常读回；
    #     引擎与 numpy 参照都按真实核尺寸执行，二者一致即对拍通过。
    # ------------------------------------------------------------------
    conv = nir.Conv2d(
        input_shape=(6, 6), weight=rng.uniform(-0.3, 0.3, size=(3, 2, 3, 2)).astype(np.float32),
        stride=1, padding='valid', dilation=1, groups=1,
        bias=np.full(3, 0.02, dtype=np.float32),
    )
    nodes = {
        'input': nir.Input(input_type=np.array([2, 6, 6])),
        'conv2d1': conv,
        'output': nir.Output(output_type=conv.output_type['output']),
    }
    edges = [('input', 'conv2d1'), ('conv2d1', 'output')]
    nir.write(os.path.join(OUT, 'nonsquare_conv.nir'), nir.NIRGraph(nodes=nodes, edges=edges))
    print('wrote nonsquare_conv.nir')

    print('all models written to', OUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
