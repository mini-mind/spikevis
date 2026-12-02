#!/usr/bin/env python3
"""桥 3（EEG 解码示例）的 python 侧数值对拍（npm test 链的收尾段之一）。

前置：node --test 的 test/eegnetOnnx.test.mjs 已把引擎 logits 落盘到
test/output/eegnet_engine_logits.json（同一 LCG 输入、同一 .nir）。

本脚本用 .venv 里的官方 nir 库独立读回 public/samples/eegnet_relu.nir，用
numpy **独立重实现** NIR 语义的前向（Conv2d same/valid、Threshold heaviside、
AvgPool2d、Flatten、Affine），与引擎 logits 对拍：

1. 数值判据（跑前写死）：argmax 一致且 logits 最大相对差 <= 1e-3。
2. 阴性对照：把读回权重的某一项扰动 10%，对拍差必须放大到 > 1e-3（否则对拍无效）。
3. 模拟参照（不设判据，如实报告）：若 data/eegmmidb/models/eegnet_relu_check.json
   存在（训练机本地才有），报告 torch 模拟 logits 与 NIR 的差——两者语义不同
   （torch ReLU 是模拟值 max(0,x)，NIR Threshold 是 heaviside 0/1 指示），
   差值大是语义使然，不当数值误差判。

判据依据：引擎与 numpy 参考是同一 NIR 文档的两种独立实现，语义相同，差值只来自
float32 运算次序，<= 1e-3 是宽松上限（实测 ~1e-7 量级）。
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import nir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NIR_PATH = os.path.join(ROOT, 'public', 'samples', 'eegnet_relu.nir')
ENGINE_JSON = os.path.join(ROOT, 'test', 'output', 'eegnet_engine_logits.json')
TORCH_CHECK = os.path.join(ROOT, 'data', 'eegmmidb', 'models', 'eegnet_relu_check.json')

TOL = 1e-3          # 数值判据（跑前写死）
NEG_MIN = 1e-3      # 阴性对照的最小差
SEED = 12345        # 与 node/test、train_eegnet.py 同一 LCG 种子


def lcg_input(seed, n):
    """与 node 侧 lcgInput / train_eegnet.py LcgRandom 同一算法（整数域，跨语言逐位一致）。"""
    out = np.empty(n, dtype=np.float32)
    x = seed
    for i in range(n):
        x = (1103515245 * x + 12345) % 2147483648
        out[i] = np.float32((x - 1073741824) / 1073741824)
    return out


def _pair(v):
    """NIR 字段可能是标量 int 或 [h, w] 数组；归一成二元组 python int。"""
    arr = np.asarray(v).ravel()
    if arr.size == 1:
        return (int(arr[0]), int(arr[0]))
    return (int(arr[0]), int(arr[1]))


def conv2d_nir(x, w, b, stride, padding, dilation, groups):
    """NIR Conv2d 语义的 numpy 前向。x [C,H,W]，w [Cout,CinG,kH,kW]。

    padding: 'same'（总填充 = dilation*(k-1)，左 floor(total/2)，输出 = ceil(n/stride)）
             或 'valid'（0 填充）。
    数值约定与 JS 引擎逐位对齐：float64 累加（ci -> ky -> kx 次序），bias 在 float64
    域相加，存回时才舍入 float32——heaviside 阈值会把边界舍入差放大成 0/1 翻转，
    所以累加域与次序必须与引擎一致。
    """
    cout, cin_g, kh, kw = w.shape
    c, h, wd = x.shape
    sh, sw = stride
    dh, dw = dilation
    assert c == cin_g * groups, f'conv 输入通道 {c} != weight 通道 {cin_g}x{groups}'
    if padding == 'same':
        total_h = dh * (kh - 1)
        left_h = total_h // 2
        total_w = dw * (kw - 1)
        left_w = total_w // 2
        out_h = math.ceil(h / sh)
        out_w = math.ceil(wd / sw)
        pad_h = (left_h, total_h - left_h)
        pad_w = (left_w, total_w - left_w)
    elif padding == 'valid':
        out_h = (h - dh * (kh - 1)) // sh
        out_w = (wd - dw * (kw - 1)) // sw
        pad_h = (0, 0)
        pad_w = (0, 0)
    else:
        raise ValueError(f'unsupported padding {padding!r}')
    xf = x.astype(np.float64)
    wf = w.astype(np.float64)
    bf = np.asarray(b, dtype=np.float64)
    out = np.zeros((cout, out_h, out_w), dtype=np.float32)
    cpg = cout // groups  # 每组输出通道
    for o in range(cout):
        g0 = (o // cpg) * cin_g
        for oy in range(out_h):
            for ox in range(out_w):
                s = 0.0
                for ci in range(cin_g):
                    for ky in range(kh):
                        yy = oy * sh - pad_h[0] + ky * dh
                        if yy < 0 or yy >= h:
                            continue
                        for kx in range(kw):
                            xx = ox * sw - pad_w[0] + kx * dw
                            if xx < 0 or xx >= wd:
                                continue
                            s += wf[o, ci, ky, kx] * xf[g0 + ci, yy, xx]
                out[o, oy, ox] = np.float32(s + bf[o])
    return out


def avgpool2d_nir(x, kernel, stride, padding):
    """NIR AvgPool2d：kernel/stride 为 (H, W)，padding (H, W) 两侧对称；0 计入平均。

    与引擎同序（ky -> kx）float64 累加、除后舍入 float32。
    """
    c, h, wd = x.shape
    kh, kw = kernel
    sh, sw = stride
    ph, pw = padding
    xf = np.pad(x.astype(np.float64), ((0, 0), (ph, ph), (pw, pw)))
    out_h = (h + 2 * ph - kh) // sh + 1
    out_w = (wd + 2 * pw - kw) // sw + 1
    out = np.zeros((c, out_h, out_w), dtype=np.float32)
    denom = kh * kw
    for oy in range(out_h):
        for ox in range(out_w):
            acc = np.zeros(c, dtype=np.float64)
            for ky in range(kh):
                for kx in range(kw):
                    acc += xf[:, oy * sh + ky, ox * sw + kx]
            out[:, oy, ox] = (acc / denom).astype(np.float32)
    return out


def nir_forward(g, x):
    """按拓扑序跑 NIR 图（一般线性图；多入边求和）。返回 Output 节点值。"""
    nodes = g.nodes
    edges = list(g.edges)
    values = {}
    input_nodes = [k for k, v in nodes.items() if isinstance(v, nir.Input)]
    assert len(input_nodes) == 1, f'期望单输入，得到 {input_nodes}'
    values[input_nodes[0]] = x
    indeg = {k: 0 for k in nodes}
    for _, b in edges:
        indeg[b] += 1
    ready = [k for k in nodes if indeg[k] == 0]
    order = []
    while ready:
        k = ready.pop()
        order.append(k)
        for a, b in edges:
            if a == k:
                indeg[b] -= 1
                if indeg[b] == 0:
                    ready.append(b)
    assert len(order) == len(nodes), '图有环或不可达节点'

    for k in order:
        v = nodes[k]
        if isinstance(v, nir.Input):
            continue
        # 输入 = 所有入边源的和（本图每节点恰一条入边）
        srcs = [a for a, b in edges if b == k]
        xin = values[srcs[0]]
        for s in srcs[1:]:
            xin = xin + values[s]
        if isinstance(v, nir.Conv2d):
            stride = _pair(v.stride)
            dilation = _pair(v.dilation)
            y = conv2d_nir(xin, np.asarray(v.weight, dtype=np.float32),
                           np.asarray(v.bias, dtype=np.float32), stride, v.padding, dilation, v.groups)
        elif isinstance(v, nir.AvgPool2d):
            y = avgpool2d_nir(xin, _pair(v.kernel_size), _pair(v.stride), _pair(v.padding))
        elif isinstance(v, nir.Threshold):
            y = (xin > np.asarray(v.threshold, dtype=np.float32)).astype(np.float32)
        elif isinstance(v, nir.Flatten):
            y = xin.reshape(-1).astype(np.float32)
        elif isinstance(v, (nir.Affine,)):
            # 引擎的 Linear/Affine：float64 累加 + bias，存回舍入 float32
            y = (xin.astype(np.float64) @ np.asarray(v.weight, dtype=np.float64).T
                 + np.asarray(v.bias, dtype=np.float64)).astype(np.float32)
        elif isinstance(v, nir.Linear):
            y = (xin.astype(np.float64) @ np.asarray(v.weight, dtype=np.float64).T).astype(np.float32)
        elif isinstance(v, nir.Output):
            y = xin
        else:
            raise ValueError(f'未支持的节点类型 {type(v).__name__}')
        values[k] = y
    out_nodes = [k for k, v in nodes.items() if isinstance(v, nir.Output)]
    assert len(out_nodes) == 1, f'期望单输出，得到 {out_nodes}'
    return values[out_nodes[0]]


def max_rel_diff(a, b):
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = np.maximum(np.abs(b64), 1e-12)
    return float(np.max(np.abs(a64 - b64) / denom))


def main():
    failures = []
    # type_check=False：官方 nir 1.0.8 的 Conv2d 类型推断把 weight.shape[2]（第一空间维
    # 核尺寸）当所有空间维的核尺寸用，非方形核（本模型的 (1,63)/(64,1)/(1,8)）会推出
    # 错误形状而在 infer_types 抛错——官方库已知缺陷（本仓库 engine.js 头注释有实测记录）。
    # 节点级断言（padding 字符串等）不依赖该开关，仍然生效；结构以本脚本的 numpy 前向为准。
    g = nir.read(NIR_PATH, type_check=False)
    x = lcg_input(SEED, 64 * 480).reshape(1, 64, 480)
    ref = nir_forward(g, x).ravel()
    print('numpy NIR forward logits:', ref.tolist())

    if not os.path.exists(ENGINE_JSON):
        failures.append(f'缺引擎 logits 落盘 {ENGINE_JSON}（先跑 node --test 的 eegnetOnnx.test.mjs）')
    else:
        with open(ENGINE_JSON) as fh:
            eng = json.load(fh)
        # 输入同源性：md5 必须与本脚本 LCG 一致（防两边输入不同还"对上了"）
        raw = lcg_input(SEED, 64 * 480)
        md5 = hashlib.md5(raw.tobytes()).hexdigest()
        if eng['input_md5'] != md5:
            failures.append(f"输入 md5 不一致：engine {eng['input_md5']} != python {md5}")
        got = np.asarray(eng['logits_nir_engine'], dtype=np.float64)
        d = max_rel_diff(got, ref)
        argmax_ok = int(np.argmax(got)) == int(np.argmax(ref))
        print(f'engine vs numpy-NIR: max rel diff {d:.3e} (tol {TOL}), argmax equal: {argmax_ok}')
        if not (d <= TOL):
            failures.append(f'引擎与 numpy 参考差 {d:.3e} > {TOL}')
        if not argmax_ok:
            failures.append('引擎与 numpy 参考 argmax 不一致')

        # 阴性对照：扰动 fc 权重一项，差必须放大（对拍真正在比对权重，不是恒真）
        g2 = nir.read(NIR_PATH, type_check=False)
        aff = next(v for v in g2.nodes.values() if isinstance(v, nir.Affine))
        w = np.asarray(aff.weight, dtype=np.float32).copy()
        w[0, 0] *= 1.1
        aff.weight = w
        ref_mut = nir_forward(g2, x).ravel()
        d_mut = max_rel_diff(got, ref_mut)
        print(f'negative control (perturbed weight): max rel diff {d_mut:.3e} (must > {NEG_MIN})')
        if not (d_mut > NEG_MIN):
            failures.append(f'阴性对照未变红：扰动后差 {d_mut:.3e} <= {NEG_MIN}')

    # 模拟参照（语义不同，不设判据，如实报告）
    if os.path.exists(TORCH_CHECK):
        with open(TORCH_CHECK) as fh:
            chk = json.load(fh)
        lt = np.asarray(chk['logits_torch_analog'], dtype=np.float64).ravel()
        print('torch analog logits:', lt.tolist())
        print(f'INFO: torch(analog ReLU) vs NIR(heaviside) max rel diff {max_rel_diff(ref, lt):.3e}, '
              f'argmax torch={int(np.argmax(lt))} nir={int(np.argmax(ref))} —— 语义不同（模拟值 vs 0/1 指示），不设判据')

    if failures:
        print('FAIL:', failures, file=sys.stderr)
        sys.exit(1)
    print('eegnet cross-check PASS')


if __name__ == '__main__':
    main()
