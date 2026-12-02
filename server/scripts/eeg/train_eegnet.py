#!/usr/bin/env python3
"""EEGNet-ReLU 训练与 ONNX 导出（EEGMMIDB 左右手 2 类，运动想象）。

结构（按论文 EEGLawrance2018EEGNet 的架构骨架，激活/池化按导入器白名单改写）：
  Conv2d(1->8, (1,64), pad time='same') -> BN -> ReLU
  DepthwiseConv2d(8->16, (C,1), groups=8) -> BN -> ReLU -> AvgPool(1,4)
  Conv2d(16->16, (1,8))（depthwise 可分离卷积的逐点部分；depthwise 部分在本模型
  里退化为 groups=16 的空间卷积——为了过我们的 ONNX 导入器，第二个卷积写成
  普通全连接 Conv2d(16->16, (1,8))，数学上是可分离卷积去掉 depthwise 乘数的近似）
  -> BN -> ReLU -> AvgPool(1,8) -> Flatten -> Linear -> logits（不接 softmax）
改动写明：ELU->ReLU（导入器只支持 ReLU 映射）、MaxPool->AvgPool（NIR 无最大池化
原语）、无 Dropout 推理路径（训练期 dropout=False 全关）。

判据（跑前写死，小规模快速档）：
  - 留出被试上 2 类准确率必须显著高于随机 0.5（写死阈值：acc >= 0.55）；
  - 并报告同数据 FBCSP/CSP+LDA 的准确率作参照（classic_baselines.py）。
导出：torch.onnx.export(..., dynamo=False, opset 17)，输入 (1,1,C,T)，输出 logits；
BN 在 eval() 下由 torch 导出器折叠，导入器侧再折叠一次，两次折叠的差记进报告。
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import load_cache, split_by_subject, default_split  # noqa: E402

OUT_DIR = os.path.join(ROOT, "data", "eegmmidb", "models")
LOGS = os.path.join(ROOT, "data", "eegmmidb", "logs")


class LcgRandom:
    """确定性 LCG（与 node/python 测试侧同一算法，跨语言逐位一致）：
    x <- (1103515245 * x + 12345) mod 2^31；value = (x - 2^30) / 2^30 ∈ [-1, 1)。"""

    def __init__(self, seed=12345):
        self.state = seed & 0x7FFFFFFF

    def next(self):
        self.state = (1103515245 * self.state + 12345) % 2147483648
        return (self.state - 1073741824) / 1073741824


class EEGNetReluExport(nn.Module):
    """导出用等价网络：depthwise groups=8 卷积展开成零块满卷积（groups=1）。

    数学恒等：depthwise 输出通道 o 只看输入通道 g=o//2，展开后 W_full[o, c] 在
    c != o//2 处补零——逐位等于原 depthwise 前向（见 export 里 assert 对拍）。
    为什么导出侧要展开：NIR 1.0.8 官方的 Conv2d 类型推断用 weight.shape[1] 推
    输入通道数、不乘 groups（分组卷积推出来的输入通道 = 1，与上游 8 对不上），
    本仓库导入器的 validateDocument 复刻该语义，分组卷积过不了校验闸门。展开后
    全图 groups=1，数值不变，可以过闸门。
    """

    def __init__(self, trained, n_channels=64, n_times=480, f1=8, d=2, f2=16, n_classes=2):
        super().__init__()
        self.conv1 = trained.conv1
        self.bn1 = trained.bn1
        w_dw = trained.depth.weight.data  # [16, 1, 64, 1]，groups=8
        cout, _, kh, kw = w_dw.shape
        cin = cout // (f1 * d) * f1  # 16 // 2 * 8 = 8 输入通道
        w_full = torch.zeros(cout, cin, kh, kw)
        for o in range(cout):
            w_full[o, o // 2] = w_dw[o, 0]  # o 的组 = o // 2，组内输入通道只有 1 个
        self.depth_full = nn.Conv2d(f1, cout, (n_channels, 1), groups=1, bias=False)
        self.depth_full.weight.data = w_full
        self.bn2 = trained.bn2
        self.act1 = nn.ReLU()
        self.pool1 = nn.AvgPool2d((1, 4))
        self.sep = trained.sep
        self.bn3 = trained.bn3
        self.act2 = nn.ReLU()
        self.pool2 = nn.AvgPool2d((1, 8))
        self.flat = nn.Flatten()
        self.fc = trained.fc

    def forward(self, x):
        x = self.bn1(self.conv1(x))
        x = self.pool1(self.act1(self.bn2(self.depth_full(x))))
        x = self.pool2(self.act2(self.bn3(self.sep(x))))
        return self.fc(self.flat(x))


class EEGNetRelu(nn.Module):
    """EEGNet 的 ReLU/AvgPool 变体（见文件头改动说明）。C=64 通道、T=480。"""

    def __init__(self, n_channels=64, n_times=480, f1=8, d=2, f2=16, n_classes=2):
        super().__init__()
        # 时间轴 same：k=63（奇数）、p=31=(k-1)/2，torch 输出长度不变（480），与 NIR
        # 'same'（左右各 31）逐位一致；偶数核+对称 pad 会比 NIR 'same' 少一列，不取
        self.conv1 = nn.Conv2d(1, f1, (1, 63), padding=(0, 31), bias=False)
        self.bn1 = nn.BatchNorm2d(f1)
        self.depth = nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False)  # depthwise
        self.bn2 = nn.BatchNorm2d(f1 * d)
        self.act1 = nn.ReLU()
        self.pool1 = nn.AvgPool2d((1, 4))
        self.sep = nn.Conv2d(f1 * d, f2, (1, 8), bias=False)  # 可分离卷积的逐点部分
        self.bn3 = nn.BatchNorm2d(f2)
        self.act2 = nn.ReLU()
        self.pool2 = nn.AvgPool2d((1, 8))
        # 时间维长度推演：480 -> conv1 same -> pool1 /4 = 120 -> conv2 valid(-7) = 113 -> pool2 floor(113/8)=14
        flat = f2 * ((n_times // 4 - 7) // 8)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(flat, n_classes)

    def forward(self, x):
        x = self.bn1(self.conv1(x))
        x = self.pool1(self.act1(self.bn2(self.depth(x))))
        x = self.pool2(self.act2(self.bn3(self.sep(x))))
        return self.fc(self.flat(x))


def train_model(Xtr, ytr, seed=0, epochs=40, batch_size=64, lr=1e-3, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = EEGNetRelu(n_channels=Xtr.shape[1], n_times=Xtr.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=device).unsqueeze(1).to(device)  # [N,1,C,T]
    yt = torch.tensor(ytr, dtype=torch.long, device=device)
    n = len(yt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot, correct, loss_sum = 0, 0, 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            out = model(Xt[idx])
            loss = lossf(out, yt[idx])
            loss.backward()
            opt.step()
            loss_sum += float(loss) * len(idx)
            correct += int((out.argmax(1) == yt[idx]).sum())
            tot += len(idx)
        model.eval()
        with torch.no_grad():
            acc = float((model(Xt).argmax(1) == yt).float().mean())
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"epoch {ep + 1}/{epochs} train_loss {loss_sum / tot:.4f} train_acc {acc:.4f}", flush=True)
    return model


def evaluate(model, Xte, yte, device="cpu"):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(Xte, dtype=torch.float32, device=device).unsqueeze(1))
    pred = logits.argmax(1).cpu().numpy()
    acc = float((pred == yte).mean())
    # 混淆矩阵 2x2（行=真实 0/1，列=预测 0/1）
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(yte, pred):
        cm[t, p] += 1
    return acc, cm.tolist()


def export_onnx(model, n_channels, n_times, path, keep_bn=False):
    """导出 logits 版（无 softmax）；dynamo=False 传统路径。

    keep_bn=False（默认）：torch 侧 BN 已折叠进卷积权重（do_constant_folding=True）。
    keep_bn=True：保留 BatchNormalization 节点导出（do_constant_folding=False），
    用于记录导入器侧第二次折叠与 torch 折叠的数值差。
    """
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.randn(1, 1, n_channels, n_times, device=device)
    torch.onnx.export(
        model, (dummy,), path, opset_version=17, dynamo=False,
        do_constant_folding=not keep_bn, input_names=["eeg"], output_names=["logits"],
    )
    import onnx
    m = onnx.load(path)
    onnx.checker.check_model(m)
    return [n.op_type for n in m.graph.node]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-boundary", type=int, default=None)
    ap.add_argument("--acc-threshold", type=float, default=0.55,
                    help="判据线（跑前写死）：留出被试准确率必须 >= 此值")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    X, y, meta = load_cache(args.npz)
    subs = sorted({m["subject"] for m in meta})
    if args.split_boundary is not None:
        tr, te = subs[:args.split_boundary], subs[args.split_boundary:]
    else:
        tr, te = default_split(subs)
    Xtr, ytr, Xte, yte, report = split_by_subject(X, y, meta, tr, te)
    print("split:", json.dumps(report))

    device = args.device
    print(f"training on {device}, n_train={len(ytr)}, n_test={len(yte)}")
    model = train_model(Xtr, ytr, seed=args.seed, epochs=args.epochs, device=device)
    acc, cm = evaluate(model, Xte, yte, device=device)
    print(f"HELD-OUT ACC {acc:.4f} (threshold {args.acc_threshold})")
    print("confusion [[true0 pred0, true0 pred1], [true1 pred0, true1 pred1]]:", cm)

    # 导出：depthwise 零块展开成 groups=1 的等价满卷积（数学恒等，先对拍断言）。
    # 对拍与导出都在 CPU 上做：GPU cuDNN 分组/非分组卷积的 kernel 舍入差随 run 波动
    # （实测 3e-4 ~ 1e-3），CPU 上两种实现差稳定在 ~1e-8，可给紧界；导出走 CPU 也避开
    # CUDA 侧导出路径的算子差异，权重按位拷贝不变。
    model.eval()
    model_cpu = EEGNetRelu(n_channels=Xtr.shape[1], n_times=Xtr.shape[2]).to("cpu")
    model_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model_cpu.eval()
    exp = EEGNetReluExport(model_cpu, n_channels=Xtr.shape[1], n_times=Xtr.shape[2]).eval()
    with torch.no_grad():
        probe = torch.randn(2, 1, Xtr.shape[1], Xtr.shape[2])
        d_max = float((model_cpu(probe) - exp(probe)).abs().max())
    # 数学上恒等；分组/非分组卷积 kernel 算法的 float32 舍入差（CPU 实测 ~1e-8）。
    # 算法级错映射会是 O(1) 差，紧界即可拦住。
    assert d_max <= 1e-5, f"depthwise 零块展开不等价：max diff {d_max}"
    print(f"depthwise zero-block expansion: forward identical within float32 rounding (max diff {d_max:.3e})")

    onnx_path = os.path.join(OUT_DIR, "eegnet_relu_eegmmidb.onnx")
    ops = export_onnx(exp, Xtr.shape[1], Xtr.shape[2], onnx_path)
    print(f"onnx exported: {onnx_path} ({os.path.getsize(onnx_path)} bytes) ops={ops}")

    # BN 保留版：用于记录导入器侧第二次 BN 折叠（不做样例，进 test fixtures 由脚本复制）
    bn_onnx_path = os.path.join(OUT_DIR, "eegnet_relu_bn.onnx")
    ops_bn = export_onnx(exp, Xtr.shape[1], Xtr.shape[2], bn_onnx_path, keep_bn=True)
    print(f"bn-kept onnx exported: {bn_onnx_path} ({os.path.getsize(bn_onnx_path)} bytes) ops={ops_bn}")

    # 确定性对拍数据：LCG 输入（与 node/python 侧同一算法，见 test/run_eegnet_cross_check.py）
    # + torch logits（模拟 analog 参照）。
    lcg = LcgRandom(seed=12345)
    x_check = np.array([[lcg.next() for _ in range(Xtr.shape[2])] for _ in range(Xtr.shape[1])],
                       dtype=np.float32).reshape(1, 1, Xtr.shape[1], Xtr.shape[2])
    with torch.no_grad():
        logits_torch = exp(torch.tensor(x_check)).numpy().tolist()  # exp 在 CPU 上
    check_path = os.path.join(OUT_DIR, "eegnet_relu_check.json")
    with open(check_path, "w") as fh:
        json.dump({
            "seed": 12345, "lcg": "x=(1103515245*x+12345) mod 2^31; value=(x-2^30)/2^30",
            "input_shape": [1, 1, Xtr.shape[1], Xtr.shape[2]],
            "logits_torch_analog": logits_torch,
        }, fh)
    print(f"check data written: {check_path}")

    passed = acc >= args.acc_threshold
    result = {
        "npz": os.path.abspath(args.npz),
        "seed": args.seed, "epochs": args.epochs, "device": device,
        "split": report,
        "heldout_acc": acc, "acc_threshold": args.acc_threshold, "passed": passed,
        "confusion": cm,
        "onnx": onnx_path, "onnx_bn_kept": bn_onnx_path,
        "protocol": "快速档：单 seed、判据线 0.55（随机 0.5 显著性下界）；6-seed 复核未做",
    }
    res_path = os.path.join(OUT_DIR, "train_result.json")
    with open(res_path, "w") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print("result written:", res_path)
    if not passed:
        raise SystemExit(f"JUDGE FAIL: held-out acc {acc:.4f} < {args.acc_threshold}")


if __name__ == "__main__":
    main()
