#!/usr/bin/env python3
"""Conv1d EEGNet-ReLU 训练与 ONNX 导出（避免 NIR 1.0.8 非方形 Conv2d 类型推断缺陷，
可直接过 nir.read(..., type_check=True) 与本机多后端服务 HTTP /run）。

结构（全 Conv1d + BN + ReLU + 冻结对角平均池化 Conv1d + Flatten + Linear，
全部在导入器与 NIR 1.0.8 白名单内）：
  Input [C, T] -> Conv1d(C -> 8, k=1) [空间混合] -> BN
               -> Conv1d(8 -> 16, k=31, pad=15 'same') [时间滤波] -> BN -> ReLU
               -> 冻结对角 Conv1d(16 -> 16, k=8, stride=8) [等价 AvgPool1d(8)，提包络]
               -> Conv1d(16 -> 16, k=7, pad=3 'same') -> BN -> ReLU
               -> 冻结对角 Conv1d(16 -> 16, k=8, stride=8) [等价 AvgPool1d(8)]
               -> Flatten -> Linear(16 * (T // 64), n_classes)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import load_cache, split_by_subject, default_split  # noqa: E402


def _make_avgpool1d_conv(channels, k):
    """用固定对角权重 1/k 的 Conv1d(C, C, k, stride=k) 精确实现 1D 平均池化（NIR 无 AvgPool1d 原语）。"""
    layer = nn.Conv1d(channels, channels, kernel_size=k, stride=k, padding=0, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
        for c in range(channels):
            layer.weight[c, c, :] = 1.0 / float(k)
    layer.weight.requires_grad_(False)
    return layer


class EEGNet1dRelu(nn.Module):
    def __init__(self, n_channels=64, n_times=480, f_sp=8, f1=16, f2=16, n_classes=2, dropout=0.5, pool1_k=4, pool2_k=8):
        super().__init__()
        self.spatial = nn.Conv1d(n_channels, f_sp, kernel_size=1, bias=False)
        self.bn0 = nn.BatchNorm1d(f_sp)
        self.conv1 = nn.Conv1d(f_sp, f1, kernel_size=31, padding=15, bias=False)
        self.bn1 = nn.BatchNorm1d(f1)
        self.act1 = nn.ReLU()
        self.pool1 = _make_avgpool1d_conv(f1, pool1_k)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(f1, f2, kernel_size=7, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(f2)
        self.act2 = nn.ReLU()
        self.pool2 = _make_avgpool1d_conv(f2, pool2_k)
        self.drop2 = nn.Dropout(dropout)
        l2 = (n_times // pool1_k) // pool2_k
        self.flat = nn.Flatten()
        self.fc = nn.Linear(f2 * l2, n_classes)

    def forward(self, x):
        x = self.bn0(self.spatial(x))
        x = self.drop1(self.pool1(self.act1(self.bn1(self.conv1(x)))))
        x = self.drop2(self.pool2(self.act2(self.bn2(self.conv2(x)))))
        return self.fc(self.flat(x))


class EEGNet1dReluExport(nn.Module):
    """推理/导出等价模型（去掉训练期 Dropout）。"""
    def __init__(self, trained):
        super().__init__()
        self.spatial = trained.spatial
        self.bn0 = trained.bn0
        self.conv1 = trained.conv1
        self.bn1 = trained.bn1
        self.act1 = nn.ReLU()
        self.pool1 = trained.pool1
        self.conv2 = trained.conv2
        self.bn2 = trained.bn2
        self.act2 = nn.ReLU()
        self.pool2 = trained.pool2
        self.flat = nn.Flatten()
        self.fc = trained.fc

    def forward(self, x):
        x = self.bn0(self.spatial(x))
        x = self.pool1(self.act1(self.bn1(self.conv1(x))))
        x = self.pool2(self.act2(self.bn2(self.conv2(x))))
        return self.fc(self.flat(x))


def train_model(Xtr, ytr, seed=0, epochs=40, batch_size=64, lr=1e-3, wd=2e-2, pool1_k=4, pool2_k=8, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_classes = int(ytr.max()) + 1
    model = EEGNet1dRelu(
        n_channels=Xtr.shape[1], n_times=Xtr.shape[2], n_classes=n_classes,
        pool1_k=pool1_k, pool2_k=pool2_k,
    ).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=device)
    yt = torch.tensor(ytr, dtype=torch.long, device=device)
    n = len(yt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        loss_sum = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            out = model(Xt[idx])
            loss = lossf(out, yt[idx])
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(idx)
        if (ep + 1) % 20 == 0 or ep == 0:
            model.eval()
            with torch.no_grad():
                tr_acc = float((model(Xt).argmax(1) == yt).float().mean())
            print(f"seed={seed} epoch {ep + 1}/{epochs} train_loss {loss_sum / n:.4f} train_acc {tr_acc:.4f}", flush=True)
    return model


def evaluate(model, Xte, yte, device="cpu"):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(Xte, dtype=torch.float32, device=device))
    pred = logits.argmax(1).cpu().numpy()
    acc = float((pred == yte).mean())
    n_cls = int(max(int(yte.max()), int(pred.max())) + 1)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(yte, pred):
        cm[int(t), int(p)] += 1
    return acc, cm.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--split-json", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", default="0,1,2,3,4,5", help="逗号分隔种子；首个种子导出 ONNX")
    ap.add_argument("--pool1-k", type=int, default=4)
    ap.add_argument("--pool2-k", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "eegmmidb", "models"))
    ap.add_argument("--tag", default="eegnet1d_relu")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    X, y, meta = load_cache(args.npz)
    subs = sorted({m["subject"] for m in meta})
    if args.split_json:
        with open(args.split_json) as fh:
            sp = json.load(fh)
        test_subs = sp["split"]["test_subjects"] if "split" in sp else sp["test_subjects"]
        train_subs = [s for s in subs if s not in set(test_subs)]
    else:
        train_subs, test_subs = default_split(subs)

    Xtr, ytr, Xte, yte, report = split_by_subject(X, y, meta, train_subs, test_subs)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    per_seed = []
    exported_model = None
    for idx, sd in enumerate(seeds):
        model = train_model(Xtr, ytr, seed=sd, epochs=args.epochs, pool1_k=args.pool1_k, pool2_k=args.pool2_k, device=args.device)
        acc, cm = evaluate(model, Xte, yte, device=args.device)
        per_seed.append({"seed": sd, "acc": round(acc, 6), "confusion": cm})
        print(f"seed={sd} HELD-OUT ACC {acc:.4f} cm={cm}", flush=True)
        if idx == 0:
            exported_model = model

    accs = [r["acc"] for r in per_seed]
    print(f"SUMMARY ({len(seeds)} seeds): mean={np.mean(accs):.4f} std={np.std(accs):.4f}", flush=True)

    model_cpu = EEGNet1dRelu(
        n_channels=Xtr.shape[1], n_times=Xtr.shape[2],
        n_classes=int(ytr.max()) + 1, pool1_k=args.pool1_k, pool2_k=args.pool2_k,
    ).to("cpu")
    model_cpu.load_state_dict({k: v.detach().cpu() for k, v in exported_model.state_dict().items()})
    model_cpu.eval()
    exp = EEGNet1dReluExport(model_cpu).eval()
    with torch.no_grad():
        probe = torch.randn(2, Xtr.shape[1], Xtr.shape[2])
        assert float((model_cpu(probe) - exp(probe)).abs().max()) < 1e-6

    onnx_path = os.path.join(args.out_dir, f"{args.tag}.onnx")
    dummy = torch.randn(1, Xtr.shape[1], Xtr.shape[2])
    torch.onnx.export(
        exp, (dummy,), onnx_path, opset_version=17, dynamo=False,
        do_constant_folding=True, input_names=["eeg"], output_names=["logits"],
    )
    import onnx
    m = onnx.load(onnx_path)
    onnx.checker.check_model(m)
    ops = [n.op_type for n in m.graph.node]
    print(f"exported {onnx_path} ({os.path.getsize(onnx_path)} bytes) ops={ops}")

    res = {
        "npz": os.path.abspath(args.npz),
        "tag": args.tag,
        "seeds": seeds,
        "epochs": args.epochs,
        "device": args.device,
        "split": report,
        "export_seed": seeds[0],
        "export_acc": per_seed[0]["acc"],
        "export_confusion": per_seed[0]["confusion"],
        "mean_acc": round(float(np.mean(accs)), 6),
        "std_acc": round(float(np.std(accs)), 6),
        "per_seed": per_seed,
        "onnx": onnx_path,
        "ops": ops,
    }
    res_path = os.path.join(args.out_dir, f"{args.tag}_result.json")
    with open(res_path, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print("wrote", res_path)


if __name__ == "__main__":
    main()
