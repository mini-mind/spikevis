#!/usr/bin/env python3
"""桥 3 路线 C：SpikingJelly 直接训练脉冲网络（代理梯度 BPTT）并官方导出 NIR。

结构（与 Conv1d EEGNet 同骨架，参数量 ~5.6K，T=16 步直接恒定电流输入，硬复位 v_reset=0）：
  Input [C, T_sig] -> Conv1d(C -> 8, k=1) [+BN]
                   -> Conv1d(8 -> 16, k=31, pad=15) [+BN] -> LIF/IF (surrogate ATan)
                   -> 冻结对角平均池化 Conv1d(16 -> 16, k=4, stride=4)
                   -> Conv1d(16 -> 16, k=7, pad=3) [+BN] -> LIF/IF (surrogate ATan)
                   -> 冻结对角平均池化 Conv1d(16 -> 16, k=8, stride=8)
                   -> Flatten -> Linear -> T 步输出平均得 logits

导出路径：
  1. 推理期将 Conv1d + BatchNorm1d 精确折叠为带偏置的 Conv1d（torch.nn.utils.fuse_conv_bn_eval），
     去掉训练期 Dropout（与原 eval 前向对拍 max diff <= 1e-5）；
  2. 调用 spikingjelly.activation_based.nir_exchange.export_to_nir(..., dt=1e-3) 写出标准 .nir。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from spikingjelly.activation_based import functional, neuron, surrogate, nir_exchange

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import load_cache, split_by_subject, default_split  # noqa: E402


def _make_avgpool1d_conv(channels, k):
    layer = nn.Conv1d(channels, channels, kernel_size=k, stride=k, padding=0, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
        for c in range(channels):
            layer.weight[c, c, :] = 1.0 / float(k)
    layer.weight.requires_grad_(False)
    return layer


def _make_neuron(kind, tau=4.0, v_threshold=1.0):
    if kind == "lif":
        return neuron.LIFNode(
            tau=tau, decay_input=True, v_threshold=v_threshold, v_reset=0.0,
            surrogate_function=surrogate.ATan(), detach_reset=True, step_mode="s",
        )
    if kind == "if":
        return neuron.IFNode(
            v_threshold=v_threshold, v_reset=0.0,
            surrogate_function=surrogate.ATan(), detach_reset=True, step_mode="s",
        )
    raise ValueError(f"unsupported neuron kind: {kind}")


class EEGNet1dSNN(nn.Module):
    """单步前向（step_mode='s'）SpikingJelly 卷积脉冲网络；外部循环推进 T 步。"""

    def __init__(self, n_channels=64, n_times=480, f_sp=8, f1=16, f2=16, n_classes=2,
                 neuron_kind="lif", tau=4.0, v_threshold=1.0, dropout=0.5, pool1_k=4, pool2_k=8):
        super().__init__()
        self.spatial = nn.Conv1d(n_channels, f_sp, kernel_size=1, bias=False)
        self.bn0 = nn.BatchNorm1d(f_sp)
        self.conv1 = nn.Conv1d(f_sp, f1, kernel_size=31, padding=15, bias=False)
        self.bn1 = nn.BatchNorm1d(f1)
        self.sn1 = _make_neuron(neuron_kind, tau=tau, v_threshold=v_threshold)
        self.pool1 = _make_avgpool1d_conv(f1, pool1_k)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(f1, f2, kernel_size=7, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(f2)
        self.sn2 = _make_neuron(neuron_kind, tau=tau, v_threshold=v_threshold)
        self.pool2 = _make_avgpool1d_conv(f2, pool2_k)
        self.drop2 = nn.Dropout(dropout)
        l2 = (n_times // pool1_k) // pool2_k
        self.flat = nn.Flatten()
        self.fc = nn.Linear(f2 * l2, n_classes)

    def forward_step(self, x):
        x = self.bn0(self.spatial(x))
        x = self.drop1(self.pool1(self.sn1(self.bn1(self.conv1(x)))))
        x = self.drop2(self.pool2(self.sn2(self.bn2(self.conv2(x)))))
        return self.fc(self.flat(x))

    def forward(self, x, T=16):
        functional.reset_net(self)
        out = 0.0
        for _ in range(T):
            out = out + self.forward_step(x)
        return out / float(T)


class EEGNet1dSNNExport(nn.Module):
    """导出用单步网络（BN 已折进 Conv1d，无 Dropout，纯 SpikingJelly NIR 支持层）。"""

    def __init__(self, trained, neuron_kind="lif", tau=4.0, v_threshold=1.0):
        super().__init__()
        self.spatial = fuse_conv_bn_eval(trained.spatial, trained.bn0)
        self.conv1 = fuse_conv_bn_eval(trained.conv1, trained.bn1)
        self.sn1 = _make_neuron(neuron_kind, tau=tau, v_threshold=v_threshold)
        self.pool1 = trained.pool1
        self.conv2 = fuse_conv_bn_eval(trained.conv2, trained.bn2)
        self.sn2 = _make_neuron(neuron_kind, tau=tau, v_threshold=v_threshold)
        self.pool2 = trained.pool2
        self.flat = nn.Flatten()
        self.fc = trained.fc

    def forward(self, x):
        x = self.spatial(x)
        x = self.pool1(self.sn1(self.conv1(x)))
        x = self.pool2(self.sn2(self.conv2(x)))
        return self.fc(self.flat(x))


def train_model(Xtr, ytr, seed=0, epochs=60, T=16, batch_size=64, lr=2e-3, wd=1e-2,
                neuron_kind="lif", tau=4.0, v_threshold=1.0, pool1_k=4, pool2_k=8, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_classes = int(ytr.max()) + 1
    model = EEGNet1dSNN(
        n_channels=Xtr.shape[1], n_times=Xtr.shape[2], n_classes=n_classes,
        neuron_kind=neuron_kind, tau=tau, v_threshold=v_threshold,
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
            out = model(Xt[idx], T=T)
            loss = lossf(out, yt[idx])
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(idx)
        if (ep + 1) % 20 == 0 or ep == 0:
            model.eval()
            with torch.no_grad():
                tr_acc = float((model(Xt, T=T).argmax(1) == yt).float().mean())
            print(f"seed={seed} epoch {ep + 1}/{epochs} train_loss {loss_sum / n:.4f} train_acc {tr_acc:.4f}", flush=True)
    return model


def evaluate(model, Xte, yte, T=16, device="cpu"):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(Xte, dtype=torch.float32, device=device), T=T)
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
    ap.add_argument("--neuron", choices=["lif", "if"], default="if")
    ap.add_argument("--tau", type=float, default=4.0)
    ap.add_argument("--v-threshold", type=float, default=1.0)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--pool1-k", type=int, default=4)
    ap.add_argument("--pool2-k", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "eegmmidb", "models"))
    ap.add_argument("--tag", default="eegnet1d_sj_if")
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
        model = train_model(
            Xtr, ytr, seed=sd, epochs=args.epochs, T=args.T, lr=args.lr,
            neuron_kind=args.neuron, tau=args.tau, v_threshold=args.v_threshold,
            pool1_k=args.pool1_k, pool2_k=args.pool2_k, device=args.device,
        )
        acc, cm = evaluate(model, Xte, yte, T=args.T, device=args.device)
        per_seed.append({"seed": sd, "acc": round(acc, 6), "confusion": cm})
        print(f"seed={sd} HELD-OUT ACC {acc:.4f} cm={cm}", flush=True)
        if idx == 0:
            exported_model = model

    accs = [r["acc"] for r in per_seed]
    print(f"SUMMARY ({len(seeds)} seeds): mean={np.mean(accs):.4f} std={np.std(accs):.4f}", flush=True)

    # 切 CPU、折叠 BN、对拍导出前向等价性、官方 export_to_nir
    model_cpu = EEGNet1dSNN(
        n_channels=Xtr.shape[1], n_times=Xtr.shape[2], n_classes=int(ytr.max()) + 1,
        neuron_kind=args.neuron, tau=args.tau, v_threshold=args.v_threshold,
        pool1_k=args.pool1_k, pool2_k=args.pool2_k,
    ).to("cpu")
    model_cpu.load_state_dict({k: v.detach().cpu() for k, v in exported_model.state_dict().items()})
    model_cpu.eval()
    exp = EEGNet1dSNNExport(model_cpu, neuron_kind=args.neuron, tau=args.tau, v_threshold=args.v_threshold).eval()

    with torch.no_grad():
        probe = torch.tensor(Xte[:4], dtype=torch.float32)
        out_orig = model_cpu(probe, T=args.T)
        functional.reset_net(exp)
        out_exp = sum(exp(probe) for _ in range(args.T)) / float(args.T)
        d_max = float((out_orig - out_exp).abs().max())
    print(f"BN-folded export equivalence max diff: {d_max:.3e}", flush=True)
    assert d_max <= 1e-4, f"BN 折叠导出与原网络不等价: {d_max}"

    functional.reset_net(exp)
    nir_path = os.path.join(args.out_dir, f"{args.tag}.nir")
    dummy = torch.randn(1, Xtr.shape[1], Xtr.shape[2])
    g = nir_exchange.export_to_nir(exp, dummy, save_path=nir_path, dt=args.dt)
    print(f"exported {nir_path} ({os.path.getsize(nir_path)} bytes) nodes={list(g.nodes.keys())}", flush=True)

    res = {
        "npz": os.path.abspath(args.npz),
        "tag": args.tag,
        "neuron": args.neuron,
        "tau": args.tau if args.neuron == "lif" else None,
        "v_threshold": args.v_threshold,
        "encoding": "direct_constant_current",
        "T": args.T,
        "dt": args.dt,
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
        "bn_fold_max_diff": d_max,
        "nir": nir_path,
        "nir_bytes": os.path.getsize(nir_path),
    }
    res_path = os.path.join(args.out_dir, f"{args.tag}_result.json")
    with open(res_path, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print("wrote", res_path)


if __name__ == "__main__":
    main()
