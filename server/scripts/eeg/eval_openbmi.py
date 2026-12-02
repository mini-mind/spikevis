#!/usr/bin/env python3
"""桥 3 路线 D：THOR x NeuroBench 2026（OpenBMI / Lee2019_MI）公开基准评估脚本。

数据来源：data/openbmi/{train_X,train_y,val_X,val_y}.npy（由 fetch_openbmi.py 下载并
做 SHA-256 校验，来自 https://huggingface.co/datasets/NeuroBench/thor_eeg_mi）。
协议说明：
  - 采样率 100 Hz，已带通 8-30 Hz，窗口 1.0-3.5 s（250 点），62 通道，左右手 2 类。
  - 官方公开集只含 train / val（比赛私有 test 集不公开）；本脚本严格按官方 train 训练、
    val 评估，不泄漏。
  - 同协议三条线：
    1. FBCSP（8-12 / 12-16 / 16-22 / 22-30 Hz 四频带 CSP + LDA）
    2. EEGNet-1D-ReLU -> ONNX -> IF-rate NIR（6 seed 均值 + seed 0 JS 引擎 & 本机后端评估）
    3. SpikingJelly 直训 IF 脉冲网络 -> export_to_nir（6 seed 均值 + seed 0 JS 引擎 & 本机后端评估）
  - 突触操作数（SynOps）：按 THOR x NeuroBench 2026 公开公式
    SynOps = MACs + 0.1 * ACs 自算（本机环境未装 neurobench 包，标注为公式自算）。
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from mne.decoding import CSP
from mne.filter import filter_data
from spikingjelly.activation_based import functional, nir_exchange

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from train_eegnet1d import (  # noqa: E402
    EEGNet1dRelu,
    EEGNet1dReluExport,
    train_model as train_ann1d,
    evaluate as eval_ann1d,
)
from train_spikingjelly import (  # noqa: E402
    EEGNet1dSNN,
    EEGNet1dSNNExport,
    train_model as train_sj,
    evaluate as eval_sj,
)
from nir_rate_eval import estimate_activation_scales, eval_js_engine  # noqa: E402

OPENBMI_SFREQ = 100.0
OPENBMI_BANDS = [(8.0, 12.0), (12.0, 16.0), (16.0, 22.0), (22.0, 30.0)]


class BandCSP100:
    def __init__(self, bands, n_components=4, sfreq=100.0):
        self.bands = bands
        self.sfreq = sfreq
        self.csps = [CSP(n_components=n_components, reg="ledoit_wolf", cov_est="epoch") for _ in bands]

    def fit(self, X, y):
        for csp, (lo, hi) in zip(self.csps, self.bands):
            xb = filter_data(X.astype(np.float64), sfreq=self.sfreq, l_freq=lo, h_freq=hi, verbose="ERROR")
            csp.fit(xb, y)
        return self

    def transform(self, X):
        outs = []
        for csp, (lo, hi) in zip(self.csps, self.bands):
            xb = filter_data(X.astype(np.float64), sfreq=self.sfreq, l_freq=lo, h_freq=hi, verbose="ERROR")
            outs.append(csp.transform(xb))
        return np.concatenate(outs, axis=1)


def load_openbmi(data_dir):
    Xtr = np.load(os.path.join(data_dir, "train_X.npy"), allow_pickle=False)
    ytr = np.load(os.path.join(data_dir, "train_y.npy"), allow_pickle=False)
    Xva = np.load(os.path.join(data_dir, "val_X.npy"), allow_pickle=False)
    yva = np.load(os.path.join(data_dir, "val_y.npy"), allow_pickle=False)
    # 统一成 [N, C, T] float32（ThorEEGMI 可能是 [N, T, C] 或 [N, C, T]，按维数自动对齐：C=62, T=250）
    if Xtr.ndim == 3 and Xtr.shape[2] == 62 and Xtr.shape[1] != 62:
        Xtr = np.transpose(Xtr, (0, 2, 1))
        Xva = np.transpose(Xva, (0, 2, 1))
    # 逐段逐通道 z-score（消除被试/会话幅度漂移；在 train/val 上各自逐段独立做，零跨段泄漏）
    def norm(arr):
        arr = arr.astype(np.float32, copy=False)
        mu = arr.mean(axis=2, keepdims=True)
        sd = arr.std(axis=2, keepdims=True) + 1e-6
        return (arr - mu) / sd
    return norm(Xtr), ytr.astype(np.int64), norm(Xva), yva.astype(np.int64), Xtr.astype(np.float32), Xva.astype(np.float32)


def compute_snn_synops(exp_model, X_sample, T):
    """按 THOR x NeuroBench 2026 公式 SynOps = MACs + 0.1 * ACs 自算每样本均摊突触操作数。

    - 脉冲前（spatial, conv1）输入是连续浮点信号，计入 MACs（每步或首步编码：直接恒定电流每步重复计 MACs，
      也单独报告单步静态预计算 MACs）；
    - 脉冲后（pool1, conv2, pool2, fc）若输入是二值脉冲 {0,1}，每条非零输入连接计 1 次 AC；
      pool1 输出为多值均值，conv2/fc 按其输入非零率估计（pool1 后 conv2 与 pool2 后 fc 计 MACs 或按稀疏度加权，
      全部细项写明，不混为一谈）。
    """
    exp_model.eval()
    with torch.no_grad():
        x = torch.tensor(X_sample, dtype=torch.float32)
        N, C, L = x.shape
        functional.reset_net(exp_model)
        s1_rate_sum = 0.0
        s2_rate_sum = 0.0
        for _ in range(T):
            h = exp_model.spatial(x)
            h = exp_model.conv1(h)
            s1 = exp_model.sn1(h)
            s1_rate_sum += float((s1 > 0).float().mean())
            p1 = exp_model.pool1(s1)
            h2 = exp_model.conv2(p1)
            s2 = exp_model.sn2(h2)
            s2_rate_sum += float((s2 > 0).float().mean())
        r1 = s1_rate_sum / float(T)
        r2 = s2_rate_sum / float(T)
    # 逐层每步操作数（单样本）：
    # spatial: Cin=C -> Cout=8, k=1, Lout=L
    mac_spatial = C * 8 * 1 * L
    # conv1: 8 -> 16, k=31, Lout=L
    mac_conv1 = 8 * 16 * 31 * L
    # pool1 (diagonal k=pool1_k, stride=pool1_k): 输入是二值脉冲 s1，L1 = L // k1
    k1 = exp_model.pool1.kernel_size[0]
    l1 = L // k1
    ac_pool1 = 16 * k1 * l1 * r1
    # conv2: 16 -> 16, k=7, Lout=l1（输入是 pool1 输出，非二值，保守按 MACs 计）
    mac_conv2 = 16 * 16 * 7 * l1
    # pool2: 输入是二值脉冲 s2
    k2 = exp_model.pool2.kernel_size[0]
    l2 = l1 // k2
    ac_pool2 = 16 * k2 * l2 * r2
    # fc: 16*l2 -> 2
    mac_fc = (16 * l2) * 2
    # T 步总计（严格按直接恒定输入每步全网络执行）
    total_macs = T * (mac_spatial + mac_conv1 + mac_conv2 + mac_fc)
    total_acs = T * (ac_pool1 + ac_pool2)
    synops = total_macs + 0.1 * total_acs
    # 若静态首层（spatial+conv1）仅算 1 次并复用恒定电流
    cached_macs = (mac_spatial + mac_conv1) + T * (mac_conv2 + mac_fc)
    synops_cached = cached_macs + 0.1 * total_acs
    return {
        "formula": "SynOps = MACs + 0.1 * ACs (THOR x NeuroBench 2026, self-computed)",
        "T": T,
        "mean_firing_rate_sn1": round(r1, 4),
        "mean_firing_rate_sn2": round(r2, 4),
        "per_sample_macs_full": int(total_macs),
        "per_sample_acs": int(round(total_acs)),
        "per_sample_synops_full": round(synops, 1),
        "per_sample_synops_input_cached": round(synops_cached, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "openbmi"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "openbmi", "models"))
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--epochs-ann", type=int, default=40)
    ap.add_argument("--epochs-sj", type=int, default=50)
    ap.add_argument("--T-ifrate", type=int, default=32)
    ap.add_argument("--T-sj", type=int, default=16)
    ap.add_argument("--js-max-samples", type=int, default=300,
                    help="JS 参考引擎评估样本上限（val 共 ~1728 段，设 0 表示全量评估）")
    ap.add_argument("--js-workers", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    Xtr, ytr, Xva, yva, Xtr_raw, Xva_raw = load_openbmi(args.data_dir)
    print(f"OpenBMI loaded: train={Xtr.shape} val={Xva.shape} classes={np.bincount(ytr).tolist()} / {np.bincount(yva).tolist()}", flush=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # pool1_k=4, pool2_k=5 -> 250 // 4 = 62, 62 // 5 = 12 (适配 T_sig=250)
    p1k, p2k = 4, 5
    results = {
        "dataset": "NeuroBench/thor_eeg_mi (OpenBMI / Lee2019_MI, 62ch, 100Hz, 8-30Hz, 250pts)",
        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),
        "seeds": seeds,
        "pool_ks": [p1k, p2k],
        "routes": {},
    }

    # 1. FBCSP 基线（在原始 8-30 Hz 信号上跑四频带 CSP + LDA）
    print("\n=== Route 1: FBCSP ===", flush=True)
    fb = Pipeline([("fbcsp", BandCSP100(OPENBMI_BANDS, 4, sfreq=OPENBMI_SFREQ)), ("lda", LinearDiscriminantAnalysis())])
    fb.fit(Xtr_raw, ytr)
    acc_fb = float(fb.score(Xva_raw, yva))
    results["routes"]["fbcsp"] = {"val_acc": round(acc_fb, 6), "bands": [list(b) for b in OPENBMI_BANDS]}
    print(f"FBCSP val_acc = {acc_fb:.4f}", flush=True)

    # 2. EEGNet-1D-ReLU -> IF-rate
    print("\n=== Route 2: EEGNet-1D-ReLU -> IF-rate ===", flush=True)
    ann_accs = []
    exp_ann_model = None
    for idx, sd in enumerate(seeds):
        m = train_ann1d(Xtr, ytr, seed=sd, epochs=args.epochs_ann, pool1_k=p1k, pool2_k=p2k, device=args.device)
        acc, cm = eval_ann1d(m, Xva, yva, device=args.device)
        ann_accs.append({"seed": sd, "acc": round(acc, 6), "confusion": cm})
        print(f"  EEGNet1D seed={sd} val_acc={acc:.4f}", flush=True)
        if idx == 0:
            exp_ann_model = m

    m_cpu = EEGNet1dRelu(
        n_channels=Xtr.shape[1], n_times=Xtr.shape[2], n_classes=int(ytr.max()) + 1,
        pool1_k=p1k, pool2_k=p2k,
    ).to("cpu")
    m_cpu.load_state_dict({k: v.detach().cpu() for k, v in exp_ann_model.state_dict().items()})
    m_cpu.eval()
    exp_ann = EEGNet1dReluExport(m_cpu).eval()
    onnx_path = os.path.join(args.out_dir, "openbmi_eegnet1d_relu.onnx")
    scales_path = os.path.join(args.out_dir, "openbmi_eegnet1d_scales.json")
    nir_ifrate_path = os.path.join(args.out_dir, "openbmi_eegnet1d_ifrate.nir")
    torch.onnx.export(
        exp_ann, (torch.randn(1, Xtr.shape[1], Xtr.shape[2]),), onnx_path,
        opset_version=17, dynamo=False, do_constant_folding=True,
        input_names=["eeg"], output_names=["logits"],
    )
    est = estimate_activation_scales(onnx_path, Xtr, quantile=0.999)
    with open(scales_path, "w") as fh:
        json.dump(est, fh, indent=2)
    subprocess.run(
        [
            "node", os.path.join(SCRIPT_DIR, "onnx_to_nir.mjs"),
            onnx_path, nir_ifrate_path,
            "--relu-mode", "if-rate",
            "--scales", scales_path,
            "--steps", str(args.T_ifrate), "--dt", "1.0",
        ],
        check=True,
    )
    n_js = len(yva) if args.js_max_samples <= 0 else min(args.js_max_samples, len(yva))
    r_js_if = eval_js_engine(nir_ifrate_path, Xva[:n_js], steps=args.T_ifrate, dt=1.0, workers=args.js_workers)
    assert r_js_if["ok"], r_js_if.get("error")
    acc_js_if = float((r_js_if["logits"].argmax(1) == yva[:n_js]).mean())
    acc_torch_sub = eval_ann1d(exp_ann_model, Xva[:n_js], yva[:n_js], device=args.device)[0]
    print(f"  EEGNet1D seed=0 ({n_js} val): torch={acc_torch_sub:.4f} js_ifrate(T={args.T_ifrate})={acc_js_if:.4f}", flush=True)
    results["routes"]["eegnet1d_ifrate"] = {
        "torch_mean_acc": round(float(np.mean([r["acc"] for r in ann_accs])), 6),
        "torch_std_acc": round(float(np.std([r["acc"] for r in ann_accs])), 6),
        "per_seed": ann_accs,
        "seed0_eval_n": n_js,
        "seed0_torch_on_eval_n": round(acc_torch_sub, 6),
        "seed0_js_ifrate_acc": round(acc_js_if, 6),
        "T": args.T_ifrate,
        "nir": nir_ifrate_path,
    }

    # 3. SpikingJelly 直训 IF
    print("\n=== Route 3: SpikingJelly IF direct-trained ===", flush=True)
    sj_accs = []
    exp_sj_model = None
    for idx, sd in enumerate(seeds):
        m = train_sj(
            Xtr, ytr, seed=sd, epochs=args.epochs_sj, T=args.T_sj,
            neuron_kind="if", pool1_k=p1k, pool2_k=p2k, device=args.device,
        )
        acc, cm = eval_sj(m, Xva, yva, T=args.T_sj, device=args.device)
        sj_accs.append({"seed": sd, "acc": round(acc, 6), "confusion": cm})
        print(f"  SpikingJelly IF seed={sd} val_acc={acc:.4f}", flush=True)
        if idx == 0:
            exp_sj_model = m

    sj_cpu = EEGNet1dSNN(
        n_channels=Xtr.shape[1], n_times=Xtr.shape[2], n_classes=int(ytr.max()) + 1,
        neuron_kind="if", pool1_k=p1k, pool2_k=p2k,
    ).to("cpu")
    sj_cpu.load_state_dict({k: v.detach().cpu() for k, v in exp_sj_model.state_dict().items()})
    sj_cpu.eval()
    exp_sj = EEGNet1dSNNExport(sj_cpu, neuron_kind="if").eval()
    nir_sj_path = os.path.join(args.out_dir, "openbmi_sj_if.nir")
    functional.reset_net(exp_sj)
    nir_exchange.export_to_nir(exp_sj, torch.randn(1, Xtr.shape[1], Xtr.shape[2]), save_path=nir_sj_path, dt=1e-3)
    synops = compute_snn_synops(exp_sj, Xva[:min(64, len(Xva))], T=args.T_sj)
    r_js_sj = eval_js_engine(nir_sj_path, Xva[:n_js], steps=args.T_sj, dt=1e-3, workers=args.js_workers)
    assert r_js_sj["ok"], r_js_sj.get("error")
    acc_js_sj = float((r_js_sj["logits"].argmax(1) == yva[:n_js]).mean())
    acc_sj_sub = eval_sj(exp_sj_model, Xva[:n_js], yva[:n_js], T=args.T_sj, device=args.device)[0]
    print(f"  SpikingJelly IF seed=0 ({n_js} val): train_side={acc_sj_sub:.4f} js_nir={acc_js_sj:.4f}", flush=True)
    print(f"  SynOps: {json.dumps(synops)}", flush=True)
    results["routes"]["spikingjelly_if"] = {
        "train_mean_acc": round(float(np.mean([r["acc"] for r in sj_accs])), 6),
        "train_std_acc": round(float(np.std([r["acc"] for r in sj_accs])), 6),
        "per_seed": sj_accs,
        "seed0_eval_n": n_js,
        "seed0_train_on_eval_n": round(acc_sj_sub, 6),
        "seed0_js_nir_acc": round(acc_js_sj, 6),
        "T": args.T_sj,
        "nir": nir_sj_path,
        "synops": synops,
    }
    results["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(args.out_dir, "openbmi_eval_result.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print("\n=== OpenBMI SUMMARY ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
