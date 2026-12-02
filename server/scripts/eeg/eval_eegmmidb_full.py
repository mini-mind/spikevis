#!/usr/bin/env python3
"""桥 3 路线 E：全量 EEGMMIDB 跨被试 k 折评估脚本（支持 --subjects 子集先跑通）。

划分协议（跑前写死，理由写明）：
  采用按被试分层 5 折交叉验证（GroupKFold / 排序后等分 5 折，每折 20% 被试留出测试、
  80% 被试训练；如 109 人全量 → 每折 ~87 人训练 / ~22 人测试；16 人子集 → 每折 12-13 训练
  / 3-4 测试）。
  理由：
  1. 严格跨被试留出（同一被试绝不跨训练/测试，内置交集守卫）；
  2. 相比单次 75/25 留出（只有 4 个测试被试，方差大），5 折让所有被试都充当一次留出测试集，
     大幅降低跨被试评估方差；
  3. 支持 --seeds 0,1,2,3,4,5（6 种子复核关键判据）。

三条路线同划分对照：
  1. FBCSP（4 频带 CSP + LDA，经典基线）
  2. EEGNet-1D-ReLU（PyTorch 模拟 + ONNX -> IF-rate 转换 + 仿真评估）
  3. SpikingJelly 直训 IF 脉冲网络（+ 官方 export_to_nir + 仿真评估）
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from dataset import load_cache, split_by_subject  # noqa: E402
from classic_baselines import csp_logvar_features, BANDS  # noqa: E402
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
from spikingjelly.activation_based import functional, nir_exchange  # noqa: E402


def parse_subjects_filter(spec, available):
    if not spec:
        return sorted(available)
    if ":" in spec:
        a, b = spec.split(":", 1)
        lo, hi = int(a.lstrip("S")), int(b.lstrip("S"))
        want = {f"S{i:03d}" for i in range(lo, hi + 1)}
        return sorted(s for s in available if s in want)
    want = {s.strip() for s in spec.split(",") if s.strip()}
    return sorted(s for s in available if s in want)


def make_subject_folds(subjects, n_folds):
    """按排序后的被试均匀切分 k 折（确定性、无泄漏）。"""
    subs = sorted(subjects)
    folds = []
    for k in range(n_folds):
        te = subs[k::n_folds]
        tr = [s for s in subs if s not in set(te)]
        assert not (set(tr) & set(te)), "fold subject overlap"
        folds.append((tr, te))
    return folds


def eval_ifrate_via_onnx(model_cpu, Xtr, Xte, yte, T=32, dt=1.0, js_workers=8):
    """导出 ONNX -> 估计训练集激活尺度 -> 转 if-rate NIR -> JS 引擎评估。"""
    exp = EEGNet1dReluExport(model_cpu).eval()
    with tempfile.TemporaryDirectory() as td:
        onnx_path = os.path.join(td, "m.onnx")
        scales_path = os.path.join(td, "scales.json")
        nir_path = os.path.join(td, "m_ifrate.nir")
        dummy = torch.randn(1, Xtr.shape[1], Xtr.shape[2])
        torch.onnx.export(
            exp, (dummy,), onnx_path, opset_version=17, dynamo=False,
            do_constant_folding=True, input_names=["eeg"], output_names=["logits"],
        )
        est = estimate_activation_scales(onnx_path, Xtr, quantile=0.999)
        with open(scales_path, "w") as fh:
            json.dump(est, fh)
        subprocess.run(
            [
                "node", os.path.join(SCRIPT_DIR, "onnx_to_nir.mjs"),
                onnx_path, nir_path,
                "--relu-mode", "if-rate",
                "--scales", scales_path,
                "--steps", str(T), "--dt", str(dt),
            ],
            check=True, capture_output=True, text=True,
        )
        r = eval_js_engine(nir_path, Xte, steps=T, dt=dt, workers=js_workers)
        assert r["ok"], f"JS if-rate eval failed: {r.get('error')}"
        return float((r["logits"].argmax(1) == yte).mean())


def eval_sj_via_nir(model_cpu, Xte, yte, neuron_kind="if", tau=4.0, T=16, dt=1e-3, js_workers=8):
    """折叠 BN -> 官方 export_to_nir -> JS 引擎评估。"""
    exp = EEGNet1dSNNExport(model_cpu, neuron_kind=neuron_kind, tau=tau).eval()
    with tempfile.TemporaryDirectory() as td:
        nir_path = os.path.join(td, "sj.nir")
        functional.reset_net(exp)
        dummy = torch.randn(1, Xte.shape[1], Xte.shape[2])
        nir_exchange.export_to_nir(exp, dummy, save_path=nir_path, dt=dt)
        r = eval_js_engine(nir_path, Xte, steps=T, dt=dt, workers=js_workers)
        assert r["ok"], f"JS sj eval failed: {r.get('error')}"
        return float((r["logits"].argmax(1) == yte).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True, help="预处理缓存 npz（preprocess.py 产出）")
    ap.add_argument("--subjects", default=None, help="被试子集，如 S001:S016 或 S001,S002；缺省用 npz 全部被试")
    ap.add_argument("--folds", type=int, default=5, help="跨被试折数（默认 5 折）")
    ap.add_argument("--seeds", default="0,1,2,3,4,5", help="神经路线随机种子列表（默认 6 种子）")
    ap.add_argument("--epochs-ann", type=int, default=40)
    ap.add_argument("--epochs-sj", type=int, default=60)
    ap.add_argument("--T-ifrate", type=int, default=32)
    ap.add_argument("--T-sj", type=int, default=16)
    ap.add_argument("--eval-nir-fold0", action="store_true",
                    help="在折 0 seed 0 额外跑 JS 引擎 NIR 对账（全量每折全跑 JS 较慢，默认开或按需开）")
    ap.add_argument("--js-workers", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="汇总 JSON 输出路径")
    args = ap.parse_args()

    t0 = time.time()
    X, y, meta = load_cache(args.npz)
    avail = sorted({m["subject"] for m in meta})
    subs = parse_subjects_filter(args.subjects, avail)
    if len(subs) < args.folds:
        raise SystemExit(f"可用被试数 {len(subs)} < folds {args.folds}")

    keep = np.array([m["subject"] in set(subs) for m in meta])
    X, y = X[keep], y[keep]
    meta = [m for m, k in zip(meta, keep) if k]
    folds = make_subject_folds(subs, args.folds)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    print(f"EEGMMIDB k-fold eval: {len(subs)} subjects, {len(y)} trials, {args.folds} folds, seeds={seeds}", flush=True)

    fbcsp_folds = []
    ann_folds = []
    sj_folds = []
    nir_checks = {}

    for fi, (tr_subs, te_subs) in enumerate(folds):
        Xtr, ytr, Xte, yte, rep = split_by_subject(X, y, meta, tr_subs, te_subs)
        print(f"\n--- Fold {fi}/{args.folds - 1}: train={len(tr_subs)} subj ({len(ytr)}), test={len(te_subs)} subj ({len(yte)}) ---", flush=True)

        # 1. FBCSP
        fb = Pipeline([("fbcsp", csp_logvar_features(BANDS, 4)), ("lda", LinearDiscriminantAnalysis())])
        fb.fit(Xtr, ytr)
        acc_fb = float(fb.score(Xte, yte))
        fbcsp_folds.append(acc_fb)
        print(f"  [FBCSP] acc={acc_fb:.4f}", flush=True)

        # 2. EEGNet-1D-ReLU (multiple seeds)
        ann_seed_accs = []
        for sd in seeds:
            m = train_ann1d(Xtr, ytr, seed=sd, epochs=args.epochs_ann, device=args.device)
            acc, _ = eval_ann1d(m, Xte, yte, device=args.device)
            ann_seed_accs.append(acc)
            if args.eval_nir_fold0 and fi == 0 and sd == seeds[0]:
                m_cpu = EEGNet1dRelu(n_channels=Xtr.shape[1], n_times=Xtr.shape[2], n_classes=int(ytr.max()) + 1).to("cpu")
                m_cpu.load_state_dict({k: v.detach().cpu() for k, v in m.state_dict().items()})
                m_cpu.eval()
                acc_nir = eval_ifrate_via_onnx(m_cpu, Xtr, Xte, yte, T=args.T_ifrate, js_workers=args.js_workers)
                nir_checks["eegnet1d_ifrate_fold0_seed0"] = {
                    "torch_acc": round(acc, 6),
                    "js_nir_acc": round(acc_nir, 6),
                    "T": args.T_ifrate,
                }
                print(f"  [EEGNet-1D NIR check fold0/seed0] torch={acc:.4f} js_ifrate={acc_nir:.4f}", flush=True)
        ann_folds.append(ann_seed_accs)
        print(f"  [EEGNet-1D-ReLU] {len(seeds)}-seed mean={np.mean(ann_seed_accs):.4f} std={np.std(ann_seed_accs):.4f}", flush=True)

        # 3. SpikingJelly IF direct-trained (multiple seeds)
        sj_seed_accs = []
        for sd in seeds:
            m = train_sj(Xtr, ytr, seed=sd, epochs=args.epochs_sj, T=args.T_sj, neuron_kind="if", device=args.device)
            acc, _ = eval_sj(m, Xte, yte, T=args.T_sj, device=args.device)
            sj_seed_accs.append(acc)
            if args.eval_nir_fold0 and fi == 0 and sd == seeds[0]:
                m_cpu = EEGNet1dSNN(
                    n_channels=Xtr.shape[1], n_times=Xtr.shape[2],
                    n_classes=int(ytr.max()) + 1, neuron_kind="if",
                ).to("cpu")
                m_cpu.load_state_dict({k: v.detach().cpu() for k, v in m.state_dict().items()})
                m_cpu.eval()
                acc_nir = eval_sj_via_nir(m_cpu, Xte, yte, neuron_kind="if", T=args.T_sj, js_workers=args.js_workers)
                nir_checks["spikingjelly_if_fold0_seed0"] = {
                    "train_side_acc": round(acc, 6),
                    "js_nir_acc": round(acc_nir, 6),
                    "T": args.T_sj,
                }
                print(f"  [SpikingJelly IF NIR check fold0/seed0] train={acc:.4f} js_nir={acc_nir:.4f}", flush=True)
        sj_folds.append(sj_seed_accs)
        print(f"  [SpikingJelly IF] {len(seeds)}-seed mean={np.mean(sj_seed_accs):.4f} std={np.std(sj_seed_accs):.4f}", flush=True)

    # 按种子跨折平均，再算种子均值与标准差（兼报折均值）
    ann_arr = np.array(ann_folds)  # [folds, seeds]
    sj_arr = np.array(sj_folds)
    summary = {
        "npz": os.path.abspath(args.npz),
        "n_subjects": len(subs),
        "subjects_range": f"{subs[0]}..{subs[-1]}",
        "n_trials": int(len(y)),
        "folds": args.folds,
        "seeds": seeds,
        "elapsed_s": round(time.time() - t0, 1),
        "routes": {
            "fbcsp": {
                "fold_mean": round(float(np.mean(fbcsp_folds)), 6),
                "fold_std": round(float(np.std(fbcsp_folds)), 6),
                "per_fold": [round(x, 6) for x in fbcsp_folds],
            },
            "eegnet1d_relu_torch": {
                "overall_mean": round(float(ann_arr.mean()), 6),
                "seed_mean_std": round(float(ann_arr.mean(axis=0).std()), 6),
                "fold_mean_std": round(float(ann_arr.mean(axis=1).std()), 6),
                "per_fold_mean": [round(float(x), 6) for x in ann_arr.mean(axis=1)],
                "per_seed_mean": [round(float(x), 6) for x in ann_arr.mean(axis=0)],
            },
            "spikingjelly_if": {
                "T": args.T_sj,
                "overall_mean": round(float(sj_arr.mean()), 6),
                "seed_mean_std": round(float(sj_arr.mean(axis=0).std()), 6),
                "fold_mean_std": round(float(sj_arr.mean(axis=1).std()), 6),
                "per_fold_mean": [round(float(x), 6) for x in sj_arr.mean(axis=1)],
                "per_seed_mean": [round(float(x), 6) for x in sj_arr.mean(axis=0)],
            },
        },
        "nir_checks": nir_checks,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
