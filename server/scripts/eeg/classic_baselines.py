#!/usr/bin/env python3
"""经典基线：CSP+LDA 与 FBCSP（频带分解 CSP + 对数方差特征 + LDA），同留出被试。

- CSP+LDA：mne.decoding.CSP（covariance estimator='lwf'，4 分量）+ sklearn LDA。
- FBCSP：4 个频带（4-8、8-12、12-16、16-20、20-40 取 4 段覆盖 4-40 Hz 的 MI 频段；
  写死为 4-8/8-12/12-16/16-40 三带 + 各带 CSP 的对数方差特征拼接 + LDA）。
  mne 没有现成 FilterBankCSP 公开类（mne.decoding 只有 CSP/SPoC 等），按论文
  Ang et al. 2008 的滤波器组思路手搭：每带一个 CSP，特征拼接。
判读：同一预处理缓存、同一被试留出划分，输出准确率表（与 train_eegnet.py 报告
  同口径直接比）。BCI 官方数字（IV 2a 等）数据集与协议不同，不与本表直接比较。
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from mne.decoding import CSP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import load_cache, split_by_subject, default_split  # noqa: E402

SFREQ = 160.0
# FBCSP 频带（写死）：覆盖 mu/beta 运动想象频段
BANDS = [(4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 40.0)]


def fft_band_features(X, bands, sfreq):
    """X [N, C, T] -> 每带带通能量比特征 [N, C*n_bands]（FFT 域软滤波，等价带通功率）。

    用 rFFT 算每个频带的信号功率占比（不是 log-var 但单调等价，供 CSP 前置滤带）。
    为了严格贴近 FBCSP，改走时域 FIR：对每带做 mne.filter.filter_data 后取 log-var。
    这里为省依赖复杂度直接用 mne.filter.filter_data（与预处理同一套 FIR 实现）。
    """
    from mne.filter import filter_data
    feats = []
    for lo, hi in bands:
        xb = filter_data(X.astype(np.float64), sfreq=sfreq, l_freq=lo, h_freq=hi, verbose="ERROR")
        var = xb.var(axis=2)  # [N, C]
        feats.append(np.log(var + 1e-12))
    return np.concatenate(feats, axis=1)  # [N, C*n_bands]


def csp_logvar_features(bands, n_components=4):
    """FBCSP 特征：每带 CSP 空间滤波后的 log 方差。需先 fit——这里返回管道而非特征。"""
    from mne.filter import filter_data

    class BandCSPFeat:
        """逐带：带通 -> CSP(n_components) -> log-var；sklearn 风格 transform。"""

        def __init__(self, bands, n_components):
            self.bands = bands
            self.n_components = n_components
            self.csps = [CSP(n_components=n_components, reg="ledoit_wolf", cov_est="epoch") for _ in bands]

        def fit(self, X, y):
            for csp, (lo, hi) in zip(self.csps, self.bands):
                xb = filter_data(X.astype(np.float64), sfreq=SFREQ, l_freq=lo, h_freq=hi, verbose="ERROR")
                csp.fit(xb, y)
            return self

        def transform(self, X):
            outs = []
            for csp, (lo, hi) in zip(self.csps, self.bands):
                xb = filter_data(X.astype(np.float64), sfreq=SFREQ, l_freq=lo, h_freq=hi, verbose="ERROR")
                outs.append(csp.transform(xb))
            return np.concatenate(outs, axis=1)

    return BandCSPFeat(bands, n_components)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--split-boundary", type=int, default=None)
    args = ap.parse_args()

    X, y, meta = load_cache(args.npz)
    subs = sorted({m["subject"] for m in meta})
    if args.split_boundary is not None:
        tr, te = subs[:args.split_boundary], subs[args.split_boundary:]
    else:
        tr, te = default_split(subs)
    Xtr, ytr, Xte, yte, report = split_by_subject(X, y, meta, tr, te)
    print("split:", json.dumps(report))
    print(f"n_train={len(ytr)}, n_test={len(yte)}")

    results = {"split": report, "npz": os.path.abspath(args.npz), "baselines": {}}

    # 1) CSP+LDA（宽带，预处理已 4-40 Hz）；mne 1.12：reg 用 'ledoit_wolf'（'lwf' 旧名
    #    已废弃拒收），CSP 缺省 transform_into='average_power' 输出对数功率（= log-var 特征）
    pipe = Pipeline([("csp", CSP(n_components=4, reg="ledoit_wolf")), ("lda", LinearDiscriminantAnalysis())])
    pipe.fit(Xtr, ytr)
    acc = float(pipe.score(Xte, yte))
    results["baselines"]["csp+lda"] = {"heldout_acc": acc}
    print(f"CSP+LDA  held-out acc {acc:.4f}")

    # 2) FBCSP（4 频带 CSP 对数方差 + LDA）
    fb = Pipeline([("fbcsp", csp_logvar_features(BANDS, 4)), ("lda", LinearDiscriminantAnalysis())])
    fb.fit(Xtr, ytr)
    acc_fb = float(fb.score(Xte, yte))
    results["baselines"]["fbcsp"] = {"heldout_acc": acc_fb, "bands": [list(b) for b in BANDS]}
    print(f"FBCSP    held-out acc {acc_fb:.4f}")

    out = os.path.join(os.path.dirname(os.path.abspath(args.npz)), "baselines_result.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print("result written:", out)


if __name__ == "__main__":
    main()
