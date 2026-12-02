#!/usr/bin/env python3
"""EEGMMIDB 预处理：mne 读 EDF+ -> 挑运动想象 run -> 滤波 -> 3 s 分段 -> 缓存。

EEGMMIDB 注解约定（BCI2000，任务码写死）：
  run R04/R08/R12：任务 2（运动想象）。段内注解 T0=休息、T1=想象左手/左拳、
  T2=想象右手/右拳（R04/R08 想象握拳；R12 两种想象交替，另含 T3 双拳/T4 双脚——
  R12 是"两只手交替 + 双拳双脚"混合 run，本脚本只用其中 T1/T2 两类段）。
  等等——按官方说明逐 run 语义是：
    R03/R07/R11：任务 1（真实运动，左右拳/双手双脚交替）；
    R04/R08/R12：任务 2（想象，左拳或右拳，按屏幕提示）；
    R05/R06/R09/R10/R13/R14：任务 1/2 的双手双脚变体。
  本管线取任务 2 的运动想象 run：R04、R08、R12；事件码映射 2 类：
    T1 -> 左手(0)，T2 -> 右手(1)。（R12 里若出现 T3/T4 双拳双脚段，不用。）

流程：
  1. mne.io.read_raw_edf 读每个 run 的 EDF+（64 通道 EEG，160 Hz，注解内嵌）；
  2. 带通 4-40 Hz（FIR，mne 默认）+ 60 Hz 陷波 + 平均参考；
  3. 按想象事件切 3 s 段（事件后 0-3 s，480 采样点）；
  4. 每段 zscore 标准化（按段内逐通道，训练侧无需再归一化）；
  5. 存 npz 缓存：X[N, C, T] float32、y[N] int64、meta（被试/run/事件码）。

用法：
    server/.venv/bin/python server/scripts/eeg/preprocess.py --subjects S001,S002
    server/.venv/bin/python server/scripts/eeg/preprocess.py --subjects S001:S020
"""
import argparse
import os

import mne
import numpy as np

mne.set_log_level("WARNING")

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DATA = os.path.join(ROOT, "data", "eegmmidb")
CACHE = os.path.join(DATA, "cache")
SFREQ = 160.0
TMIN, TMAX = 0.0, 3.0 - 1.0 / SFREQ  # 事件后 0-3 s（mne 的 tmax 含端点，减一个采样步 -> 恰 480 点）
IMAGERY_RUNS = ["R04", "R08", "R12"]  # 任务 2：运动想象（左右手两类）
# 注解描述 -> 类别（左手=0 / 右手=1）；T0 休息不用，T3/T4（双脚/双拳）不用
LABEL_MAP = {"T1": 0, "T2": 1}


def parse_subjects(spec):
    out = []
    for part in spec.split(","):
        part = part.strip().upper()
        if not part:
            continue
        if ":" in part:
            lo, hi = part.split(":")
            out += [f"S{s:03d}" for s in range(int(lo[1:]), int(hi[1:]) + 1)]
        else:
            out.append(part)
    return out


def process_run(subject, run):
    """读一个 run -> 滤波 -> 分段。返回 (X[n, C, T] f32, y[n] i64) 或 None。"""
    edf = os.path.join(DATA, subject, f"{subject}{run}.edf")
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
    # 只留 EEG 通道（EEGMMIDB 里有 64 路 EEG，无其他生理通道）
    raw.pick_types(eeg=True, exclude="bads")
    # EEGMMIDB 实测有 3 个被试（S088/S092/S100）全 run 为 128 Hz 采样（其余 106 人 160 Hz）；
    # 统一重采样到 160 Hz，保证段长一致（3 s -> 480 点）。160 Hz 被试不受影响。
    if raw.info["sfreq"] != SFREQ:
        raw.resample(SFREQ, verbose="ERROR")
    # 降采样不需要（160 Hz 直接用）；滤波链写死：带通 4-40 -> 陷波 60 -> 平均参考
    raw.filter(4.0, 40.0, verbose="ERROR")
    raw.notch_filter(60.0, verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR")

    events, event_id_map = mne.events_from_annotations(raw, event_id=LABEL_MAP, verbose="ERROR")
    # events_from_annotations 的 event_id 参数给出 {描述: 码}；我们要的是 T1/T2 的事件
    if events.shape[0] == 0:
        return None
    epochs = mne.Epochs(
        raw, events, event_id=event_id_map, tmin=TMIN, tmax=TMAX,
        baseline=None, preload=True, reject_by_annotation=True, verbose="ERROR",
    )
    X = epochs.get_data(copy=True).astype(np.float32)  # [n, C, T]
    codes = epochs.events[:, 2]
    # 类别码 -> 0/1（event_id_map 给的码按 dict 顺序是 0/1，但用查表稳妥）
    name_by_code = {v: k for k, v in event_id_map.items()}
    y = np.array([LABEL_MAP[name_by_code[c]] for c in codes], dtype=np.int64)

    # 逐段逐通道 zscore（每段用自己的均值/方差；测试/导出侧照搬同一约定）
    mu = X.mean(axis=2, keepdims=True)
    sd = X.std(axis=2, keepdims=True) + 1e-8
    X = (X - mu) / sd
    return X, y


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", required=True, help="S001,S002 或 S001:S020")
    ap.add_argument("--out", default=None, help="缓存 npz 路径（默认 data/eegmmidb/cache/<范围>.npz）")
    args = ap.parse_args()
    subjects = parse_subjects(args.subjects)

    os.makedirs(CACHE, exist_ok=True)
    Xs, ys, metas = [], [], []
    skipped = []
    for subject in subjects:
        for run in IMAGERY_RUNS:
            edf = os.path.join(DATA, subject, f"{subject}{run}.edf")
            if not os.path.exists(edf):
                skipped.append(f"{subject}/{run}: no edf")
                continue
            out = process_run(subject, run)
            if out is None:
                skipped.append(f"{subject}/{run}: no T1/T2 events")
                continue
            X, y = out
            Xs.append(X)
            ys.append(y)
            metas += [{"subject": subject, "run": run, "code": int(c)} for c in y]
        print(f"{subject}: total segments so far {sum(len(a) for a in Xs)}", flush=True)

    if skipped:
        print("skipped:", skipped)
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    out_path = args.out or os.path.join(CACHE, f"mi2_{'_'.join(subjects)}.npz")
    np.savez_compressed(out_path, X=X, y=y, meta=np.array(metas, dtype=object))
    n_left = int((y == 0).sum())
    n_right = int((y == 1).sum())
    n_subj = len({m["subject"] for m in metas})
    print(f"saved {out_path}")
    print(f"X {X.shape} (C={X.shape[1]}, T={X.shape[2]}), y: left={n_left} right={n_right}, subjects={n_subj}")


if __name__ == "__main__":
    main()
