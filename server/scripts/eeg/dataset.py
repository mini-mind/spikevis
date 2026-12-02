#!/usr/bin/env python3
"""统一数据产出：读预处理缓存，按被试留出划分 (X, y, meta)。

纪律：留出被试划分——同一被试的段绝不跨训练/测试（held-out subjects）。
划分写死：S001:S016 中前 12 个被试训练、后 4 个测试（小规模快速档，
任务书判据按这个口径写死）。调用方可用 --split 自定义边界。
"""
import argparse
import json
import os

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
CACHE = os.path.join(ROOT, "data", "eegmmidb", "cache")


def load_cache(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    X = data["X"]  # [N, C, T] float32
    y = data["y"]  # [N] int64（0=左手，1=右手）
    meta = [dict(m) for m in data["meta"]]  # {subject, run, code}
    return X, y, meta


def split_by_subject(X, y, meta, train_subjects, test_subjects):
    """按被试清单切分。返回 (Xtr, ytr, Xte, yte, 报告 dict)。"""
    subj_of = np.array([m["subject"] for m in meta])
    train_mask = np.isin(subj_of, list(train_subjects))
    test_mask = np.isin(subj_of, list(test_subjects))
    Xtr, ytr = X[train_mask], y[train_mask]
    Xte, yte = X[test_mask], y[test_mask]
    # 守卫：两组被试交集必须为空（同被试跨训练/测试 = 划分泄漏，直接失败）
    overlap = set(train_subjects) & set(test_subjects)
    assert not overlap, f"被试同时出现在训练与测试侧: {overlap}"
    report = {
        "train_subjects": sorted(set(train_subjects)),
        "test_subjects": sorted(set(test_subjects)),
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "train_left_right": [int((ytr == 0).sum()), int((ytr == 1).sum())],
        "test_left_right": [int((yte == 0).sum()), int((yte == 1).sum())],
    }
    return Xtr, ytr, Xte, yte, report


def default_split(subjects_available):
    """默认划分：被试排序后前 75% 训练、后 25% 测试（小规模快速档）。"""
    subs = sorted(set(subjects_available))
    k = max(1, int(round(len(subs) * 0.75)))
    return subs[:k], subs[k:]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True, help="预处理缓存 npz")
    ap.add_argument("--split-boundary", type=int, default=None,
                    help="排序后前 N 个被试训练、其余测试；缺省 75/25")
    ap.add_argument("--report", default=None, help="划分报告 json 输出路径")
    args = ap.parse_args()

    X, y, meta = load_cache(args.npz)
    subs = sorted({m["subject"] for m in meta})
    if args.split_boundary is not None:
        train_subs, test_subs = subs[:args.split_boundary], subs[args.split_boundary:]
    else:
        train_subs, test_subs = default_split(subs)
    Xtr, ytr, Xte, yte, report = split_by_subject(X, y, meta, train_subs, test_subs)
    report["npz"] = os.path.abspath(args.npz)
    print(json.dumps(report, indent=2))
    if args.report:
        with open(args.report, "w") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
