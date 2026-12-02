#!/usr/bin/env python3
"""下载 PhysioNet EEGMMIDB（EEG Motor Movement/Imagery Dataset）1.0.0。

用法（在仓库根目录用 server/.venv 环境）：
    server/.venv/bin/python server/scripts/eeg/fetch_eegmmidb.py --subjects S001,S002
    server/.venv/bin/python server/scripts/eeg/fetch_eegmmidb.py --subjects S001:S020

数据结构（实测 2026-12-01）：PhysioNet 该数据集没有整包 zip，按被试目录给文件：
    https://physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf .. S001R14.edf
每被试 14 个 run 的 EDF+（R001/R002 是基线，R003..R014 是任务 run），事件注解
内嵌在 EDF+ 里（mne 直接读 annotations）。下载逐文件断点续传（wget -c），
下完按清单校验文件数与非零大小，结果写 data/eegmmidb/manifest.json。

来源与许可（写明，照单全收义务）：
    https://physionet.org/content/eegmmidb/1.0.0/
    许可 ODC-BY 1.0（Open Data Commons Attribution License）。
    引用要求：
      Schalk, G., McFarland, D.J., Hinterberger, T., Wolpaw, J.R.,
      "BCI2000: A General-Purpose Brain-Computer Interface (BCI) System",
      IEEE Trans. Biomed. Eng. 51(6):1034-1043, 2004.
      Goldberger, A.L. et al., "PhysioBank, PhysioToolkit, and PhysioNet",
      Circulation 101(23):e215-e220, 2000.
"""
import argparse
import json
import os
import subprocess
import sys
import time

BASE = "https://physionet.org/files/eegmmidb/1.0.0"
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEST = os.path.join(ROOT, "data", "eegmmidb")
RUNS = [f"R{r:02d}" for r in range(1, 15)]  # 14 个 run，一个不少


def parse_subjects(spec):
    """S001,S002 或 S001:S020（含端点）或 all。"""
    out = []
    for part in spec.split(","):
        part = part.strip().upper()
        if not part:
            continue
        if part == "ALL":
            out += [f"S{s:03d}" for s in range(1, 110)]
        elif ":" in part:
            lo, hi = part.split(":")
            out += [f"S{s:03d}" for s in range(int(lo[1:]), int(hi[1:]) + 1)]
        else:
            out.append(part)
    return out


def fetch_file(remote, local):
    """wget -c 断点续传，失败重试两次。"""
    os.makedirs(os.path.dirname(local), exist_ok=True)
    for attempt in range(3):
        rc = subprocess.call(["wget", "-c", "-q", "--tries=3", "--timeout=60", remote, "-O", local])
        if rc == 0:
            return True
        print(f"  wget rc={rc} (attempt {attempt + 1}/3), retry in 5s", flush=True)
        time.sleep(5)
    return False


def check_subject(subject):
    """校验 14 个 run 的 EDF+ 齐全且非零大小。"""
    missing = []
    for run in RUNS:
        p = os.path.join(DEST, subject, f"{subject}{run}.edf")
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            missing.append(f"{subject}{run}.edf")
    return missing


def main():
    ap = argparse.ArgumentParser(description="下载 EEGMMIDB（ODC-BY 1.0，引用义务见文件头）")
    ap.add_argument("--subjects", required=True, help="S001,S002 或 S001:S020 或 all")
    args = ap.parse_args()
    subjects = parse_subjects(args.subjects)

    manifest_path = os.path.join(DEST, "manifest.json")
    manifest = {
        "source": BASE,
        "license": "ODC-BY 1.0",
        "citation": [
            "Schalk, G., McFarland, D.J., Hinterberger, T., Wolpaw, J.R., "
            "'BCI2000: A General-Purpose Brain-Computer Interface (BCI) System', "
            "IEEE Trans. Biomed. Eng. 51(6):1034-1043, 2004",
            "Goldberger, A.L. et al., 'PhysioBank, PhysioToolkit, and PhysioNet', "
            "Circulation 101(23):e215-e220, 2000",
        ],
        "runs_expected": RUNS,
        "subjects": {},
    }
    if os.path.exists(manifest_path):
        with open(manifest_path) as fh:
            old = json.load(fh)
        manifest["subjects"] = old.get("subjects", {})

    failed = []
    for subject in subjects:
        missing = check_subject(subject)
        if not missing:
            print(f"{subject}: already complete, skip", flush=True)
        else:
            print(f"{subject}: {len(missing)} file(s) missing, downloading", flush=True)
            for fname in missing:
                run = fname[len(subject):].replace(".edf", "")
                remote = f"{BASE}/{subject}/{fname}"
                if not fetch_file(remote, os.path.join(DEST, subject, fname)):
                    failed.append(f"{subject}/{fname}")
        missing = check_subject(subject)
        manifest["subjects"][subject] = {"complete": not missing, "missing": missing}
        if missing:
            failed.append(f"{subject} still missing {missing}")

    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(f"manifest written: {manifest_path}")

    if failed:
        print(f"FAILED subjects/files: {failed}", file=sys.stderr)
        sys.exit(1)
    print("all requested subjects complete")


if __name__ == "__main__":
    main()
