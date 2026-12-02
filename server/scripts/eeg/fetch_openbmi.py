#!/usr/bin/env python3
"""下载 THOR x NeuroBench 2026 公开预处理 OpenBMI（Lee2019_MI）运动想象数据集。

来源：
  HuggingFace: https://huggingface.co/datasets/NeuroBench/thor_eeg_mi
  原始论文/数据：Lee, Min-Ho et al., "EEG dataset and OpenBMI toolbox for three BCI
  paradigms: an investigation into BCI illiteracy", GigaScience 8(5):giz002, 2019.
  挑战赛主页：https://neuromorphiccommons.com/events/thor-neurobench-2026/

许可说明：
  - OpenBMI (Lee2019_MI / GigaDB) 原始数据为 CC0 1.0 Public Domain Dedication（GigaScience）。
  - HuggingFace 仓库 NeuroBench/thor_eeg_mi 页面未单独声明额外许可，且仅公开 train/val
    划分（比赛私有 test 集未公开发布）。数据落盘在 data/openbmi/（不入库）。

校验和：
  每文件按 HuggingFace LFS 记录的 SHA-256 逐字节校验，失配即删残片并报错。
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_OUT = os.path.join(ROOT, "data", "openbmi")

BASE_URL = "https://huggingface.co/datasets/NeuroBench/thor_eeg_mi/resolve/main"
FILES = {
    "train_X.npy": {
        "size": 910656128,
        "sha256": "59609d9b604e3200de80eef4cd6c2850e6c992ac48c554633e7dda661f7a8ebd",
    },
    "train_y.npy": {
        "size": 58880,
        "sha256": "94fd082fd938f2b62cfc9ffb40362a09bea8c0b74a7b710b1b31329648bdb833",
    },
    "val_X.npy": {
        "size": 214272128,
        "sha256": "b9d32a851d48bccde8c2a9d480a771849d6ba47ff67b720eedcd72a3a33fbc0b",
    },
    "val_y.npy": {
        "size": 13952,
        "sha256": "353a7b94784e32ac57a3c8dc01548198277b61cfcbb4b2d6654ecfedf2508030",
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url, dest, expected_size, max_retries=15):
    import time
    tmp = dest + ".part"
    if os.path.exists(dest) and os.path.getsize(dest) < expected_size and not os.path.exists(tmp):
        os.replace(dest, tmp)
    last_pct = -1
    for attempt in range(1, max_retries + 1):
        existing = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if existing == expected_size:
            os.replace(tmp, dest)
            return
        if existing > expected_size:
            os.remove(tmp)
            existing = 0
        headers = {"User-Agent": "spikevis-openbmi-fetcher/1.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
        else:
            mode = "wb"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = getattr(resp, "status", 200)
                if mode == "ab" and status != 206:
                    existing = 0
                    mode = "wb"
                written = existing
                with open(tmp, mode) as fh:
                    while True:
                        buf = resp.read(1 << 20)
                        if not buf:
                            break
                        fh.write(buf)
                        written += len(buf)
                        pct = int(written * 100 / expected_size)
                        if pct >= last_pct + 10 or written == expected_size:
                            last_pct = pct
                            print(f"  {os.path.basename(dest)}: {written / 1e6:.1f}/{expected_size / 1e6:.1f} MB ({pct}%)", flush=True)
            if os.path.getsize(tmp) == expected_size:
                os.replace(tmp, dest)
                return
            print(f"  [resume {attempt}/{max_retries}] partial {os.path.getsize(tmp)}/{expected_size}, continuing...", flush=True)
        except Exception as exc:
            print(f"  [retry {attempt}/{max_retries}] {type(exc).__name__}: {exc}", flush=True)
            time.sleep(2)
    raise SystemExit(f"failed to complete download of {dest} after {max_retries} attempts (got {os.path.getsize(tmp) if os.path.exists(tmp) else 0}/{expected_size})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--skip-sha256", action="store_true", help="跳过 SHA-256 校验（仅调试用）")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {
        "source": "https://huggingface.co/datasets/NeuroBench/thor_eeg_mi",
        "origin_paper": "Lee et al., GigaScience 8(5):giz002, 2019 (OpenBMI / Lee2019_MI)",
        "license": "OpenBMI original data: CC0 1.0 (GigaDB); HF mirror has no separate license file",
        "files": {},
    }

    for fname, spec in FILES.items():
        dest = os.path.join(args.out_dir, fname)
        need = True
        if os.path.exists(dest) and os.path.getsize(dest) == spec["size"]:
            if args.skip_sha256 or sha256_file(dest) == spec["sha256"]:
                print(f"[ok] {fname} already present and verified ({spec['size']} bytes)", flush=True)
                need = False
            else:
                print(f"[warn] {fname} checksum mismatch, re-downloading", flush=True)
                os.remove(dest)
        if need:
            url = f"{BASE_URL}/{fname}"
            print(f"[get] {url}", flush=True)
            download_file(url, dest, spec["size"])
            got_size = os.path.getsize(dest)
            if got_size != spec["size"]:
                raise SystemExit(f"size mismatch for {fname}: got {got_size}, expected {spec['size']}")
            if not args.skip_sha256:
                got_sha = sha256_file(dest)
                if got_sha != spec["sha256"]:
                    os.remove(dest)
                    raise SystemExit(f"sha256 mismatch for {fname}: got {got_sha}, expected {spec['sha256']}")
                print(f"[verified] {fname} sha256={got_sha}", flush=True)
        manifest["files"][fname] = spec

    # 校验数组形状（-I 风格隔离只读 numpy，allow_pickle=False 防代码执行）
    import numpy as np
    shapes = {}
    for fname in FILES:
        arr = np.load(os.path.join(args.out_dir, fname), mmap_mode="r", allow_pickle=False)
        shapes[fname] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    manifest["arrays"] = shapes
    mpath = os.path.join(args.out_dir, "manifest.json")
    with open(mpath, "w") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print("manifest written:", mpath)
    print(json.dumps(shapes, indent=2))


if __name__ == "__main__":
    main()
