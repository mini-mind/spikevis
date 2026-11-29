#!/usr/bin/env python3
"""EDF/EDF+/BDF 三角对拍批（JS↔Python，npm test 的第五步）。

数据流：本脚本先跑 `node test/edf_dump.mjs`（自写 JS 解析的读数 -> test/output/
edf_dump.json），再用 pyedflib（EDFlib 官方 C 库的绑定）读同一批 fixtures 逐一比对：

1. 头摘要：记录数、记录时长、信号清单（label/采样率/物理与数字区间）；
2. raw digital 采样逐位一致（前 2000 样本 + 中段 2 记录随机访问窗口）；
3. 缩放后 physical：|相对差| <= 1e-9；
4. 注释：条数、onset（|差| <= 1e-9）、时长（pyedflib 缺时长记 -1）、文本一致。

pyedflib 拒读的坑样本（记录数 -1 / 增益 0 / EDF+D）如实记入 skipped 清单
（这些坑在 JS 侧单测 + JS↔JS edfcore 对拍里验证），不静默、不失败。
任何数值差异 -> 非零退出。
"""

import json
import os
import subprocess
import sys

import numpy as np
import pyedflib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'test', 'output')
DUMP = os.path.join(OUT, 'edf_dump.json')

FIXTURES_DIR = os.path.join(ROOT, 'test', 'fixtures', 'edf')
CORPUS_DIR = os.path.join(ROOT, 'data', 'corpus', 'edf')

SCALE_TOLERANCE = 1e-9
ANNO_TOLERANCE = 1e-9


def rel_diff_max(a, b):
    """缩放相对差：全等 -> 0；一方为 0 时退化为绝对差。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    abs_diff = np.abs(a - b)
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)
    rel = abs_diff / denom
    return float(rel.max()), float(abs_diff.max())


def compare_file(name, dump, failures):
    path = os.path.join(FIXTURES_DIR, name)
    if not os.path.exists(path):
        path = os.path.join(CORPUS_DIR, name)
    try:
        reader = pyedflib.EdfReader(path)
    except Exception as e:  # noqa: BLE001 - pyedflib 抛 OSError，如实记 skip
        raw = str(e)
        if '(' in raw:
            reason = raw.rsplit('(', 1)[-1].rstrip(')')
        else:
            reason = raw.split(': ', 1)[-1] if ': ' in raw else raw
        print(f'SKIPPED {name}: pyedflib 拒读（{reason.strip()}）')
        return 'skipped'

    try:
        mine = dump['files'][name]
        headers = reader.getSignalHeaders()
        data_signals_mine = [s for s in mine['signals'] if not s['isAnnotation']]

        # 头摘要：pyedflib 的 signals_in_file 不含注释通道
        if reader.signals_in_file != len(data_signals_mine):
            failures.append(f'{name}: 数据信号数 {reader.signals_in_file} != {len(data_signals_mine)}')
        for m, h in zip(data_signals_mine, headers):
            if m['label'] != h['label'].strip():
                failures.append(f'{name} signal[{m["index"]}] label: {m["label"]!r} != {h["label"].strip()!r}')
            if abs(m['sampleRate'] - h['sample_frequency']) > SCALE_TOLERANCE * max(1.0, abs(m['sampleRate'])):
                failures.append(f'{name} signal[{m["index"]}] 采样率: {m["sampleRate"]} != {h["sample_frequency"]}')
            if abs(m['physicalMin'] - h['physical_min']) > 1e-12 or abs(m['physicalMax'] - h['physical_max']) > 1e-12:
                failures.append(f'{name} signal[{m["index"]}] 物理区间: ({m["physicalMin"]},{m["physicalMax"]}) != ({h["physical_min"]},{h["physical_max"]})')
            if m['digitalMin'] != h['digital_min'] or m['digitalMax'] != h['digital_max']:
                failures.append(f'{name} signal[{m["index"]}] 数字区间: ({m["digitalMin"]},{m["digitalMax"]}) != ({h["digital_min"]},{h["digital_max"]})')

        # raw digital 逐位 + 缩放 <= 1e-9（前 2000 样本）
        for m in data_signals_mine:
            ref_digital = reader.readSignal(m['index'], digital=True)
            ref_physical = reader.readSignal(m['index'], digital=False)
            sig = next(s for s in mine['signalsData'] if s['index'] == m['index'])
            n = len(sig['digital'])
            if not np.array_equal(np.asarray(sig['digital']), ref_digital[:n].astype(np.int64)):
                diff_positions = np.flatnonzero(np.asarray(sig['digital']) != ref_digital[:n].astype(np.int64))
                failures.append(f'{name} signal[{m["index"]}] raw digital 逐位不一致（首差位置 {diff_positions[0]}）')
                continue
            rel, absmax = rel_diff_max(sig['physical'], ref_physical[:n])
            if rel > SCALE_TOLERANCE:
                failures.append(
                    f'{name} signal[{m["index"]}] 缩放相对差 {rel:.3e}（绝对差 {absmax:.3e}）> {SCALE_TOLERANCE}'
                )

        # 随机访问窗口（中段 2 记录）
        if mine['window'] is not None:
            r0 = mine['window']['startRecord']
            count = mine['window']['records']
            for m in data_signals_mine:
                per_rec = m['samplesPerRecord']
                start_sample = r0 * per_rec
                total = int(reader.getNSamples()[m['index']])
                end_sample = min(start_sample + count * per_rec, total)
                ref_digital = reader.readSignal(m['index'], digital=True)[start_sample:end_sample]
                ref_physical = reader.readSignal(m['index'], digital=False)[start_sample:end_sample]
                sig = next(s for s in mine['window']['signals'] if s['index'] == m['index'])
                n = min(len(sig['digital']), len(ref_digital))
                if n == 0:
                    continue
                if not np.array_equal(np.asarray(sig['digital'][:n]), ref_digital[:n].astype(np.int64)):
                    failures.append(f'{name} signal[{m["index"]}] 窗口 raw digital 不一致（记录 {r0} 起）')
                    continue
                rel, absmax = rel_diff_max(sig['physical'][:n], ref_physical[:n])
                if rel > SCALE_TOLERANCE:
                    failures.append(f'{name} signal[{m["index"]}] 窗口缩放相对差 {rel:.3e} > {SCALE_TOLERANCE}')

        # 注释（按 (onset, text) 同序排列；pyedflib 缺时长记 -1）
        ref_onsets, ref_durations, ref_texts = reader.readAnnotations()
        pairs = [
            (float(o), (-1.0 if d < 0 else float(d)), str(t))
            for o, d, t in zip(ref_onsets, ref_durations, ref_texts)
            if str(t) != ''
        ]
        pairs.sort(key=lambda x: (x[0], x[2]))
        mine_annos = sorted(
            [
                (float(a['onsetS']), (-1.0 if a['durationS'] is None else float(a['durationS'])), a['text'])
                for a in mine['annotations']
            ],
            key=lambda x: (x[0], x[2]),
        )
        if len(pairs) != len(mine_annos):
            failures.append(f'{name}: 注释条数 {len(mine_annos)} != pyedflib {len(pairs)}')
        else:
            for i, ((mo, md, mt), (ro, rd, rt)) in enumerate(zip(mine_annos, pairs)):
                if abs(mo - ro) > ANNO_TOLERANCE:
                    failures.append(f'{name} 注释[{i}] "{mt}" onset {mo} != {ro}')
                if abs(md - rd) > ANNO_TOLERANCE:
                    failures.append(f'{name} 注释[{i}] "{mt}" 时长 {md} != {rd}')
                if mt != rt:
                    failures.append(f'{name} 注释[{i}] 文本 {mt!r} != {rt!r}')

        if not failures or not any(f.startswith(name) for f in failures):
            print(f'OK {name}: digital 逐位一致、缩放 <=1e-9、注释 {len(mine_annos)} 条一致')
        return 'ok'
    finally:
        reader.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    dump_path = DUMP
    print('+ node test/edf_dump.mjs')
    r = subprocess.run(['node', os.path.join(HERE, 'edf_dump.mjs')], capture_output=True, text=True)
    print(r.stdout, end='')
    if r.returncode != 0:
        print(r.stderr, end='')
        print('EDF DUMP FAILED')
        return 1
    with open(dump_path) as f:
        dump = json.load(f)

    failures = []
    counts = {'ok': 0, 'skipped': 0}
    for name in dump['files']:
        result = compare_file(name, dump, failures)
        counts[result] += 1

    print()
    print(f'EDF cross checks: {counts["ok"]} 对拍通过, {counts["skipped"]} 个 pyedflib 拒读（见上方 skipped 清单）')
    if failures:
        print('\nEDF CROSS CHECKS FAILED:')
        for f in failures:
            print(' -', f)
        return 1
    print('ALL EDF CROSS CHECKS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
