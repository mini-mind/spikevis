/**
 * EDF 对数批（JS 侧）数据导出：把自写解析的读数写成 JSON，供
 * test/run_edf_cross_checks.py 用 pyedflib 比对。
 *
 * 数据流：本脚本（node）-> test/output/edf_dump.json -> python 读同一批
 * fixtures + 该 JSON -> 逐项比对 -> 任一差异非零退出。
 *
 * 导出口径（对 pyedflib 与 edfcore 同一口径）：
 * - 每信号前 2000 个样本的 raw digital（整数）与缩放后 physical（f64 全精度）；
 * - 随机访问窗口：中段 2 条记录的 digital + physical（证明记录偏移公式一致）；
 * - 全部非空文本注释（onset/duration/text）。
 * 对拍跳过的坑样本（pyedflib 拒读）由 python 侧如实记录，不静默。
 */

import { readFileSync, mkdirSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as edf from '../src/core/edf/index.js';
import { writeOutputAtomic } from './helpers.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, '..');
const OUT_PATH = join(ROOT, 'test', 'output', 'edf_dump.json');
const MAX_SAMPLES = 2000;

const FIXTURES = [
  'calib.rec',
  'edffile.rec',
  'K-complex.rec',
  'PositiveSpikes.edf',
  'edf_basic_two_signals.edf',
  'edf_degenerate_range.edf',
  'edf_inverted_range.edf',
  'edf_records_minus1.edf',
  'edfplus_c_events.edf',
  'edfplus_d_gaps.edf',
  'bdf_plus_24bit.bdf',
];

// 语料可选：在场才进对拍（data/ 不入库，干净机器上自动缺席）
const CORPUS_DIR = join(ROOT, 'data', 'corpus', 'edf');
const CORPUS_FILES = ['Osas2002plusQRS.edf', 'Osas2002.edf'];

async function dumpFile(path) {
  const bytes = new Uint8Array(readFileSync(path));
  const source = edf.createMemorySource(bytes);
  const doc = await edf.openEdfSource(source);
  const scan = await edf.scanAnnotations(source, doc);
  const out = {
    format: doc.header.variant,
    plus: doc.header.plus,
    recordCount: doc.recordCount,
    recordCountSource: doc.recordCountSource,
    recordDurationS: doc.header.recordDurationS,
    headerBytes: doc.header.headerBytes,
    signals: doc.header.signals.map((sig) => ({
      index: sig.index,
      label: sig.label,
      unit: sig.unit,
      sampleRate: edf.signalSampleRate(doc.header, sig),
      physicalMin: sig.physicalMin,
      physicalMax: sig.physicalMax,
      digitalMin: sig.digitalMin,
      digitalMax: sig.digitalMax,
      samplesPerRecord: sig.samplesPerRecord,
      isAnnotation: sig.isAnnotation,
    })),
    signalsData: [],
    annotations: scan.annotations
      .filter((e) => e.text !== '')
      .map((e) => ({ onsetS: e.onsetS, durationS: e.durationS, text: e.text })),
    window: null,
  };
  const header = doc.header;
  const dataSignals = doc.header.signals.filter((s2) => !s2.isAnnotation);
  // 前 2000 样本（跨记录解交织路径）
  const headRecords = Math.min(doc.recordCount, Math.ceil(MAX_SAMPLES / Math.max(1, ...dataSignals.map((s3) => s3.samplesPerRecord))));
  const headBytes = await source.readBytes(header.headerBytes, Math.min(headRecords, doc.recordCount) * header.recordByteLength);
  for (const sig of dataSignals) {
    const digital = edf.decodeSignalRecords(headBytes, header, sig.index, Math.min(headRecords, doc.recordCount));
    const physical = edf.scaleSamples(digital, sig);
    out.signalsData.push({
      index: sig.index,
      digital: Array.from(digital.subarray(0, MAX_SAMPLES)),
      physical: Array.from(physical.subarray(0, MAX_SAMPLES)),
    });
  }
  // 中段 2 记录窗口（随机访问偏移路径）
  if (doc.recordCount >= 2) {
    const r0 = Math.floor(doc.recordCount / 2);
    const count = Math.min(2, doc.recordCount - r0);
    const wBytes = await source.readBytes(header.headerBytes + r0 * header.recordByteLength, count * header.recordByteLength);
    out.window = { startRecord: r0, records: count, signals: [] };
    for (const sig of dataSignals) {
      const digital = edf.decodeSignalRecords(wBytes, header, sig.index, count);
      const physical = edf.scaleSamples(digital, sig);
      out.window.signals.push({ index: sig.index, digital: Array.from(digital), physical: Array.from(physical) });
    }
  }
  return out;
}

const dump = { generatedBy: 'test/edf_dump.mjs', files: {}, corpusPresent: {} };
for (const name of FIXTURES) {
  dump.files[name] = await dumpFile(join(ROOT, 'test', 'fixtures', 'edf', name));
}
for (const name of CORPUS_FILES) {
  const path = join(CORPUS_DIR, name);
  dump.corpusPresent[name] = existsSync(path);
  if (existsSync(path)) {
    dump.files[name] = await dumpFile(path);
  }
}

mkdirSync(join(ROOT, 'test', 'output'), { recursive: true });
writeOutputAtomic(OUT_PATH, JSON.stringify(dump));
console.log(`edf_dump.mjs: ${Object.keys(dump.files).length} 个文件导出到 ${OUT_PATH}`);
