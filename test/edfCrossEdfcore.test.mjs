/**
 * JS↔JS 三角对拍：自写解析 vs edfcore（独立第三方实现，devDependency）。
 *
 * 判据（跑前写死）：
 * - 数字采样逐位一致（Int32Array 全等）；
 * - 缩放后 f64：|相对差| ≤ 1e-9（两实现同一公式同一次数，预期逐位相等）；
 * - 注释：非空文本事件条数、onset（|差| ≤ 1e-9）、时长、文本逐一一致；
 * - 头摘要：变体/记录数/记录时长/头长一致；
 * - edfcore 对退化增益（pmax==pmin）拒绝缩放（scale undefined + toPhysical 抛
 *   EdfScalingError）：这本身就是坑防御的独立证据，我们的行为（常数 pmin）在
 *   python 对数批里用 pyedflib 验证。
 *
 * 样本：test/fixtures/edf/ 全部 11 个文件（4 官方校准 + 7 合成坑样本）。
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as edfcore from 'edfcore';
import * as edf from '../src/core/edf/index.js';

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

const EXPECT_VARIANT = {
  'edf|C': 'EDF+C',
  'edf|D': 'EDF+D',
  'edf|null': 'EDF',
  'bdf|C': 'BDF+C',
  'bdf|D': 'BDF+D',
  'bdf|null': 'BDF',
};

const SCALE_TOLERANCE = 1e-9;
const ANNO_TOLERANCE = 1e-9;

function loadFixture(name) {
  return new Uint8Array(readFileSync(new URL(`./fixtures/edf/${name}`, import.meta.url)));
}

/** 缩放相对差：两值全等为 0；一方为 0 时退化为绝对差（相对差无定义） */
function maxRelativeDiff(a, b) {
  let maxRel = 0;
  let maxAbs = 0;
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i];
    const y = b[i];
    const abs = Math.abs(x - y);
    if (abs > maxAbs) maxAbs = abs;
    if (abs === 0) continue;
    const rel = abs / Math.max(Math.abs(x), Math.abs(y));
    if (rel > maxRel) maxRel = rel;
  }
  return { maxRel, maxAbs };
}

describe('JS↔JS 三角对拍（自写解析 vs edfcore）', () => {
  for (const name of FIXTURES) {
    describe(name, () => {
      let mine;
      let theirs;
      let source;
      let bytes;

      it('打开并比对头摘要', async () => {
        bytes = loadFixture(name);
        source = edf.createMemorySource(bytes);
        mine = await edf.openEdfSource(source);
        theirs = await edfcore.openEdf(edfcore.byteSource(bytes));
        const mineVariant = EXPECT_VARIANT[`${mine.header.variant}|${mine.header.plus}`];
        assert.equal(mineVariant, theirs.header.variant, `变体: ${mineVariant} vs ${theirs.header.variant}`);
        assert.equal(mine.recordCount, theirs.header.recordCount, `记录数: ${mine.recordCount} vs ${theirs.header.recordCount}`);
        assert.equal(mine.header.recordDurationS, theirs.header.recordDurationSeconds);
        assert.equal(mine.header.headerBytes, theirs.header.headerByteLength);
        assert.equal(mine.header.recordByteLength, theirs.header.recordByteLength);
      });

      it('逐信号：头字段 + 数字采样逐位一致 + 缩放 ≤1e-9', async () => {
        const dataSignalsMine = mine.header.signals.filter((s) => !s.isAnnotation);
        const dataSignalsTheirs = theirs.header.dataSignalIndices.map((i) => theirs.header.signals[i]);
        assert.equal(dataSignalsMine.length, dataSignalsTheirs.length);
        const all = { start: 0, count: theirs.header.recordCount };
        const recordBytes = await edfcore.readRecordBytes(theirs.source, theirs.header, all);
        for (let k = 0; k < dataSignalsMine.length; k += 1) {
          const m = dataSignalsMine[k];
          const t = dataSignalsTheirs[k];
          assert.equal(m.label, t.label, `signal[${k}] label`);
          assert.equal(m.samplesPerRecord, t.samplesPerRecord);
          assert.equal(m.physicalMin, t.physicalMinimum);
          assert.equal(m.physicalMax, t.physicalMaximum);
          assert.equal(m.digitalMin, t.digitalMinimum);
          assert.equal(m.digitalMax, t.digitalMaximum);
          assert.equal(m.unit, t.physicalDimension, `signal[${k}] unit`);
          // 数字采样逐位一致
          const mineDigital = edf.decodeSignalRecords(recordBytes, mine.header, m.index, all.count);
          const theirsDigital = edfcore.decodeDigital(theirs.header, recordBytes, all, t.index);
          assert.equal(mineDigital.length, theirsDigital.length);
          let bitExact = true;
          for (let i = 0; i < mineDigital.length; i += 1) {
            if (mineDigital[i] !== theirsDigital[i]) { bitExact = false; break; }
          }
          assert.ok(bitExact, `signal[${k}] "${m.label}" 数字采样逐位一致`);
          // 缩放后 f64 ≤ 1e-9
          const mineScaled = edf.scaleSamples(mineDigital, m);
          if (t.scale === undefined) {
            // edfcore 拒绝缩放的退化通道：独立证据（我们输出常数 pmin，python 批验证）
            assert.equal(m.scale, null, `signal[${k}] "${m.label}" 两侧都判缩放不可用`);
            assert.ok(mineScaled.every((v) => v === m.physicalMin), `signal[${k}] 退化通道输出常数 pmin`);
          } else {
            const theirsScaled = edfcore.toPhysical(t, theirsDigital);
            const { maxRel, maxAbs } = maxRelativeDiff(mineScaled, theirsScaled);
            assert.ok(
              maxRel <= SCALE_TOLERANCE,
              `signal[${k}] "${m.label}" 缩放相对差 ${maxRel.toExponential(3)}（绝对差 ${maxAbs.toExponential(3)}）> ${SCALE_TOLERANCE}`,
            );
          }
        }
      });

      it('注释：条数/onset/时长/文本一致（时间保持空文本条目除外；无注释通道则两侧都为空）', async () => {
        const mineScan = await edf.scanAnnotations(source, mine);
        if (!mine.header.signals.some((s) => s.isAnnotation)) {
          assert.equal(mineScan.annotations.length, 0);
          assert.equal(theirs.header.annotationSignalIndices.length, 0);
          return;
        }
        const theirsAnnos = await edfcore.readAnnotations(theirs, { start: 0, count: theirs.header.recordCount });
        // 两侧按 (onset, text) 同序排列后再逐对比：edfcore 按 onsetTicks 稳定排序，
        // 我们按文件顺序；集合一致是判据，顺序不是
        const mineEvents = mineScan.annotations
          .filter((e) => e.text !== '')
          .sort((a, b) => a.onsetS - b.onsetS || (a.text < b.text ? -1 : 1));
        const theirsEvents = [...theirsAnnos.annotations].sort(
          (a, b) => a.onsetSecondsFromFirstRecord - b.onsetSecondsFromFirstRecord || (a.text < b.text ? -1 : 1),
        );
        assert.equal(
          mineEvents.length,
          theirsEvents.length,
          `事件条数: ${mineEvents.length} vs ${theirsEvents.length}`,
        );
        let maxOnsetDiff = 0;
        for (let i = 0; i < mineEvents.length; i += 1) {
          const m = mineEvents[i];
          const t = theirsEvents[i];
          const diff = Math.abs(m.onsetS - t.onsetSecondsFromFirstRecord);
          if (diff > maxOnsetDiff) maxOnsetDiff = diff;
          assert.ok(diff <= ANNO_TOLERANCE, `事件 ${i} "${m.text}" onset 差 ${diff} > ${ANNO_TOLERANCE}`);
          if (t.durationSeconds === undefined) {
            assert.equal(m.durationS, null);
          } else {
            assert.ok(Math.abs(m.durationS - t.durationSeconds) <= ANNO_TOLERANCE, `事件 ${i} "${m.text}" 时长`);
          }
          assert.equal(m.text, t.text, `事件 ${i} 文本`);
        }
        if (mineEvents.length > 0) {
          assert.ok(maxOnsetDiff <= ANNO_TOLERANCE, `最大 onset 差 ${maxOnsetDiff}`);
        }
      });
    });
  }
});
