/**
 * EEG 波形查看滤波器测试（node --test，零 DOM）。
 *
 * 覆盖预注册的全部 7 条数值判据（含单向因果阴性对照）、128/250/512 Hz 多采样率、
 * 滤波关闭时逐位一致断言、懒加载窗口拼接边界连续性（附不带上下文缓冲的阴性对照），
 * 以及多频段组合、直流抑制与非法配置边界防护。
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  EdfSession,
  EdfError,
  ERROR_CODES,
  createMemorySource,
  openEdfSource,
  ensureRecordStarts,
  readSignalWindow,
  designBandpassFir,
  designNotchFir,
  designEegFilter,
  applyZeroPhaseFir,
  applyCausalFir,
  validateFilterConfig,
  normalizeFilterConfig,
} from '../src/core/edf/index.js';

/** 生成幅值为 1、频率 freqHz、采样率 sampleRate、时长 durationS 的正弦波 */
function makeSine(sampleRate, freqHz, durationS = 6) {
  const n = Math.round(sampleRate * durationS);
  const out = new Float64Array(n);
  const w = (2 * Math.PI * freqHz) / sampleRate;
  for (let i = 0; i < n; i += 1) {
    out[i] = Math.sin(w * i);
  }
  return out;
}

/** 去掉首尾各 trimSamples 个瞬态点后取最大绝对幅值 */
function steadyMaxAmplitude(samples, trimSamples) {
  let maxVal = 0;
  for (let i = trimSamples; i < samples.length - trimSamples; i += 1) {
    const a = Math.abs(samples[i]);
    if (a > maxVal) maxVal = a;
  }
  return maxVal;
}

/**
 * 去掉首尾瞬态后提取正波峰位置（支持亚采样抛物线插值，返回峰值下标数组）。
 * 对理想离散正弦波，相邻两点等高时合并为单峰。
 */
function findPositivePeaks(samples, trimSamples) {
  const peaks = [];
  const start = trimSamples + 1;
  const end = samples.length - trimSamples - 1;
  for (let i = start; i < end; i += 1) {
    const prev = samples[i - 1];
    const curr = samples[i];
    const next = samples[i + 1];
    if (curr > 0.5 && curr >= prev && curr > next) {
      // 抛物线顶点估计，消除离散采样网格的 ±0.5 点量化噪声
      const denom = prev - 2 * curr + next;
      const frac = Math.abs(denom) > 1e-12 ? 0.5 * (prev - next) / denom : 0;
      peaks.push(i + frac);
    }
  }
  return peaks;
}

/** 输入与输出波峰集合之间的最大最近峰时间差（采样点数） */
function maxPeakLagSamples(refPeaks, testPeaks) {
  assert.ok(refPeaks.length >= 3, `参照波峰数量不足: ${refPeaks.length}`);
  assert.ok(testPeaks.length >= 3, `待测波峰数量不足: ${testPeaks.length}`);
  let worst = 0;
  for (const p of refPeaks) {
    let best = Infinity;
    for (const q of testPeaks) {
      const d = Math.abs(p - q);
      if (d < best) best = d;
    }
    if (best > worst) worst = best;
  }
  return worst;
}

/** 在指定采样率下跑完整套判据 1–6 */
function assertCoreCriteriaAtSampleRate(fs) {
  const durationS = 6;
  const trim = Math.round(fs * 1); // 去掉首尾各 1 秒瞬态

  const bpKernel = designBandpassFir(fs, 1, 4);
  const notchKernel = designNotchFir(fs, 50);

  // 判据 1：10 Hz 正弦 + 1–4 Hz 带通 -> 输出幅值 < 0.01（阻带衰减 > 40 dB）
  const out10Bp = applyZeroPhaseFir(makeSine(fs, 10, durationS), bpKernel);
  const amp10Bp = steadyMaxAmplitude(out10Bp, trim);
  assert.ok(amp10Bp < 0.01, `fs=${fs}Hz 判据1失败: 10Hz 过 1-4Hz 带通幅值 ${amp10Bp} >= 0.01`);

  // 判据 2：2 Hz 正弦 + 1–4 Hz 带通 -> 输出幅值在 0.95–1.05
  const in2 = makeSine(fs, 2, durationS);
  const out2Bp = applyZeroPhaseFir(in2, bpKernel);
  const amp2Bp = steadyMaxAmplitude(out2Bp, trim);
  assert.ok(
    amp2Bp >= 0.95 && amp2Bp <= 1.05,
    `fs=${fs}Hz 判据2失败: 2Hz 过 1-4Hz 带通幅值 ${amp2Bp} 不在 [0.95, 1.05]`,
  );

  // 判据 3：50 Hz 正弦 + 50 Hz 陷波 -> 输出幅值 < 0.05
  const out50Notch = applyZeroPhaseFir(makeSine(fs, 50, durationS), notchKernel);
  const amp50Notch = steadyMaxAmplitude(out50Notch, trim);
  assert.ok(amp50Notch < 0.05, `fs=${fs}Hz 判据3失败: 50Hz 过 50Hz 陷波幅值 ${amp50Notch} >= 0.05`);

  // 判据 4：10 Hz 正弦 + 50 Hz 陷波 -> 输出幅值在 0.95–1.05
  const out10Notch = applyZeroPhaseFir(makeSine(fs, 10, durationS), notchKernel);
  const amp10Notch = steadyMaxAmplitude(out10Notch, trim);
  assert.ok(
    amp10Notch >= 0.95 && amp10Notch <= 1.05,
    `fs=${fs}Hz 判据4失败: 10Hz 过 50Hz 陷波幅值 ${amp10Notch} 不在 [0.95, 1.05]`,
  );

  // 判据 5：零相位，2 Hz 正弦过 1–4 Hz 带通波峰时间差 < 1 个采样点
  const refPeaks = findPositivePeaks(in2, trim);
  const zeroPhasePeaks = findPositivePeaks(out2Bp, trim);
  const zeroPhaseLag = maxPeakLagSamples(refPeaks, zeroPhasePeaks);
  assert.ok(
    zeroPhaseLag < 1,
    `fs=${fs}Hz 判据5失败: 零相位波峰时间差 ${zeroPhaseLag} >= 1 采样点`,
  );

  // 判据 6（阴性对照）：只做单向因果滤波时，判据 5 必须失败（波峰偏移 >= 1 采样点）
  const out2Causal = applyCausalFir(in2, bpKernel);
  const causalPeaks = findPositivePeaks(out2Causal, trim);
  const causalLag = maxPeakLagSamples(refPeaks, causalPeaks);
  assert.ok(
    causalLag >= 1,
    `fs=${fs}Hz 判据6阴性对照失败: 单向因果滤波波峰差 ${causalLag} < 1，测试未能抓出相移`,
  );
}

describe('EEG 零相位 FIR 滤波器核心判据（250 Hz）', () => {
  it('判据 1–6：250 Hz 下阻带衰减、通带保幅、50 Hz 陷波、零相位对齐与因果阴性对照全部成立', () => {
    assertCoreCriteriaAtSampleRate(250);
  });
});

describe('判据 7：非 250 Hz 采样率（128 Hz / 512 Hz）同样成立', () => {
  it('128 Hz 采样率通过判据 1–6', () => {
    assertCoreCriteriaAtSampleRate(128);
  });

  it('512 Hz 采样率通过判据 1–6', () => {
    assertCoreCriteriaAtSampleRate(512);
  });
});

describe('滤波关闭时取数路径逐位一致 & 窗口边界连续性（sample.edf）', () => {
  const sampleBytes = new Uint8Array(
    readFileSync(new URL('../public/samples/sample.edf', import.meta.url)),
  );

  it('滤波关闭（null / enabled:false）与改动前 readSignalWindow 逐位相同', async () => {
    const source = createMemorySource(sampleBytes);
    const doc = await openEdfSource(source);
    const cache = {};
    await ensureRecordStarts(source, doc, cache);
    const baseline = await readSignalWindow(source, doc, cache.recordStartsS, 2, 10);

    const session = await EdfSession.open(createMemorySource(sampleBytes));
    try {
      const winDefault = await session.readWindow(2, 10);
      const winNull = await session.readWindow(2, 10, null);
      const winDisabled = await session.readWindow(2, 10, {
        enabled: false,
        lowHz: 1,
        highHz: 40,
        notchHz: 50,
      });

      for (const candidate of [winDefault, winNull, winDisabled]) {
        assert.deepEqual(candidate.recordIndices, baseline.recordIndices);
        assert.deepEqual(candidate.recordStartsS, baseline.recordStartsS);
        assert.equal(candidate.signals.length, baseline.signals.length);
        for (let i = 0; i < baseline.signals.length; i += 1) {
          // 用 Uint32Array 视图逐位比对 IEEE-754 Float32 比特（区分 -0/+0 与 NaN）
          const refBits = new Uint32Array(
            baseline.signals[i].data.buffer,
            baseline.signals[i].data.byteOffset,
            baseline.signals[i].data.length,
          );
          const gotBits = new Uint32Array(
            candidate.signals[i].data.buffer,
            candidate.signals[i].data.byteOffset,
            candidate.signals[i].data.length,
          );
          assert.deepEqual(gotBits, refBits, `通道 ${i} 在滤波关闭时未做到逐位相同`);
        }
      }
    } finally {
      await session.close();
    }
  });

  it('窗口拼接无边缘跳变：重叠窗口交界处与整文件滤波数值一致（附无缓冲阴性对照）', async () => {
    const filterCfg = { enabled: true, lowHz: 1, highHz: 40, notchHz: 50 };
    const session = await EdfSession.open(createMemorySource(sampleBytes));
    try {
      // 整文件 0–20s 一次读取并滤波作为真值参照
      const fullRaw = await session.readWindow(0, 20, null);
      // 两个在 8–10s 重叠、且各自靠右/靠左边界紧邻交界面的懒加载窗口
      const winLeft = await session.readWindow(3, 7, filterCfg);  // [3, 10)
      const winRight = await session.readWindow(8, 7, filterCfg); // [8, 15)

      for (let ch = 0; ch < fullRaw.signals.length; ch += 1) {
        const sr = fullRaw.signals[ch].sampleRate;
        const design = designEegFilter(sr, filterCfg);
        const fullFiltered = applyZeroPhaseFir(fullRaw.signals[ch].data, design.kernel);

        // 检查 [8, 10) 重叠区：winLeft 末尾 2 秒 vs winRight 开头 2 秒 vs 整文件真值
        const leftData = winLeft.signals[ch].data;
        const rightData = winRight.signals[ch].data;
        const overlapLen = 2 * sr;
        const leftOffset = (8 - 3) * sr;
        const fullOffset = 8 * sr;

        let maxWinDiff = 0;
        let maxRefDiff = 0;
        for (let k = 0; k < overlapLen; k += 1) {
          const dWin = Math.abs(leftData[leftOffset + k] - rightData[k]);
          const dRef = Math.abs(rightData[k] - fullFiltered[fullOffset + k]);
          if (dWin > maxWinDiff) maxWinDiff = dWin;
          if (dRef > maxRefDiff) maxRefDiff = dRef;
        }
        assert.ok(maxWinDiff < 1e-4, `通道 ${ch} 重叠窗口间最大偏差 ${maxWinDiff} >= 1e-4`);
        assert.ok(maxRefDiff < 1e-4, `通道 ${ch} 与整文件滤波最大偏差 ${maxRefDiff} >= 1e-4`);

        // 阴性对照：若直接对未扩展的裸窗口做滤波，边界处（t=8s）与整文件真值偏差应明显放大
        const rawRight = await session.readWindow(8, 7, null);
        const naiveRight = applyZeroPhaseFir(rawRight.signals[ch].data, design.kernel);
        let naiveEdgeDiff = 0;
        for (let k = 0; k < sr; k += 1) {
          const d = Math.abs(naiveRight[k] - fullFiltered[fullOffset + k]);
          if (d > naiveEdgeDiff) naiveEdgeDiff = d;
        }
        assert.ok(
          naiveEdgeDiff > maxRefDiff * 10 + 1e-3,
          `通道 ${ch} 无上下文缓冲阴性对照未拉开差距: naive=${naiveEdgeDiff}, padded=${maxRefDiff}`,
        );
      }
    } finally {
      await session.close();
    }
  });
});

describe('多频段组合、直流偏置抑制与异常边界防护', () => {
  it('带通 1–40 Hz + 50 Hz 陷波组合：滤除大直流偏置与 50 Hz 工频，保留 10 Hz 脑电节律', () => {
    const fs = 256;
    const n = fs * 6;
    const trim = fs * 2; // 组合核半长约 1.7s，去首尾 2s 瞬态
    const input = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      // 模拟 BDF 常见 50,000 uV 大直流偏置 + 10 uV 10Hz alpha 波 + 20 uV 50Hz 工频干扰
      input[i] = 50000
        + 10 * Math.sin((2 * Math.PI * 10 * i) / fs)
        + 20 * Math.sin((2 * Math.PI * 50 * i) / fs);
    }
    const design = designEegFilter(fs, { enabled: true, lowHz: 1, highHz: 40, notchHz: 50 });
    assert.equal(design.active, true);
    const out = applyZeroPhaseFir(input, design.kernel);

    // 稳态区应接近纯 10 uV 10Hz 正弦波（直流与 50Hz 几乎归零）
    let maxErr = 0;
    for (let i = trim; i < n - trim; i += 1) {
      const target = 10 * Math.sin((2 * Math.PI * 10 * i) / fs);
      const err = Math.abs(out[i] - target);
      if (err > maxErr) maxErr = err;
    }
    assert.ok(maxErr < 0.05, `组合滤波后与目标 10Hz 正弦最大偏差 ${maxErr} >= 0.05 uV`);
  });

  it('60 Hz 工频陷波在 250 Hz 采样率下同样有效抑制 60 Hz 并保留 10 Hz', () => {
    const fs = 250;
    const trim = fs;
    const h60 = designNotchFir(fs, 60);
    const amp60 = steadyMaxAmplitude(applyZeroPhaseFir(makeSine(fs, 60, 6), h60), trim);
    const amp10 = steadyMaxAmplitude(applyZeroPhaseFir(makeSine(fs, 10, 6), h60), trim);
    assert.ok(amp60 < 0.05, `60Hz 陷波残留 ${amp60} >= 0.05`);
    assert.ok(amp10 >= 0.95 && amp10 <= 1.05, `10Hz 通过 60Hz 陷波幅值 ${amp10} 越界`);
  });

  it('单向高通 / 单向低通 / 低采样率通道自动跳过超奈奎斯特级且无 NaN', () => {
    const fs = 250;
    const trim = fs;
    // 仅高通 5 Hz：保留 15 Hz，去掉直流
    const hp = designEegFilter(fs, { enabled: true, lowHz: 5, highHz: null, notchHz: null });
    const hpOut = applyZeroPhaseFir(makeSine(fs, 15, 6).map((v) => v + 100), hp.kernel);
    const hpAmp = steadyMaxAmplitude(hpOut, trim);
    assert.ok(hpAmp >= 0.95 && hpAmp <= 1.05, `单高通幅值 ${hpAmp}`);

    // 仅低通 10 Hz：保留 2 Hz，滤除 40 Hz
    const lp = designEegFilter(fs, { enabled: true, lowHz: null, highHz: 10, notchHz: null });
    const lp40 = steadyMaxAmplitude(applyZeroPhaseFir(makeSine(fs, 40, 6), lp.kernel), trim);
    assert.ok(lp40 < 0.01, `单低通阻带残留 ${lp40}`);

    // 辅助低采样率通道（10 Hz，奈奎斯特 5 Hz）遇到 1–40 Hz + 50 Hz 配置不崩、无 NaN
    const auxDesign = designEegFilter(10, { enabled: true, lowHz: 1, highHz: 40, notchHz: 50 });
    assert.equal(auxDesign.active, true);
    assert.equal(auxDesign.appliedLowHz, 1);
    assert.equal(auxDesign.appliedHighHz, null);
    assert.equal(auxDesign.appliedNotchHz, null);
    const auxOut = applyZeroPhaseFir(new Float64Array(40).fill(5), auxDesign.kernel);
    assert.ok(auxOut.every((v) => Number.isFinite(v)), '低采样率通道滤波不应出现 NaN/Infinity');
  });

  it('非法配置拦截：下限 >= 上限、负数频率与空配置', () => {
    assert.equal(validateFilterConfig({ enabled: true, lowHz: 40, highHz: 10, notchHz: 0 }).valid, false);
    assert.equal(validateFilterConfig({ enabled: true, lowHz: 10, highHz: 10, notchHz: 0 }).valid, false);
    assert.equal(validateFilterConfig({ enabled: true, lowHz: 0, highHz: 0, notchHz: 0 }).valid, false);
    assert.throws(
      () => normalizeFilterConfig({ enabled: true, lowHz: 40, highHz: 10, notchHz: 50 }),
      (e) => e instanceof EdfError && e.code === ERROR_CODES.BAD_INPUT,
    );
    assert.equal(normalizeFilterConfig({ enabled: false, lowHz: 1, highHz: 40, notchHz: 50 }), null);
  });
});
