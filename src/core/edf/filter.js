/**
 * EEG 波形查看用零相位 FIR 滤波器（纯逻辑，零 DOM/Vue 依赖）。
 *
 * 算法选择：
 *   - 窗函数法（汉宁窗 Hann）设计对称线性相位 I 型 FIR 核（奇数抽头 M = 2*half + 1）；
 *   - 零相位应用：以核中心对齐当前采样做对称卷积（或等价的基-2 FFT 线性卷积），
 *     频率响应严格为实数、相位延迟为 0，峰谷时间位置不偏移；
 *   - 直流与陷波校准：带通/高通核在保持对称与汉宁窗端降的同时扣除直流分量（DC 增益严格 0），
 *     避免 24 位 BDF 常见的大直流偏置穿透；陷波核经带通谱反转并在目标工频点归一，
 *     使工频处增益严格 0、直流增益严格 1；
 *   - 单向因果函数 applyCausalFir 同步导出，供测试阴性对照验证相移检出能力。
 *
 * 懒加载窗口边界处理（前后扩展读缓冲 + 裁切，overlap-discard）：
 *   - EDF 波形按时间窗懒加载，若仅在当前窗内做镜像延拓，相邻窗口交界处两侧看到的
 *     延拓信号不同，翻页或滚动时会出现边缘跳变；
 *   - readFilteredSignalWindow 在滤波器启用时，先按核半长向前后多读 padS 秒的真实
 *     邻近记录，在扩展段上滤波后再裁回目标窗口的记录段：在距文件首尾超过 padS 的
 *     内部区域，结果与整文件滤波数值一致，窗口拼接无边界瑕疵；
 *   - 局限：文件最开头与最末尾（以及 EDF+D 不连续记录的空洞两侧）缺少真实外部数据，
 *     约 padS 秒内采用对称镜像延拓，仍存在轻微边界瞬态；若扩展窗超出单窗字节上限
 *     LIMITS.MAX_WINDOW_BYTES，则自动回退至不扩展的目标窗滤波。
 */

import { ERROR_CODES, LIMITS, EdfError, deepFreeze } from './errors.js';
import { readSignalWindow } from './reader.js';

/** 滤波器默认参数（与 EEG 常用浏览配置一致） */
export const FILTER_DEFAULTS = Object.freeze({
  lowHz: 1,
  highHz: 40,
  notchHz: 50,
  /** 陷波阻带名义宽度（Hz，围绕中心工频 ±2 Hz） */
  notchBandwidthHz: 4,
  /** 单级 FIR 核半长（秒）：0.85s 兼顾 <1s 瞬态、1-4Hz >40dB 阻带衰减，
   *  且不落在 2Hz 整周期（0.5s）倍数上以便因果对照清晰区分相移 */
  halfWindowSeconds: 0.85,
  /** 极低采样率通道的最小核半长（采样点） */
  minHalfLength: 8,
});

/** 界面可选的工频陷波档位（0 表示关闭） */
export const NOTCH_OPTIONS = Object.freeze([0, 50, 60]);

/** 直接卷积与 FFT 卷积的切换阈值（N * half 超过此值走 FFT 加速） */
const FFT_WORK_THRESHOLD = 40000;

/**
 * 校验滤波配置（供 UI 侧提前拦截非法输入，不抛异常）。
 * 返回 { valid: boolean, code: string | null }。
 */
export function validateFilterConfig(config) {
  if (!config || typeof config !== 'object') {
    return { valid: true, code: null };
  }
  const low = parseOptionalFreq(config.lowHz);
  const high = parseOptionalFreq(config.highHz);
  const notch = parseOptionalFreq(config.notchHz);
  if (low === false || high === false || notch === false) {
    return { valid: false, code: 'bad-frequency' };
  }
  if (low !== null && high !== null && low >= high) {
    return { valid: false, code: 'bad-range' };
  }
  if (config.enabled && low === null && high === null && notch === null) {
    return { valid: false, code: 'empty' };
  }
  return { valid: true, code: null };
}

/**
 * 规范化滤波配置：关闭或无有效频段时返回 null（调用方据此直走未滤波原路径）；
 * 参数非法时抛出 EdfError(BAD_INPUT)。
 */
export function normalizeFilterConfig(config) {
  if (!config || typeof config !== 'object' || !config.enabled) {
    return null;
  }
  const low = parseOptionalFreq(config.lowHz);
  const high = parseOptionalFreq(config.highHz);
  const notch = parseOptionalFreq(config.notchHz);
  if (low === false || high === false || notch === false) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, '滤波频率必须是非负有限数');
  }
  if (low !== null && high !== null && low >= high) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, `带通下限 (${low} Hz) 必须小于上限 (${high} Hz)`);
  }
  if (low === null && high === null && notch === null) {
    return null;
  }
  return Object.freeze({
    enabled: true,
    lowHz: low,
    highHz: high,
    notchHz: notch,
  });
}

/** 将可选频率解析为正数或 null（0/null/undefined/空串视为关闭），非法返回 false */
function parseOptionalFreq(value) {
  if (value === null || value === undefined || value === '') return null;
  const num = Number(value);
  if (!Number.isFinite(num) || num < 0) return false;
  return num > 0 ? num : null;
}

/** 汉宁窗系数 w[i]，长度 M >= 3 */
function hannWeight(i, M) {
  return 0.5 * (1 - Math.cos((2 * Math.PI * i) / (M - 1)));
}

/** 按采样率换算单级 FIR 核半长（采样点） */
export function computeHalfLength(sampleRate, halfWindowSeconds = FILTER_DEFAULTS.halfWindowSeconds) {
  if (!(Number.isFinite(sampleRate) && sampleRate > 0)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, `采样率必须是正有限数，实际 ${sampleRate}`);
  }
  return Math.max(FILTER_DEFAULTS.minHalfLength, Math.round(halfWindowSeconds * sampleRate));
}

/**
 * 窗函数法（汉宁窗）设计低通 I 型对称 FIR 核，直流增益严格归一为 1。
 */
export function designLowpassFir(sampleRate, cutoffHz, opts = {}) {
  const nyquist = sampleRate / 2;
  if (!(Number.isFinite(cutoffHz) && cutoffHz > 0 && cutoffHz < nyquist)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, `低通截止频率 ${cutoffHz} Hz 超出有效范围 (0, ${nyquist})`);
  }
  const half = opts.halfLength ?? computeHalfLength(sampleRate, opts.halfWindowSeconds);
  const M = 2 * half + 1;
  const h = new Float64Array(M);
  const wc = (2 * Math.PI * cutoffHz) / sampleRate;
  let sum = 0;
  for (let i = 0; i < M; i += 1) {
    const n = i - half;
    const ideal = n === 0 ? wc / Math.PI : Math.sin(wc * n) / (Math.PI * n);
    const v = ideal * hannWeight(i, M);
    h[i] = v;
    sum += v;
  }
  if (Math.abs(sum) > 1e-12) {
    for (let i = 0; i < M; i += 1) h[i] /= sum;
  }
  return h;
}

/**
 * 窗函数法（汉宁窗）设计高通 I 型对称 FIR 核（谱反转），直流增益严格为 0。
 */
export function designHighpassFir(sampleRate, cutoffHz, opts = {}) {
  const lp = designLowpassFir(sampleRate, cutoffHz, opts);
  const M = lp.length;
  const half = (M - 1) >> 1;
  const h = new Float64Array(M);
  for (let i = 0; i < M; i += 1) h[i] = -lp[i];
  h[half] += 1;
  return h;
}

/**
 * 窗函数法（汉宁窗）设计带通 I 型对称 FIR 核。
 * 支持三种形态：
 *   - lowHz 与 highHz 均有效：带通（精确扣除直流分量，在通带中点归一增益为 1）；
 *   - 仅 lowHz 有效（highHz 为 null）：高通；
 *   - 仅 highHz 有效（lowHz 为 null）：低通。
 */
export function designBandpassFir(sampleRate, lowHz, highHz, opts = {}) {
  if (!(Number.isFinite(sampleRate) && sampleRate > 0)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, `采样率必须是正有限数，实际 ${sampleRate}`);
  }
  const nyquist = sampleRate / 2;
  const hasLow = Number.isFinite(lowHz) && lowHz > 0;
  const hasHigh = Number.isFinite(highHz) && highHz > 0;
  if (!hasLow && !hasHigh) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, '带通设计至少需要提供下限或上限频率');
  }
  if (hasLow && !hasHigh) {
    return designHighpassFir(sampleRate, lowHz, opts);
  }
  if (!hasLow && hasHigh) {
    return designLowpassFir(sampleRate, highHz, opts);
  }
  if (!(lowHz < highHz && highHz < nyquist)) {
    throw new EdfError(
      ERROR_CODES.BAD_INPUT,
      `带通频率 [${lowHz}, ${highHz}] Hz 超出有效范围 (0, ${nyquist})`,
    );
  }
  const half = opts.halfLength ?? computeHalfLength(sampleRate, opts.halfWindowSeconds);
  const M = 2 * half + 1;
  const h = new Float64Array(M);
  const wLow = (2 * Math.PI * lowHz) / sampleRate;
  const wHigh = (2 * Math.PI * highHz) / sampleRate;
  let sumH = 0;
  let sumW = 0;
  for (let i = 0; i < M; i += 1) {
    const n = i - half;
    const w = hannWeight(i, M);
    const ideal = n === 0
      ? (wHigh - wLow) / Math.PI
      : (Math.sin(wHigh * n) - Math.sin(wLow * n)) / (Math.PI * n);
    h[i] = ideal * w;
    sumH += h[i];
    sumW += w;
  }
  // 保持对称与窗端降的同时扣除直流偏移，使 sum(h) === 0
  const dcCorr = sumH / sumW;
  for (let i = 0; i < M; i += 1) {
    h[i] -= dcCorr * hannWeight(i, M);
  }
  // 在通带几何/算术中心点归一增益为 1
  const fMid = 0.5 * (lowHz + highHz);
  const wMid = (2 * Math.PI * fMid) / sampleRate;
  let gain = 0;
  for (let i = 0; i < M; i += 1) {
    gain += h[i] * Math.cos(wMid * (i - half));
  }
  if (Math.abs(gain) > 1e-12) {
    for (let i = 0; i < M; i += 1) h[i] /= gain;
  }
  return h;
}

/**
 * 窗函数法（汉宁窗）设计工频陷波（带阻）I 型对称 FIR 核。
 * 在目标频率 notchHz 处精确归零，直流增益严格为 1。
 */
export function designNotchFir(sampleRate, notchHz, opts = {}) {
  if (!(Number.isFinite(sampleRate) && sampleRate > 0)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, `采样率必须是正有限数，实际 ${sampleRate}`);
  }
  const nyquist = sampleRate / 2;
  if (!(Number.isFinite(notchHz) && notchHz > 0 && notchHz < nyquist)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, `陷波频率 ${notchHz} Hz 超出有效范围 (0, ${nyquist})`);
  }
  const bwHz = opts.bandwidthHz ?? FILTER_DEFAULTS.notchBandwidthHz;
  const half = opts.halfLength ?? computeHalfLength(sampleRate, opts.halfWindowSeconds);
  // 窄阻带钳在 (0, nyquist) 内，确保 128 Hz 采样率下 60 Hz 陷波同样合法
  const margin = Math.min(bwHz / 2, notchHz * 0.5, (nyquist - notchHz) * 0.8);
  const lowHz = Math.max(1e-6, notchHz - margin);
  const highHz = Math.min(nyquist - 1e-6, notchHz + margin);
  const bp = designBandpassFir(sampleRate, lowHz, highHz, { halfLength: half });
  const M = bp.length;
  const w0 = (2 * Math.PI * notchHz) / sampleRate;
  let gain = 0;
  for (let i = 0; i < M; i += 1) {
    gain += bp[i] * Math.cos(w0 * (i - half));
  }
  const h = new Float64Array(M);
  const scale = Math.abs(gain) > 1e-12 ? 1 / gain : 1;
  for (let i = 0; i < M; i += 1) {
    h[i] = -bp[i] * scale;
  }
  h[half] += 1;
  return h;
}

/** 两个实数核线性卷积（两对称奇数核相卷仍为对称奇数核，严格零相位） */
function convolveKernels(a, b) {
  const out = new Float64Array(a.length + b.length - 1);
  for (let i = 0; i < a.length; i += 1) {
    const ai = a[i];
    for (let j = 0; j < b.length; j += 1) {
      out[i + j] += ai * b[j];
    }
  }
  return out;
}

/**
 * 为指定通道采样率设计组合零相位 FIR 滤波器（带通 + 陷波合并为单核）。
 *
 * 多采样率文件兼容：若某辅助通道采样率很低（如 10 Hz 呼吸通道），
 * 超出该通道奈奎斯特频率的上限或陷波级自动跳过，不报错、不产生 NaN。
 */
export function designEegFilter(sampleRate, config, opts = {}) {
  const norm = normalizeFilterConfig(config);
  if (!norm || !(Number.isFinite(sampleRate) && sampleRate > 0)) {
    return Object.freeze({
      active: false,
      kernel: null,
      halfLength: 0,
      padS: 0,
      appliedLowHz: null,
      appliedHighHz: null,
      appliedNotchHz: null,
    });
  }
  const nyquist = sampleRate / 2;
  const eps = nyquist * 1e-4;
  // 按本通道奈奎斯特频率裁剪有效频段
  const effLow = norm.lowHz !== null && norm.lowHz < nyquist - eps ? norm.lowHz : null;
  const effHigh = norm.highHz !== null && norm.highHz < nyquist - eps ? norm.highHz : null;
  const effNotch = norm.notchHz !== null && norm.notchHz < nyquist - eps ? norm.notchHz : null;

  let kernel = null;
  let appliedLowHz = null;
  let appliedHighHz = null;
  if (effLow !== null && effHigh !== null && effLow < effHigh) {
    kernel = designBandpassFir(sampleRate, effLow, effHigh, opts);
    appliedLowHz = effLow;
    appliedHighHz = effHigh;
  } else if (effLow !== null && norm.highHz === null) {
    kernel = designHighpassFir(sampleRate, effLow, opts);
    appliedLowHz = effLow;
  } else if (effLow !== null && norm.highHz !== null && effHigh === null) {
    // 通道采样率低于所设上限时，上限自然放开，仅保留下限高通
    kernel = designHighpassFir(sampleRate, effLow, opts);
    appliedLowHz = effLow;
  } else if (effHigh !== null && norm.lowHz === null) {
    kernel = designLowpassFir(sampleRate, effHigh, opts);
    appliedHighHz = effHigh;
  }

  let appliedNotchHz = null;
  if (effNotch !== null) {
    const notchKernel = designNotchFir(sampleRate, effNotch, opts);
    kernel = kernel ? convolveKernels(kernel, notchKernel) : notchKernel;
    appliedNotchHz = effNotch;
  }

  if (!kernel) {
    return Object.freeze({
      active: false,
      kernel: null,
      halfLength: 0,
      padS: 0,
      appliedLowHz: null,
      appliedHighHz: null,
      appliedNotchHz: null,
    });
  }

  const halfLength = (kernel.length - 1) >> 1;
  return Object.freeze({
    active: true,
    kernel,
    halfLength,
    padS: halfLength / sampleRate,
    appliedLowHz,
    appliedHighHz,
    appliedNotchHz,
  });
}

/** O(1) 对称镜像索引映射：将任意整数索引折返到 [0, n - 1] */
function reflectIndex(idx, n) {
  if (n <= 1) return 0;
  const period = 2 * (n - 1);
  let m = idx % period;
  if (m < 0) m += period;
  return m < n ? m : period - m;
}

/** 迭代基-2 Cooley-Tukey FFT（原地计算，invert=true 为逆变换） */
function fftInPlace(re, im, invert) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((2 * Math.PI) / len) * (invert ? 1 : -1);
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j += 1) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }
  if (invert) {
    const invN = 1 / n;
    for (let i = 0; i < n; i += 1) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

/** 直接对称卷积（利用 h[half - d] === h[half + d] 减半乘法次数） */
function applyZeroPhaseDirect(samples, kernel) {
  const N = samples.length;
  const M = kernel.length;
  const half = (M - 1) >> 1;
  const y = new Float64Array(N);
  const hCenter = kernel[half];
  const leftEnd = Math.min(N, half);
  const rightStart = Math.max(leftEnd, N - half);

  // 左边界（镜像延拓）
  for (let n = 0; n < leftEnd; n += 1) {
    let acc = hCenter * samples[n];
    for (let d = 1; d <= half; d += 1) {
      acc += kernel[half - d] * (samples[reflectIndex(n - d, N)] + samples[reflectIndex(n + d, N)]);
    }
    y[n] = acc;
  }
  // 内部无分支快路径
  for (let n = leftEnd; n < rightStart; n += 1) {
    let acc = hCenter * samples[n];
    for (let d = 1; d <= half; d += 1) {
      acc += kernel[half - d] * (samples[n - d] + samples[n + d]);
    }
    y[n] = acc;
  }
  // 右边界（镜像延拓）
  for (let n = rightStart; n < N; n += 1) {
    let acc = hCenter * samples[n];
    for (let d = 1; d <= half; d += 1) {
      acc += kernel[half - d] * (samples[reflectIndex(n - d, N)] + samples[reflectIndex(n + d, N)]);
    }
    y[n] = acc;
  }
  return y;
}

/** FFT 线性卷积加速版（与直接对称卷积数值等价，精度 ~1e-13） */
function applyZeroPhaseFft(samples, kernel) {
  const N = samples.length;
  const M = kernel.length;
  const half = (M - 1) >> 1;
  const padLen = N + 2 * half;
  let L = 1;
  while (L < padLen + M - 1) L <<= 1;

  const xRe = new Float64Array(L);
  const xIm = new Float64Array(L);
  const hRe = new Float64Array(L);
  const hIm = new Float64Array(L);

  for (let i = 0; i < padLen; i += 1) {
    xRe[i] = samples[reflectIndex(i - half, N)];
  }
  for (let k = 0; k < M; k += 1) {
    hRe[k] = kernel[k];
  }

  fftInPlace(xRe, xIm, false);
  fftInPlace(hRe, hIm, false);
  for (let i = 0; i < L; i += 1) {
    const r = xRe[i] * hRe[i] - xIm[i] * hIm[i];
    const im = xRe[i] * hIm[i] + xIm[i] * hRe[i];
    xRe[i] = r;
    xIm[i] = im;
  }
  fftInPlace(xRe, xIm, true);

  // xPad[i] = samples[i - half]，卷积结果在 2*half + n 处对齐对称核中心
  const y = new Float64Array(N);
  const offset = 2 * half;
  for (let n = 0; n < N; n += 1) {
    y[n] = xRe[n + offset];
  }
  return y;
}

/**
 * 对一维波形数组施加零相位对称 FIR 滤波，返回 Float64Array。
 * 核必须为奇数长度；空数组直接返回空 Float64Array。
 */
export function applyZeroPhaseFir(samples, kernel) {
  if (!samples || samples.length === 0) return new Float64Array(0);
  if (!kernel || kernel.length === 0 || (kernel.length & 1) === 0) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, '零相位 FIR 核必须是奇数长度的非空数组');
  }
  const half = (kernel.length - 1) >> 1;
  if (samples.length * half > FFT_WORK_THRESHOLD) {
    return applyZeroPhaseFft(samples, kernel);
  }
  return applyZeroPhaseDirect(samples, kernel);
}

/**
 * 单向因果 FIR 滤波：y[n] = sum_{k=0}^{M-1} h[k] * x[n - k]（群延迟为 half 采样点）。
 * 用于阴性对照，证明仅做单向因果滤波会产生相移、无法通过零相位对齐判据。
 */
export function applyCausalFir(samples, kernel) {
  if (!samples || samples.length === 0) return new Float64Array(0);
  if (!kernel || kernel.length === 0) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, 'FIR 核不能为空');
  }
  const N = samples.length;
  const M = kernel.length;
  const y = new Float64Array(N);
  for (let n = 0; n < N; n += 1) {
    let acc = 0;
    const kMax = Math.min(M, n + 1);
    for (let k = 0; k < kMax; k += 1) {
      acc += kernel[k] * samples[n - k];
    }
    y[n] = acc;
  }
  return y;
}

/** 从缓存取或设计指定采样率与配置的滤波器（worker/session 跨窗复用） */
function getCachedFilter(sampleRate, normConfig, kernelCache) {
  if (!kernelCache) return designEegFilter(sampleRate, normConfig);
  const key = `${sampleRate}|${normConfig.lowHz ?? ''}|${normConfig.highHz ?? ''}|${normConfig.notchHz ?? ''}`;
  let design = kernelCache.get(key);
  if (!design) {
    // 防止频繁改参数时缓存无限增长
    if (kernelCache.size > 64) kernelCache.clear();
    design = designEegFilter(sampleRate, normConfig);
    kernelCache.set(key, design);
  }
  return design;
}

/**
 * 将扩展窗口的记录按时间连续性拆段（EDF/EDF+C 恒为 1 段；EDF+D 遇到记录间空洞
 * 时拆分，避免空洞一侧的波形伪迹经卷积跨空洞泄漏到另一侧）。
 */
function contiguousRecordRuns(recordStartsS, recordDurationS) {
  const count = recordStartsS.length;
  if (count === 0) return [];
  if (!(recordDurationS > 0)) return [[0, count]];
  const tol = Math.max(1e-4, recordDurationS * 1e-4);
  const runs = [];
  let runStart = 0;
  for (let k = 1; k < count; k += 1) {
    const gap = Math.abs(recordStartsS[k] - (recordStartsS[k - 1] + recordDurationS));
    if (gap > tol) {
      runs.push([runStart, k]);
      runStart = k;
    }
  }
  runs.push([runStart, count]);
  return runs;
}

/**
 * 带前后上下文缓冲的窗口读取与零相位滤波（worker 与 inline 会话唯一共用入口）。
 *
 * 滤波关闭（filterConfig 为 null 或 enabled=false）时，直接透传调用原
 * readSignalWindow，保证取数路径与输出和改动前逐位一致。
 */
export async function readFilteredSignalWindow(
  source,
  doc,
  recordStartsS,
  startS,
  durationS,
  filterConfig,
  kernelCache = null,
) {
  const norm = normalizeFilterConfig(filterConfig);
  if (!norm) {
    return readSignalWindow(source, doc, recordStartsS, startS, durationS);
  }

  const { header } = doc;
  const dur = header.recordDurationS;
  const endS = startS + durationS;

  // 为每个数据通道预先查/设计滤波器，并求所需最大上下文缓冲 padS
  const dataSigs = header.signals.filter((s) => !s.isAnnotation);
  const designs = new Map();
  let maxPadS = 0;
  let anyActive = false;
  for (const sig of dataSigs) {
    const sr = dur > 0 ? sig.samplesPerRecord / dur : null;
    const design = getCachedFilter(sr, norm, kernelCache);
    designs.set(sig.index, design);
    if (design.active) {
      anyActive = true;
      if (design.padS > maxPadS) maxPadS = design.padS;
    }
  }
  if (!anyActive) {
    return readSignalWindow(source, doc, recordStartsS, startS, durationS);
  }

  // 向前后扩展 maxPadS 秒读取真实邻近记录；若扩展窗超单窗字节上限则回退不扩展
  const extStartS = Math.max(0, startS - maxPadS);
  const extDurationS = (endS + maxPadS) - extStartS;
  let extWin;
  let padded = true;
  try {
    extWin = await readSignalWindow(source, doc, recordStartsS, extStartS, extDurationS);
  } catch (e) {
    if (e && e.code === ERROR_CODES.WINDOW_TOO_LARGE) {
      padded = false;
      extWin = await readSignalWindow(source, doc, recordStartsS, startS, durationS);
    } else {
      throw e;
    }
  }

  if (extWin.recordIndices.length === 0) {
    return deepFreeze({ startS, endS, recordIndices: [], recordStartsS: [], signals: [] });
  }

  // 找出扩展窗里落在原目标窗口 [startS, endS) 内的记录下标位置
  const keepPositions = [];
  for (let k = 0; k < extWin.recordIndices.length; k += 1) {
    const s = extWin.recordStartsS[k];
    const e = s + (dur > 0 ? dur : 0);
    if (!padded || (dur > 0 ? s < endS && e > startS : s >= startS && s < endS)) {
      keepPositions.push(k);
    }
  }
  if (keepPositions.length === 0) {
    return deepFreeze({ startS, endS, recordIndices: [], recordStartsS: [], signals: [] });
  }

  const targetIndices = keepPositions.map((k) => extWin.recordIndices[k]);
  const targetStartsS = keepPositions.map((k) => extWin.recordStartsS[k]);
  const runs = contiguousRecordRuns(extWin.recordStartsS, dur);

  const signals = extWin.signals.map((sig) => {
    const headerSig = header.signals[sig.index];
    const perRec = headerSig.samplesPerRecord;
    const design = designs.get(sig.index);
    let sourceData = sig.data;

    if (design && design.active && sig.data.length > 0) {
      // 在扩展数据上按连续记录段做 Float64 零相位滤波
      const filteredExt = new Float64Array(sig.data.length);
      for (const [r0, r1] of runs) {
        const segStart = r0 * perRec;
        const segEnd = r1 * perRec;
        const segFiltered = applyZeroPhaseFir(sig.data.subarray(segStart, segEnd), design.kernel);
        filteredExt.set(segFiltered, segStart);
      }
      sourceData = filteredExt;
    }

    // 裁回目标窗口记录段并收口为 Float32Array（与未滤波返回形态一致，便于 worker transferable 回传）
    const out = new Float32Array(keepPositions.length * perRec);
    for (let m = 0; m < keepPositions.length; m += 1) {
      const k = keepPositions[m];
      out.set(sourceData.subarray(k * perRec, (k + 1) * perRec), m * perRec);
    }
    return {
      index: sig.index,
      label: sig.label,
      unit: sig.unit,
      sampleRate: sig.sampleRate,
      sampleStartS: targetStartsS[0],
      data: out,
    };
  });

  return deepFreeze({
    startS,
    endS,
    recordIndices: targetIndices,
    recordStartsS: targetStartsS,
    signals,
  });
}
