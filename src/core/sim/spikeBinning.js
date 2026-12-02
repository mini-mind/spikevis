/**
 * 真实放电 → 仿真输入的分箱（桥 1：把 NWB 记录的 spike_times 灌进 NIR 仿真）。
 *
 * 时间单位约定：spike_times 与 t0、dt 全部用秒（NWB /units/spike_times 的存储
 * 单位就是秒）。第 t 步 = 1 当且仅当该单元在 [t0 + t·dt, t0 + (t+1)·dt) 内至少
 * 放电一次（左闭右开）；同一步内多次放电仍记 1（本模块只回答"有没有放电"，
 * 不计次数）。输出是 Float32Array 的 0/1，布局与 stimuli.js 一致：[t*n + i]，
 * n = 单元数，通道顺序按调用方给定顺序（binUnits 的 spikeTimesByUnit 数组顺序，
 * unitIds 仅作长度对账）。
 *
 * 算法约定：不许每步线性扫描全部放电——每单元一个指针沿时间轴单向推进
 * （spike_times 必须行内升序，进函数先做一次 O(N) 单调性校验，乱序/非有限值
 * 直接抛错），总代价 O(S + N)（S = 步数，N = 放电总数）。
 *
 * 边界归属：按窗口边缘的 IEEE754 计算值（t0 + k·dt）直接比较，左闭右开——
 * 放电恰好等于某步起点归该步，恰好等于某步终点归下一步。测试与调用方
 * 应使用与边缘同一套算式生成边界时刻（如 t0=1、dt=0.25 这类二进制精确值）。
 */

import { SimError } from './engine.js';

/** 公共参数校验：dt 正有限、steps 正整数、t0 有限，非法抛 SimError('bad-input') */
function checkCommon(dt, steps, t0, who) {
  if (typeof dt !== 'number' || !Number.isFinite(dt) || dt <= 0) {
    throw new SimError('bad-input', `${who}: dt 必须是正的有限数（秒），得到 ${dt}`, { dt });
  }
  if (!Number.isInteger(steps) || steps < 1) {
    throw new SimError('bad-input', `${who}: steps 必须是 >=1 的整数，得到 ${steps}`, { steps });
  }
  if (typeof t0 !== 'number' || !Number.isFinite(t0)) {
    throw new SimError('bad-input', `${who}: t0 必须是有限数（秒），得到 ${t0}`, { t0 });
  }
}

/** spike_times 必须是 Array 或 TypedArray（接受 Float64Array 视图）；乱序/非有限值抛错 */
function checkSpikeRow(spikes, who) {
  if (!spikes || typeof spikes.length !== 'number' || typeof spikes !== 'object') {
    throw new SimError('bad-input', `${who}: spike_times 必须是数组或 TypedArray，得到 ${spikes === null ? 'null' : typeof spikes}`);
  }
  for (let j = 0; j < spikes.length; j += 1) {
    const x = spikes[j];
    if (!Number.isFinite(x)) {
      throw new SimError('bad-input', `${who}: spike_times[${j}] = ${x} 不是有限数（秒）`, { index: j });
    }
    if (j > 0 && x < spikes[j - 1]) {
      throw new SimError('bad-input', `${who}: spike_times[${j}] = ${x} 小于前值 ${spikes[j - 1]}（必须行内升序）`, { index: j });
    }
  }
}

/**
 * 把一个单元的放电扫进输出数组：out[offset + t·stride]（stride = 单元数，offset =
 * 本单元通道号）。指针单向推进：任何时刻指针左侧的放电都已落在已处理窗口之外，
 * 之后的步只从指针处继续。
 */
function binOneInto(spikes, dt, steps, t0, out, offset, stride) {
  const N = spikes.length;
  let p = 0;
  for (let t = 0; t < steps; t += 1) {
    const lo = t0 + t * dt;
    const hi = t0 + (t + 1) * dt;
    // 跳过窗口起点之前的放电（lo 随 t 单调增，跳过永久安全）
    while (p < N && spikes[p] < lo) p += 1;
    if (p >= N) break; // 放电耗尽：余下步全 0
    // 数 [lo, hi) 内的放电（== hi 留给下一步；>= hi 停）
    let q = p;
    while (q < N && spikes[q] < hi) q += 1;
    if (q > p) out[offset + t * stride] = 1;
    p = q; // < hi 的放电不可能再落进任何后续窗口
  }
}

/**
 * 单单元分箱：binSpikes({ spikeTimes, dt, steps, t0 = 0 }) → Float32Array(steps)。
 * spikeTimes：该单元的放电时刻（秒，行内升序；Array 或 Float64Array/TypedArray，
 * 接受 NwbSession.readSpikeTimes 的零拷贝视图）。空数组 → 全 0。
 */
export function binSpikes({ spikeTimes, dt, steps, t0 = 0 }) {
  checkCommon(dt, steps, t0, 'binSpikes');
  checkSpikeRow(spikeTimes, 'binSpikes');
  const out = new Float32Array(steps);
  binOneInto(spikeTimes, dt, steps, t0, out, 0, 1);
  return out;
}

/**
 * 多单元分箱：binUnits({ spikeTimesByUnit, dt, steps, t0 = 0, unitIds = null })
 * → Float32Array(steps*n)，n = spikeTimesByUnit.length，布局 [t*n + i]，通道 i
 * 对应 spikeTimesByUnit[i]。unitIds（可选）只是通道对账：给了就必须与单元数
 * 等长，不参与排序——通道顺序完全按数组给定顺序（UI 层负责把"选中顺序"
 * 传成数组顺序）。
 */
export function binUnits({ spikeTimesByUnit, dt, steps, t0 = 0, unitIds = null }) {
  checkCommon(dt, steps, t0, 'binUnits');
  if (!Array.isArray(spikeTimesByUnit) || spikeTimesByUnit.length < 1) {
    throw new SimError('bad-input', `binUnits: spikeTimesByUnit 必须是非空数组（每单元一份 spike_times），得到 ${spikeTimesByUnit === null ? 'null' : spikeTimesByUnit && spikeTimesByUnit.length}`);
  }
  const n = spikeTimesByUnit.length;
  if (unitIds != null && (!Array.isArray(unitIds) || unitIds.length !== n)) {
    throw new SimError('bad-input', `binUnits: unitIds 长度（${unitIds ? unitIds.length : 'null'}）必须与单元数 ${n} 一致（仅作对账，不参与排序）`);
  }
  for (let i = 0; i < n; i += 1) {
    checkSpikeRow(spikeTimesByUnit[i], `binUnits#unit[${i}]`);
  }
  const out = new Float32Array(steps * n);
  for (let i = 0; i < n; i += 1) {
    binOneInto(spikeTimesByUnit[i], dt, steps, t0, out, i, n);
  }
  return out;
}
