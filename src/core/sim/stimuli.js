/**
 * 刺激生成器：确定性的输入数组工厂，全部返回 Float32Array(steps*n)，
 * 布局 [t*n + i]。种子随机用 mulberry32（32 位 PRNG，跨平台确定）。
 *
 * rate/poisson 的"速率"均按每步概率理解（本模块不接收 dt；调用方若以 Hz 思考，
 * 需自行把 rate 乘以 dt 再传入，或用 poisson 的可选 dt 参数）。
 */

import { SimError } from './engine.js';

/** 校验公共参数，非法抛 SimError('bad-input') */
function checkStepsN(steps, n, who) {
  if (!Number.isInteger(steps) || steps < 1) {
    throw new SimError('bad-input', `${who}: steps 必须是 >=1 的整数，得到 ${steps}`, { steps });
  }
  if (!Number.isInteger(n) || n < 1) {
    throw new SimError('bad-input', `${who}: n 必须是 >=1 的整数，得到 ${n}`, { n });
  }
}

/**
 * mulberry32：种子 → 返回 [0,1) 均匀随机的确定性函数。
 * （参考实现规模小、可跨语言复刻，保证同种子同序列。）
 */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 常数刺激：每步每通道都是 value。 */
export function constant({ steps, n, value = 1 }) {
  checkStepsN(steps, n, 'constant');
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new SimError('bad-input', `constant: value 必须是有限数，得到 ${value}`, { value });
  }
  const out = new Float32Array(steps * n);
  if (value !== 0) out.fill(value);
  return out;
}

/**
 * 周期刺激：t % every === phase 的步给 value，其余 0。
 * every >= 1，phase 取 0..every-1（越界的按模归一）。
 */
export function periodic({ steps, n, every, value = 1, phase = 0 }) {
  checkStepsN(steps, n, 'periodic');
  if (!Number.isInteger(every) || every < 1) {
    throw new SimError('bad-input', `periodic: every 必须是 >=1 的整数，得到 ${every}`, { every });
  }
  if (!Number.isInteger(phase) || phase < 0) {
    throw new SimError('bad-input', `periodic: phase 必须是非负整数，得到 ${phase}`, { phase });
  }
  const ph = phase % every;
  const out = new Float32Array(steps * n);
  for (let t = 0; t < steps; t += 1) {
    if (t % every === ph) {
      for (let i = 0; i < n; i += 1) out[t * n + i] = value;
    }
  }
  return out;
}

/**
 * 泊松刺激：每步每通道按概率 rate（可选 dt，p = rate·dt，截断到 [0,1]）独立
 * 判定是否发放。随机数按 [t][i] 行主序逐个消耗，保证同种子逐位确定。
 */
export function poisson({ steps, n, rate, seed = 0, dt = 1 }) {
  checkStepsN(steps, n, 'poisson');
  if (typeof rate !== 'number' || !Number.isFinite(rate) || rate < 0) {
    throw new SimError('bad-input', `poisson: rate 必须是非负有限数，得到 ${rate}`, { rate });
  }
  if (typeof dt !== 'number' || !Number.isFinite(dt) || dt <= 0) {
    throw new SimError('bad-input', `poisson: dt 必须是正的有限数，得到 ${dt}`, { dt });
  }
  const p = Math.min(Math.max(rate * dt, 0), 1);
  const rng = mulberry32(seed);
  const out = new Float32Array(steps * n);
  for (let t = 0; t < steps; t += 1) {
    for (let i = 0; i < n; i += 1) {
      out[t * n + i] = rng() < p ? 1 : 0;
    }
  }
  return out;
}

/**
 * 速率刺激：每步每通道按 rates[i] 独立伯努利（rates 是每步概率，长度 n，
 * 越界即抛错）。随机数消耗顺序与 poisson 相同（[t][i] 行主序）。
 */
export function rate({ steps, n, rates, seed = 0 }) {
  checkStepsN(steps, n, 'rate');
  if (!rates || rates.length !== n) {
    throw new SimError('bad-input', `rate: rates 长度必须等于 n=${n}，得到 ${rates ? rates.length : 'null'}`, { n });
  }
  const r = rates instanceof Float32Array ? rates : Float32Array.from(rates, Number);
  for (let i = 0; i < n; i += 1) {
    if (!Number.isFinite(r[i]) || r[i] < 0) {
      throw new SimError('bad-input', `rate: rates[${i}] 必须是非负有限数，得到 ${r[i]}`, { index: i });
    }
  }
  const rng = mulberry32(seed);
  const out = new Float32Array(steps * n);
  for (let t = 0; t < steps; t += 1) {
    for (let i = 0; i < n; i += 1) {
      out[t * n + i] = rng() < Math.min(r[i], 1) ? 1 : 0;
    }
  }
  return out;
}
