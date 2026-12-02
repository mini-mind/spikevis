/**
 * 仿真模块统一出口。
 *
 * - engine.js   参考仿真引擎（compileGraph / runSimulation / SimError）。
 *   神经元按 NIR 方程 τ·v̇ = (v_leak − v) + R·I 的分段恒定电流精确解更新：
 *   输入 x 是步内恒定电流，不是每步已积分的电荷（LI/LIF 输入项 R·x·(1−e^(−dt/τ))，
 *   I/IF 无时间常数按 R·x·dt 积分），详见 engine.js 头注释第 3 条。
 * - stimuli.js  确定性刺激生成器（constant / periodic / poisson / rate）
 * - nirdata.js  NIRData（仿真记录）的 HDF5 编解码（与官方 nir.write_data/read_data 布局一致）
 */

export { SimError, compileGraph, runSimulation } from './engine.js';
export { mulberry32, constant, periodic, poisson, rate } from './stimuli.js';
export { ensureAttrBackend, encodeNirData, parseNirData } from './nirdata.js';
