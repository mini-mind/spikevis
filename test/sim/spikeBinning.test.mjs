/**
 * 放电分箱测试（node --test 自动发现；桥 1：NWB spike_times → 仿真输入）。
 *
 * 覆盖：
 * - 手算用例：已知放电时刻与 dt 逐步核对 0/1（期望值在测试里手算，不调被测函数）；
 * - 边界归属：放电恰在步起点（左闭）/步终点（右开，归下一步）/窗外；
 * - t0 偏移与窗口外放电丢弃；同一步多放电记 1 不记数；
 * - 阴性对照（P60）：dt 错改 ×2 结果必须变；窗口平移半个 dt 至少一步不同——
 *   且两份输出各自与自己的手算逐位一致（阴性对照不许靠"两边都错"通过）；
 * - binUnits 通道排列：unitIds 乱序传入不重排通道，通道序 = 数组给定序；
 * - 报错路径：每条配一个"正确输入不报错"的对照（dt/steps/t0 非法、行内乱序、
 *   非有限时刻、unitIds 长度不符、空单元清单）。
 *
 * 边界时刻一律用二进制精确值（0.25/0.5/1/3.5 这类），与实现里窗口边缘的
 * IEEE754 算式逐位可比，测试不引入浮点歧义。
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import { binSpikes, binUnits } from '../../src/core/sim/spikeBinning.js';
import { SimError } from '../../src/core/sim/engine.js';

const f32 = (arr) => Float32Array.from(arr);

/** 断言 got 与 expected 逐位相等（长度与每个元素） */
function expectExact(got, expected, label) {
  assert.ok(got instanceof Float32Array, `${label}: 应返回 Float32Array，得到 ${got && got.constructor && got.constructor.name}`);
  assert.equal(got.length, expected.length, `${label}: 长度 ${got.length} != ${expected.length}`);
  for (let i = 0; i < expected.length; i += 1) {
    assert.ok(Object.is(got[i], expected[i]), `${label}[${i}]: got ${got[i]} != expected ${expected[i]}`);
  }
}

// ---------------------------------------------------------------------------
// 手算逐步核对
// ---------------------------------------------------------------------------

test('手算逐步：dt=0.25 八步，四个放电落第 0/2/5/7 步，2.0 恰在窗外', () => {
  const out = binSpikes({ spikeTimes: [0.1, 0.6, 1.3, 1.99, 2.0], dt: 0.25, steps: 8 });
  // 手算窗口（秒）：[0,.25)=t0 [0.25,.5)=t1 [0.5,.75)=t2 [0.75,1)=t3
  //   [1,1.25)=t4 [1.25,1.5)=t5 [1.5,1.75)=t6 [1.75,2)=t7
  // 0.1→t0；0.6→t2；1.3→t5；1.99→t7；2.0 == 末端开边界 → 丢弃
  expectExact(out, f32([1, 0, 1, 0, 0, 1, 0, 1]), 'binSpikes');
});

test('边界归属：恰在步起点归该步（左闭），恰在步终点归下一步（右开），t0 前丢弃', () => {
  // t0=1, dt=0.25（二进制精确值），步窗：[1,1.25) [1.25,1.5) [1.5,1.75) [1.75,2)
  const out = binSpikes({
    spikeTimes: [0.75, 1.0, 1.25, 1.5, 2.0],
    dt: 0.25, steps: 4, t0: 1,
  });
  // 1.0 == 步0起点 → 步0；1.25 == 步0终点/步1起点 → 步1；1.5 → 步2；
  // 2.0 == 步3终点 → 窗外丢弃；0.75 < t0 → 丢弃
  expectExact(out, f32([1, 1, 1, 0]), '边界');
});

test('t0 偏移：窗口整体后移到 3.5 起，t0 前的 3.4 丢弃', () => {
  const out = binSpikes({ spikeTimes: [3.4, 3.5, 4.0, 4.4], dt: 0.5, steps: 3, t0: 3.5 });
  // 步窗：[3.5,4.0) [4.0,4.5) [4.5,5.0)；3.5→步0；4.0→步1；4.4→步1；3.4→丢弃
  expectExact(out, f32([1, 1, 0]), 't0 偏移');
});

test('同一步多放电记 1：四个放电挤进步 0 只出一个 1（不计数）', () => {
  const out = binSpikes({ spikeTimes: [0.1, 0.2, 0.3, 0.49], dt: 0.5, steps: 2 });
  expectExact(out, f32([1, 0]), '多放电');
});

test('空单元与窗外放电：全 0；输出只含 0/1 且为 Float32Array', () => {
  const out = binSpikes({ spikeTimes: [], dt: 0.25, steps: 3 });
  expectExact(out, f32([0, 0, 0]), '空单元');
  const b = binSpikes({ spikeTimes: [0.01, 9.9], dt: 0.25, steps: 3 });
  for (const v of b) assert.ok(v === 0 || v === 1, `值必须是 0/1，得到 ${v}`);
});

test('指针单向推进：首步与尾部簇都能命中（中间步不受跨步跳过影响）', () => {
  const out = binSpikes({ spikeTimes: [0.1, 2.1, 2.2, 2.25, 2.49], dt: 0.5, steps: 5 });
  // 0.1→步0；2.1/2.2/2.25/2.49 全在 [2.0,2.5)=步4
  expectExact(out, f32([1, 0, 0, 0, 1]), '尾部簇');
});

// ---------------------------------------------------------------------------
// 阴性对照（P60）：改错参数结果必须变，且每份输出各自与手算一致
// ---------------------------------------------------------------------------

test('阴性对照：dt 错改 ×2 必须变结果（两份各与手算逐位一致）', () => {
  const times = [0.3, 0.7, 1.1];
  const good = binSpikes({ spikeTimes: times, dt: 0.5, steps: 3 });
  const bad = binSpikes({ spikeTimes: times, dt: 1.0, steps: 3 });
  // 手算 dt=0.5：0.3→步0 [0,.5)；0.7→步1 [.5,1)；1.1→步2 [1,1.5)
  expectExact(good, f32([1, 1, 1]), 'dt=0.5');
  // 手算 dt=1.0：0.3/0.7→步0 [0,1)；1.1→步1 [1,2)
  expectExact(bad, f32([1, 1, 0]), 'dt=1.0');
  assert.ok(!good.every((v, i) => v === bad[i]), 'dt 翻倍后结果必须不同');
});

test('阴性对照：窗口平移半个 dt 至少一步不同', () => {
  const times = [0.5, 1.2];
  const a = binSpikes({ spikeTimes: times, dt: 0.5, steps: 4, t0: 0 });
  const b = binSpikes({ spikeTimes: times, dt: 0.5, steps: 4, t0: 0.25 });
  // 手算 t0=0：步窗 [0,.5) [.5,1) [1,1.5) [1.5,2)；0.5→步1；1.2→步2
  expectExact(a, f32([0, 1, 1, 0]), 't0=0');
  // 手算 t0=0.25：步窗 [.25,.75) [.75,1.25) [1.25,1.75) [1.75,2.25)；0.5→步0；1.2→步1
  expectExact(b, f32([1, 1, 0, 0]), 't0=0.25');
  let diffSteps = 0;
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) diffSteps += 1;
  assert.ok(diffSteps >= 1, `平移半个 dt 必须至少一步不同，实际不同步数 ${diffSteps}`);
});

// ---------------------------------------------------------------------------
// binUnits：多单元通道排列（unitIds 乱序不重排）
// ---------------------------------------------------------------------------

test('binUnits 通道按数组给定序排列：unitIds 乱序传入不重排，交换数组即交换通道', () => {
  const A = [0.1]; // → 步0
  const B = [0.6]; // → 步2（dt=0.25）
  const ab = binUnits({ spikeTimesByUnit: [A, B], dt: 0.25, steps: 4, unitIds: [7, 3] });
  // 通道0=A、通道1=B：t0 行 [1,0]、t2 行 [0,1]
  expectExact(ab, f32([1, 0, 0, 0, 0, 1, 0, 0]), '[A,B]');
  const ba = binUnits({ spikeTimesByUnit: [B, A], dt: 0.25, steps: 4, unitIds: [3, 7] });
  expectExact(ba, f32([0, 1, 0, 0, 1, 0, 0, 0]), '[B,A]');
  // unitIds 只是长度对账：给 [3,7] 不把 A 排到通道 1
  const ab2 = binUnits({ spikeTimesByUnit: [A, B], dt: 0.25, steps: 4, unitIds: [3, 7] });
  expectExact(ab2, ab, 'unitIds 不参与排序');
});

test('binUnits：空单元通道恒 0；长度 steps*n；Float64Array 与普通数组逐位同结果', () => {
  const out = binUnits({ spikeTimesByUnit: [[], [0.6]], dt: 0.5, steps: 3 });
  expectExact(out, f32([0, 0, 0, 1, 0, 0]), '空通道');
  const arr = binSpikes({ spikeTimes: [0.1, 0.6, 1.3], dt: 0.25, steps: 8 });
  const typed = binSpikes({ spikeTimes: Float64Array.from([0.1, 0.6, 1.3]), dt: 0.25, steps: 8 });
  assert.deepEqual(Array.from(typed), Array.from(arr), 'TypedArray 输入应与普通数组同结果');
  // NwbSession.readSpikeTimes 返回的是大缓存上的 subarray 视图——视图必须同样可用
  const big = Float64Array.from([0, 0.1, 0.6, 1.3, 9]);
  const view = big.subarray(1, 4);
  const fromView = binSpikes({ spikeTimes: view, dt: 0.25, steps: 8 });
  assert.deepEqual(Array.from(fromView), Array.from(arr), 'subarray 视图应与完整数组同结果');
});

// ---------------------------------------------------------------------------
// 报错路径（每条配一个"正确输入不报错"的对照）
// ---------------------------------------------------------------------------

function assertBadInput(fn, label) {
  try {
    fn();
  } catch (e) {
    assert.ok(e instanceof SimError, `${label}: 应抛 SimError，得到 ${e && e.constructor.name}`);
    assert.equal(e.code, 'bad-input', `${label}: 错误码应为 bad-input，得到 ${e.code}`);
    return;
  }
  assert.fail(`${label}: 应抛 SimError(bad-input)，但没有抛错`);
}

test('binSpikes 报错路径：dt=0 / steps=0 / t0=NaN；对照：合法参数不报错', () => {
  assertBadInput(() => binSpikes({ spikeTimes: [0.1], dt: 0, steps: 2 }), 'dt=0');
  assertBadInput(() => binSpikes({ spikeTimes: [0.1], dt: 0.25, steps: 0 }), 'steps=0');
  assertBadInput(() => binSpikes({ spikeTimes: [0.1], dt: 0.25, steps: 2, t0: Number.NaN }), 't0=NaN');
  binSpikes({ spikeTimes: [0.1], dt: 0.25, steps: 2 }); // 对照
});

test('spike_times 行内乱序 / 非有限值 → bad-input；对照：同集合升序不报错', () => {
  assertBadInput(() => binSpikes({ spikeTimes: [0.6, 0.1], dt: 0.25, steps: 2 }), '乱序');
  assertBadInput(() => binSpikes({ spikeTimes: [0.1, Number.NaN], dt: 0.25, steps: 2 }), 'NaN');
  binSpikes({ spikeTimes: [0.1, 0.6], dt: 0.25, steps: 2 }); // 对照
});

test('binUnits 报错路径：unitIds 长度不符 / 空单元清单；对照：长度一致与单元清单非空不报错', () => {
  assertBadInput(() => binUnits({ spikeTimesByUnit: [[0.1], [0.2]], dt: 0.25, steps: 2, unitIds: [1] }), 'unitIds 短');
  assertBadInput(() => binUnits({ spikeTimesByUnit: [], dt: 0.25, steps: 2 }), '空清单');
  binUnits({ spikeTimesByUnit: [[0.1], [0.2]], dt: 0.25, steps: 2, unitIds: [1, 2] }); // 对照
  binUnits({ spikeTimesByUnit: [[0.1]], dt: 0.25, steps: 2 }); // 对照（unitIds 可省）
});
