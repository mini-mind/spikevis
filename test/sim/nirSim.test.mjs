/**
 * NIR 参考仿真引擎测试（node --test test/sim/ 自动发现）。
 *
 * 覆盖：
 * - 19 种节点类型各至少 1 个手算对照（算式在测试里按 float32 语义现算，不调引擎）；
 * - 多输入求和、回边一步延迟、子图递归、compileGraph 的 path 选项；
 * - 报错路径（每个报错类用例都带一个"正确输入不报错"的对照）；
 * - 确定性（两次运行逐位相同）、刺激生成器确定性；
 * - NIRData 往返（h5wasm 写 → 读，用 test/helpers.mjs 的后端单例）；
 * - 对拍输出落盘（模型与输入文件存在时）：JS 引擎全部节点的 output/v 写成
 *   test/output/sim/<模型>.js.json+.bin 与 <模型>.jsdata.h5（官方 NIRData 布局），
 *   并写三个阴性对照的变异引擎输出（dt 两倍 / 复位改减阈值 / 严格大于改大于等于）。
 *
 * 变异引擎的加载方式：把 engine.js 源码做文本级改错（改点在引擎里有单点标记
 * SPIKE-CMP / SPIKE-RESET / THR-CMP），改 import 为绝对路径后动态 import——
 * 阴性对照必须是"真的把 bug 造回去"，锚点不唯一时测试响亮失败。
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';

import {
  SimError, compileGraph, runSimulation,
  constant, periodic, poisson, rate, mulberry32,
  encodeNirData, parseNirData,
} from '../../src/core/sim/index.js';
import { readNir } from '../../src/core/nir/read.js';
import { getBackend, makeGraph, makeNode, num, writeOutputAtomic } from '../helpers.mjs';

const f32 = Math.fround;
const F32 = Float32Array;
const iv = (arr) => new Float32Array(arr);
const doc = (graph) => ({ version: 'test', graph });

/** 手搭小图：children 是 {名: 节点记录}，edges 是 [源,目标][] */
function graphOf(children, edges) {
  return makeGraph(children, edges);
}

const iShape = (n) => num('i64', [1], [n]);
const fArr = (shape, values) => num('f32', shape, values);

/** 拉平 shape 的元素数 */
const prod = (shape) => shape.reduce((a, b) => a * b, 1);

/** 断言 records[name].output 逐元素等于 expected（按 float32 精确比较） */
function expectOutput(records, name, expected) {
  const rec = records[name];
  assert.ok(rec, `缺节点记录 ${name}`);
  const got = rec.output;
  assert.equal(got.length, expected.length, `${name} 输出长度 ${got.length} != ${expected.length}`);
  for (let i = 0; i < expected.length; i += 1) {
    assert.ok(Object.is(got[i], expected[i]),
      `${name}[${i}]: got ${got[i]} != expected ${expected[i]}`);
  }
}

/** 断言 records[name].v 逐元素等于 expected */
function expectV(records, name, expected) {
  const rec = records[name];
  assert.ok(rec && rec.v, `缺节点记录或 v：${name}`);
  const got = rec.v;
  for (let i = 0; i < expected.length; i += 1) {
    assert.ok(Object.is(got[i], expected[i]), `${name}.v[${i}]: got ${got[i]} != ${expected[i]}`);
  }
}

// ---------------------------------------------------------------------------
// 19 种节点类型的手算对照
// ---------------------------------------------------------------------------

test('Linear：y=W·x，weight [out,in]（2×3 手算）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(3) }),
    lin: makeNode('Linear', { weight: fArr([2, 3], [1, 0, 2, 0, 1, 1]) }),
    out: makeNode('Output', { shape: iShape(2) }),
  }, [['input', 'lin'], ['lin', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 2, inputs: { input: iv([1, 2, 3, 4, 5, 6]) } });
  // t0: [1,0,2]·[1,2,3]=7, [0,1,1]·[1,2,3]=5；t1: [1,0,2]·[4,5,6]=16, [0,1,1]·[4,5,6]=11
  expectOutput(res.records, 'out', iv([7, 5, 16, 11]));
});

test('Affine：y=W·x+b（1×1 手算）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    aff: makeNode('Affine', { weight: fArr([1, 1], [2]), bias: fArr([1], [0.5]) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'aff'], ['aff', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([3]) } });
  expectOutput(res.records, 'out', iv([6.5]));
});

test('Scale：逐元素乘（手算）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(2) }),
    sc: makeNode('Scale', { scale: fArr([2], [2, 0.5]) }),
    out: makeNode('Output', { shape: iShape(2) }),
  }, [['input', 'sc'], ['sc', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([3, 4]) } });
  expectOutput(res.records, 'out', iv([6, 2]));
});

test('Threshold：严格大于（x==thr 给 0，改 >= 会变）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(3) }),
    thr: makeNode('Threshold', { threshold: fArr([3], [2, 2, 2]) }),
    out: makeNode('Output', { shape: iShape(3) }),
  }, [['input', 'thr'], ['thr', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3]) } });
  expectOutput(res.records, 'out', iv([0, 0, 1]));
});

test('Delay：3 步延迟与 d=0 恒等（环形缓冲，初值 0）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(2) }),
    d1: makeNode('Delay', { delay: fArr([2], [3, 0]) }),
    out: makeNode('Output', { shape: iShape(2) }),
  }, [['input', 'd1'], ['d1', 'out']]);
  const res = runSimulation(doc(graph), { dt: 1, steps: 5, inputs: { input: iv([1,1,1,1,1,1,1,1,1,1]) } });
  // 元素 0：delay 3 步 → 前 3 步 0；元素 1：delay 0 → 恒等
  expectOutput(res.records, 'out', iv([0,1, 0,1, 0,1, 1,1, 1,1]));
});

test('Delay：步数换算 floor(delay/dt+0.5)（2.5→3，0.4→0）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    d1: makeNode('Delay', { delay: fArr([1], [2.5]) }),
    d2: makeNode('Delay', { delay: fArr([1], [0.4]) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'd1'], ['d1', 'd2'], ['d2', 'out']]);
  const res = runSimulation(doc(graph), { dt: 1, steps: 5, inputs: { input: iv([1,1,1,1,1]) } });
  // d1 延迟 3 步，d2 恒等
  expectOutput(res.records, 'out', iv([0, 0, 0, 1, 1]));
});

test('Flatten：(2,2,3) start_dim=1 → (2,6)，元素顺序不变', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [3], [2, 2, 3]) }),
    fl: makeNode('Flatten', {
      input_type: num('i64', [3], [2, 2, 3]),
      start_dim: num('i64', [], [1]),
      end_dim: num('i64', [], [-1]),
    }),
    out: makeNode('Output', { shape: num('i64', [2], [2, 6]) }),
  }, [['input', 'fl'], ['fl', 'out']]);
  const vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv(vals) }, probes: '*' });
  const rec = res.records.fl;
  assert.deepEqual(rec.shape, [2, 6]);
  expectOutput(res.records, 'fl', iv(vals));
  expectOutput(res.records, 'out', iv(vals));
});

test('Flatten：end_dim=2 时 (2,3,4) → (2,12)', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [3], [2, 3, 4]) }),
    fl: makeNode('Flatten', {
      input_type: num('i64', [3], [2, 3, 4]),
      start_dim: num('i64', [], [1]),
      end_dim: num('i64', [], [2]),
    }),
    out: makeNode('Output', { shape: num('i64', [2], [2, 12]) }),
  }, [['input', 'fl'], ['fl', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv(new Array(24).fill(1)) }, probes: '*' });
  assert.deepEqual(res.records.fl.shape, [2, 12]);
});

test('Conv1d：3 抽头 valid（手算 [2,4,6]）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [2], [1, 4]) }),
    conv: makeNode('Conv1d', {
      input_shape: num('i64', [], [4]),
      weight: fArr([1, 1, 3], [1, 2, -1]),
      stride: num('i64', [], [1]),
      padding: { dtype: 'vlen-str', shape: [], data: 'valid' },
      dilation: num('i64', [], [1]),
      groups: num('i64', [], [1]),
      bias: fArr([1], [0]),
    }),
    out: makeNode('Output', { shape: num('i64', [2], [1, 2]) }),
  }, [['input', 'conv'], ['conv', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3, 4]) }, probes: '*' });
  assert.deepEqual(res.records.conv.shape, [1, 2]);
  expectOutput(res.records, 'conv', iv([2, 4]));
});

test('Conv1d：padding same（手算 [0,2,4,11]）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [2], [1, 4]) }),
    conv: makeNode('Conv1d', {
      input_shape: num('i64', [], [4]),
      weight: fArr([1, 1, 3], [1, 2, -1]),
      stride: num('i64', [], [1]),
      padding: { dtype: 'vlen-str', shape: [], data: 'same' },
      dilation: num('i64', [], [1]),
      groups: num('i64', [], [1]),
      bias: fArr([1], [0]),
    }),
    out: makeNode('Output', { shape: num('i64', [2], [1, 4]) }),
  }, [['input', 'conv'], ['conv', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3, 4]) }, probes: '*' });
  assert.deepEqual(res.records.conv.shape, [1, 4]);
  expectOutput(res.records, 'conv', iv([0, 2, 4, 11]));
});

test('Conv1d：stride=2 与 dilation=2（手算 [2,6,10] / [2,4,6]）', () => {
  const mk = (stride, dilation) => graphOf({
    input: makeNode('Input', { shape: num('i64', [2], [1, 7]) }),
    conv: makeNode('Conv1d', {
      input_shape: num('i64', [], [7]),
      weight: fArr([1, 1, 3], [1, 2, -1]),
      stride: num('i64', [], [stride]),
      padding: { dtype: 'vlen-str', shape: [], data: 'valid' },
      dilation: num('i64', [], [dilation]),
      groups: num('i64', [], [1]),
      bias: fArr([1], [0]),
    }),
    out: makeNode('Output', { shape: num('i64', [2], [1, 3]) }),
  }, [['input', 'conv'], ['conv', 'out']]);
  const x = iv([1, 2, 3, 4, 5, 6, 7]);
  const r1 = runSimulation(doc(mk(2, 1)), { dt: 0.001, steps: 1, inputs: { input: x }, probes: '*' });
  expectOutput(r1.records, 'conv', iv([2, 6, 10]));
  const r2 = runSimulation(doc(mk(1, 2)), { dt: 0.001, steps: 1, inputs: { input: x }, probes: '*' });
  expectOutput(r2.records, 'conv', iv([2, 4, 6]));
});

test('Conv2d：2×2 核 valid + bias（手算 [-3.5,-3.5,-3.5,-3.5]）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [3], [1, 3, 3]) }),
    conv: makeNode('Conv2d', {
      input_shape: num('i64', [2], [3, 3]),
      weight: fArr([1, 1, 2, 2], [1, 0, 0, -1]),
      stride: num('i64', [], [1]),
      padding: { dtype: 'vlen-str', shape: [], data: 'valid' },
      dilation: num('i64', [], [1]),
      groups: num('i64', [], [1]),
      bias: fArr([1], [0.5]),
    }),
    out: makeNode('Output', { shape: num('i64', [3], [1, 2, 2]) }),
  }, [['input', 'conv'], ['conv', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3, 4, 5, 6, 7, 8, 9]) }, probes: '*' });
  assert.deepEqual(res.records.conv.shape, [1, 2, 2]);
  expectOutput(res.records, 'conv', iv([-3.5, -3.5, -3.5, -3.5]));
});

test('Conv2d：非方形核 (1×2) same（手算 [-1,-1,3,-1,-1,6,-1,-1,9]）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [3], [1, 3, 3]) }),
    conv: makeNode('Conv2d', {
      input_shape: num('i64', [2], [3, 3]),
      weight: fArr([1, 1, 1, 2], [1, -1]),
      stride: num('i64', [], [1]),
      padding: { dtype: 'vlen-str', shape: [], data: 'same' },
      dilation: num('i64', [], [1]),
      groups: num('i64', [], [1]),
      bias: fArr([1], [0]),
    }),
    out: makeNode('Output', { shape: num('i64', [3], [1, 3, 3]) }),
  }, [['input', 'conv'], ['conv', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3, 4, 5, 6, 7, 8, 9]) }, probes: '*' });
  assert.deepEqual(res.records.conv.shape, [1, 3, 3]);
  // 每点 = x[y][x] − x[y][x+1]（右列补 0）；W 维总填充 1，左 0 右 1
  expectOutput(res.records, 'conv', iv([-1, -1, 3, -1, -1, 6, -1, -1, 9]));
});

test('Conv2d：groups=2（每输出通道只看自己组）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [3], [2, 1, 1]) }),
    conv: makeNode('Conv2d', {
      input_shape: num('i64', [2], [1, 1]),
      weight: fArr([2, 1, 1, 1], [2, 3]),
      stride: num('i64', [], [1]),
      padding: { dtype: 'vlen-str', shape: [], data: 'valid' },
      dilation: num('i64', [], [1]),
      groups: num('i64', [], [2]),
      bias: fArr([2], [0, 0]),
    }),
    out: makeNode('Output', { shape: num('i64', [3], [2, 1, 1]) }),
  }, [['input', 'conv'], ['conv', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([5, 7]) }, probes: '*' });
  expectOutput(res.records, 'conv', iv([10, 21]));
});

test('AvgPool2d：2×2 步长 2（手算 4×4 → [3.5,5.5,11.5,13.5]）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [3], [1, 4, 4]) }),
    pool: makeNode('AvgPool2d', {
      kernel_size: num('i64', [2], [2, 2]),
      stride: num('i64', [2], [2, 2]),
      padding: num('i64', [2], [0, 0]),
    }),
    out: makeNode('Output', { shape: num('i64', [3], [1, 2, 2]) }),
  }, [['input', 'pool'], ['pool', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]) }, probes: '*' });
  expectOutput(res.records, 'pool', iv([3.5, 5.5, 11.5, 13.5]));
});

test('AvgPool2d：padding=1（填充 0 计入平均，count_include_pad）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [3], [1, 3, 3]) }),
    pool: makeNode('AvgPool2d', {
      kernel_size: num('i64', [2], [2, 2]),
      stride: num('i64', [2], [2, 2]),
      padding: num('i64', [2], [1, 1]),
    }),
    out: makeNode('Output', { shape: num('i64', [3], [1, 2, 2]) }),
  }, [['input', 'pool'], ['pool', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([1,2,3,4,5,6,7,8,9]) }, probes: '*' });
  // 窗口（padded 行 0-1/2-3 × 列 0-1/2-3）：[0,0,0,1]/4, [0,0,2,3]/4, [0,4,0,7]/4, [5,6,8,9]/4
  expectOutput(res.records, 'pool', iv([0.25, 1.25, 2.75, 7]));
});

test('SumPool2d：与 AvgPool 同窗不求平均（手算 [1,5,5,12]）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: num('i64', [3], [1, 3, 3]) }),
    pool: makeNode('SumPool2d', {
      kernel_size: num('i64', [2], [2, 2]),
      stride: num('i64', [2], [2, 2]),
      padding: num('i64', [2], [1, 1]),
    }),
    out: makeNode('Output', { shape: num('i64', [3], [1, 2, 2]) }),
  }, [['input', 'pool'], ['pool', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([1,2,3,4,5,6,7,8,9]) }, probes: '*' });
  expectOutput(res.records, 'pool', iv([1, 5, 11, 28]));
});

test('LIF：单步分段恒定电流精确解（输入项 R·x·(1−a)）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    lif: makeNode('LIF', {
      tau: fArr([1], [2]), r: fArr([1], [2]), v_leak: fArr([1], [1]),
      v_threshold: fArr([1], [3]), v_reset: fArr([1], [0]),
    }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'lif'], ['lif', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.5, steps: 1, inputs: { input: iv([1]) }, probes: '*' });
  // 手算：a = exp(−0.5/2) = 0.77880079（f32），1−a = −expm1(−0.25) = 0.22119921（f32）
  // v = v_leak + (v0−v_leak)·a + R·x·(1−a) = 1 + (1−1)·a + 2·1·0.22119921 = 1.4423984
  // 1.4423984 > 3 不成立 → 不发放
  const a = f32(Math.exp(-0.25));
  const om = f32(-Math.expm1(-0.25));
  expectOutput(res.records, 'lif', iv([0]));
  expectV(res.records, 'lif', iv([f32(1 + (1 - 1) * a + 2 * 1 * om)]));
});

test('LIF：强输入发放并硬复位（v 记录复位后的值）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    lif: makeNode('LIF', {
      tau: fArr([1], [2]), r: fArr([1], [2]), v_leak: fArr([1], [1]),
      v_threshold: fArr([1], [3]), v_reset: fArr([1], [0]),
    }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'lif'], ['lif', 'out']]);
  const c = f32(Math.exp(-0.25));
  const res = runSimulation(doc(graph), { dt: 0.5, steps: 2, inputs: { input: iv([5, 5]) }, probes: '*' });
  // 手算（a = exp(−0.25) 的 f32 = 0.77880079，1−a 的 f32 = 0.22119921）：
  // t0: v = 1 + (1−1)·a + 2·5·(1−a) = 1 + 2.2119921 = 3.2119921 > 3 → 发放，v ← 0
  // t1: v = 1 + (0−1)·a + 2·5·(1−a) = 1 − 0.7788008 + 2.2119921 = 2.4331914 ≤ 3 → 不发放
  const a = f32(Math.exp(-0.25));
  const om = f32(-Math.expm1(-0.25));
  expectOutput(res.records, 'lif', iv([1, 0]));
  expectV(res.records, 'lif', iv([0, f32(1 + (0 - 1) * a + 2 * 5 * om)]));
});

test('LI：两步漏电积分（手算）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    li: makeNode('LI', { tau: fArr([1], [2]), r: fArr([1], [2]), v_leak: fArr([1], [1]) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'li'], ['li', 'out']]);
  const c = f32(Math.exp(-0.25));
  const res = runSimulation(doc(graph), { dt: 0.5, steps: 2, inputs: { input: iv([1, 0]) }, probes: '*' });
  // 手算：t0: v = 1 + (1−1)·a + 2·1·(1−a) = 1.4423984；
  //       t1: v = 1 + (v0−1)·a + 2·0·(1−a) = 1 + 0.4423984·0.7788008 = 1.3445465
  const a = f32(Math.exp(-0.25));
  const om = f32(-Math.expm1(-0.25));
  const v0 = f32(1 + (1 - 1) * a + 2 * 1 * om);
  expectV(res.records, 'li', iv([v0, f32(1 + (v0 - 1) * a + 2 * 0 * om)]));
});

test('IF：Δv=r·x·dt 精确累加，v==thr 不发放、v>thr 才发放并复位', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    ifn: makeNode('IF', { r: fArr([1], [16]), v_threshold: fArr([1], [2]), v_reset: fArr([1], [0]) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'ifn'], ['ifn', 'out']]);
  // 手算：dt=0.125=2^-3 是精确 f32；Δv = r·x·dt = 16·1·0.125 = 2.0（全 2 的幂，零舍入）
  // v 序列：2.0(==thr 不发放), 4.0(>thr 发放→0), 2.0, 4.0(→0), 2.0
  const res = runSimulation(doc(graph), { dt: 0.125, steps: 5, inputs: { input: iv([1, 1, 1, 1, 1]) }, probes: '*' });
  expectOutput(res.records, 'ifn', iv([0, 1, 0, 1, 0]));
  expectV(res.records, 'ifn', iv([2, 0, 2, 0, 2]));
});

test('I：无时间常数，步内精确积分 v←v+R·x·dt', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    integ: makeNode('I', { r: fArr([1], [4]) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'integ'], ['integ', 'out']]);
  // 手算：dt=0.125（精确 f32）；Δv = 4·2·0.125 = 1.0；4·0·0.125 = 0；4·1·0.125 = 0.5
  const res = runSimulation(doc(graph), { dt: 0.125, steps: 3, inputs: { input: iv([2, 0, 1]) }, probes: '*' });
  expectV(res.records, 'integ', iv([1, 1, 1.5]));
});

test('CubaLIF：两步（突触与膜双指数，手算）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    cuba: makeNode('CubaLIF', {
      tau_syn: fArr([1], [4]), tau_mem: fArr([1], [2]), r: fArr([1], [2]),
      v_leak: fArr([1], [0]), v_threshold: fArr([1], [10]),
      v_reset: fArr([1], [0]), w_in: fArr([1], [1]),
    }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'cuba'], ['cuba', 'out']]);
  // 手算（a_syn=f32(e^-0.125)=0.88249686，1−a_syn=f32(0.11750310)；
  //       a_mem=f32(e^-0.25)=0.77880079，1−a_mem=f32(0.22119921)）：
  // t0: i = 0·a_syn + 1·1·(1−a_syn) = 0.1175031；v = 0 + 0·a_mem + 2·i·(1−a_mem) = 0.0519828
  // t1: i = i0·a_syn + 1·(1−a_syn) = 0.2211950；v = 0 + v0·a_mem + 2·i1·(1−a_mem) = 0.1383338
  const aSyn = f32(Math.exp(-0.125));
  const aMem = f32(Math.exp(-0.25));
  const omSyn = f32(-Math.expm1(-0.125));
  const omMem = f32(-Math.expm1(-0.25));
  const i0 = f32(0 * aSyn + 1 * 1 * omSyn);
  const v0 = f32(0 + (0 - 0) * aMem + 2 * i0 * omMem);
  const i1 = f32(i0 * aSyn + 1 * 1 * omSyn);
  const v1 = f32(0 + (v0 - 0) * aMem + 2 * i1 * omMem);
  const res = runSimulation(doc(graph), { dt: 0.5, steps: 2, inputs: { input: iv([1, 1]) }, probes: '*' });
  expectOutput(res.records, 'cuba', iv([0, 0]));
  expectV(res.records, 'cuba', iv([v0, v1]));
});

test('CubaLI：突触电流+膜积分（w_in=2，v_leak=0.5 手算）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    cuba: makeNode('CubaLI', {
      tau_syn: fArr([1], [4]), tau_mem: fArr([1], [2]), r: fArr([1], [2]),
      v_leak: fArr([1], [0.5]), w_in: fArr([1], [2]),
    }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'cuba'], ['cuba', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.5, steps: 1, inputs: { input: iv([1]) }, probes: '*' });
  // 手算：i = 0·a_syn + 2·1·(1−a_syn) = 0.2350062；
  //       v = 0.5 + (0.5−0.5)·a_mem + 2·i·(1−a_mem) = 0.5 + 0.1039656 = 0.6039656
  const omSyn = f32(-Math.expm1(-0.125));
  const omMem = f32(-Math.expm1(-0.25));
  const i0 = f32(0 * f32(Math.exp(-0.125)) + 2 * 1 * omSyn);
  const v0 = f32(0.5 + (0.5 - 0.5) * f32(Math.exp(-0.25)) + 2 * i0 * omMem);
  expectOutput(res.records, 'cuba', iv([v0]));
  expectV(res.records, 'cuba', iv([v0]));
});

test('Input/Output 恒等：out 逐位等于输入切片；未提供的 Input 按全 0', () => {
  const graph = graphOf({
    inA: makeNode('Input', { shape: iShape(2) }),
    inB: makeNode('Input', { shape: iShape(1) }),
    outA: makeNode('Output', { shape: iShape(2) }),
    outB: makeNode('Output', { shape: iShape(1) }),
  }, [['inA', 'outA'], ['inB', 'outB']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 3, inputs: { inA: iv([1, 2, 3, 4, 5, 6]) } });
  expectOutput(res.records, 'outA', iv([1, 2, 3, 4, 5, 6]));
  expectOutput(res.records, 'outB', iv([0, 0, 0]));
});

test('NIRGraph 子图递归：外部输入进子图 Input，子图 Output 引出（点号限定名）', () => {
  const blk = graphOf({
    sin: makeNode('Input', { shape: iShape(1) }),
    slin: makeNode('Linear', { weight: fArr([1, 1], [2]) }),
    sout: makeNode('Output', { shape: iShape(1) }),
  }, [['sin', 'slin'], ['slin', 'sout']]);
  const graph = graphOf({
    in: makeNode('Input', { shape: iShape(1) }),
    blk,
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['in', 'blk'], ['blk', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { in: iv([3]) }, probes: '*' });
  expectOutput(res.records, 'out', iv([6]));
  assert.ok(res.records['blk.sin'] && res.records['blk.slin'] && res.records['blk.sout'],
    '子图内部节点应出现在 records（probes=*）');
  expectOutput(res.records, 'blk.sout', iv([6]));
});

test('compileGraph 的 path 选项：只编译子图，名字不带前缀', () => {
  const blk = graphOf({
    sin: makeNode('Input', { shape: iShape(1) }),
    slin: makeNode('Linear', { weight: fArr([1, 1], [2]) }),
    sout: makeNode('Output', { shape: iShape(1) }),
  }, [['sin', 'slin'], ['slin', 'sout']]);
  const graph = graphOf({
    in: makeNode('Input', { shape: iShape(1) }),
    blk,
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['in', 'blk'], ['blk', 'out']]);
  const compiled = compileGraph(doc(graph), { path: ['blk'] });
  assert.deepEqual(compiled.order, ['sin', 'slin', 'sout']);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { sin: iv([3]) }, path: ['blk'] });
  expectOutput(res.records, 'sout', iv([6]));
});

// ---------------------------------------------------------------------------
// 组合语义
// ---------------------------------------------------------------------------

test('多输入求和：两条 Linear 汇入同一 LI', () => {
  const graph = graphOf({
    inA: makeNode('Input', { shape: iShape(1) }),
    inB: makeNode('Input', { shape: iShape(1) }),
    l1: makeNode('Linear', { weight: fArr([1, 1], [1]) }),
    l2: makeNode('Linear', { weight: fArr([1, 1], [10]) }),
    li: makeNode('LI', { tau: fArr([1], [1]), r: fArr([1], [1]), v_leak: fArr([1], [0]) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['inA', 'l1'], ['inB', 'l2'], ['l1', 'li'], ['l2', 'li'], ['li', 'out']]);
  const res = runSimulation(doc(graph), { dt: 1, steps: 1, inputs: { inA: iv([1]), inB: iv([2]) }, probes: '*' });
  // 手算：输入和 = 1 + 10·2 = 21；v = 0 + 0·a + 1·21·(1−a) = 21·0.63212055 = 13.2745314
  const om = f32(-Math.expm1(-1));
  expectOutput(res.records, 'li', iv([f32(0 + 0 * f32(Math.exp(-1)) + 1 * 21 * om)]));
});

test('回边一步延迟：LI↔Linear 环，第 t 步读到的是 t−1 步的源输出', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    li1: makeNode('LI', { tau: fArr([1], [1]), r: fArr([1], [1]), v_leak: fArr([1], [0]) }),
    lin1: makeNode('Linear', { weight: fArr([1, 1], [1]) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'li1'], ['li1', 'lin1'], ['lin1', 'li1'], ['li1', 'out']]);
  // 手算：a = exp(−1) 的 f32 = 0.36787945，1−a = −expm1(−1) 的 f32 = 0.63212055
  // t0: xin = 1 + lin(前一步 0) = 1 → v0 = 0 + 0·a + 1·1·(1−a) = 0.63212055；lin = v0
  // t1: xin = 1 + lin(t0) = 1.63212055 → v1 = v0·a + xin·(1−a)（读上一步源输出：一步延迟）
  // t2: xin = 1 + lin(t1) = 1 + v1 → v2 = v1·a + xin·(1−a)
  const a = f32(Math.exp(-1));
  const om = f32(-Math.expm1(-1));
  // 引擎的输入和缓冲是 float32：xin(t) = f32(1 + lin(t−1))，手算按同一舍入链
  const x0 = f32(1 + 0);
  const v0 = f32(0 + 0 * a + 1 * x0 * om);
  const x1 = f32(1 + v0);
  const v1 = f32(0 + v0 * a + 1 * x1 * om);
  const x2 = f32(1 + v1);
  const v2 = f32(0 + v1 * a + 1 * x2 * om);
  const res = runSimulation(doc(graph), { dt: 1, steps: 3, inputs: { input: iv([1, 1, 1]) }, probes: '*' });
  expectV(res.records, 'li1', iv([v0, v1, v2]));
  expectOutput(res.records, 'lin1', iv([v0, v1, v2]));
});

test('子图内部 Input 同时收内部边时与外部输入求和', () => {
  const blk = graphOf({
    sin: makeNode('Input', { shape: iShape(1) }),
    sadd: makeNode('Linear', { weight: fArr([1, 1], [1]) }),
    slin: makeNode('Linear', { weight: fArr([1, 1], [1]) }),
    sout: makeNode('Output', { shape: iShape(1) }),
  }, [['sin', 'sadd'], ['sadd', 'sin'], ['sin', 'slin'], ['slin', 'sout']]);
  // 外部 5 经 blk 进 sin；sin 还有内部入边 sadd→sin（环 sin→sadd→sin）
  const graph = graphOf({
    in: makeNode('Input', { shape: iShape(1) }),
    blk,
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['in', 'blk'], ['blk', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { in: iv([5]) }, probes: '*' });
  // t0: sadd 读上一步 sin = 0 → sin 输入 = 5(外部) + 0(内部) = 5 → slin=5 → sout=5
  expectOutput(res.records, 'out', iv([5]));
  expectOutput(res.records, 'blk.sin', iv([5]));
  expectOutput(res.records, 'blk.sadd', iv([0]));
});

test('确定性：同一模型同一输入两次运行逐位相同（泊松驱动）', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(4) }),
    lif: makeNode('LIF', {
      tau: fArr([4], [0.02, 0.03, 0.04, 0.05]), r: fArr([4], [1, 1, 1, 1]),
      v_leak: fArr([4], [0, 0, 0, 0]), v_threshold: fArr([4], [2, 2, 2, 2]),
      v_reset: fArr([4], [0, 0, 0, 0]),
    }),
    out: makeNode('Output', { shape: iShape(4) }),
  }, [['input', 'lif'], ['lif', 'out']]);
  const inputs = { input: poisson({ steps: 60, n: 4, rate: 0.4, seed: 99 }) };
  const a = runSimulation(doc(graph), { dt: 0.001, steps: 60, inputs, probes: '*' });
  const b = runSimulation(doc(graph), { dt: 0.001, steps: 60, inputs, probes: '*' });
  assert.deepEqual(a, b, '两次运行的 records 必须深度相等（含 TypedArray 逐位）');
});

test('Output 声明形状与实际不一致时按实际流入形状记录', () => {
  const graph = graphOf({
    input: makeNode('Input', { shape: iShape(3) }),
    out: makeNode('Output', { shape: iShape(5) }), // 声明 5，实际流入 3
  }, [['input', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 1, inputs: { input: iv([7, 8, 9]) } });
  assert.deepEqual(res.records.out.shape, [3]);
  expectOutput(res.records, 'out', iv([7, 8, 9]));
});

// ---------------------------------------------------------------------------
// 报错路径（每个报错类配一个"正确输入不报错"的对照）
// ---------------------------------------------------------------------------

const okGraph = () => graphOf({
  input: makeNode('Input', { shape: iShape(3) }),
  lin: makeNode('Linear', { weight: fArr([2, 3], [1, 0, 2, 0, 1, 1]) }),
  out: makeNode('Output', { shape: iShape(2) }),
}, [['input', 'lin'], ['lin', 'out']]);

function assertSimError(fn, code, label) {
  try {
    fn();
  } catch (e) {
    assert.ok(e instanceof SimError, `${label}: 应抛 SimError，得到 ${e.constructor.name}: ${e.message}`);
    assert.equal(e.code, code, `${label}: 错误码应为 ${code}，得到 ${e.code}`);
    return;
  }
  assert.fail(`${label}: 应抛 SimError(${code})，但没有抛错`);
}

test('未知节点类型 → unsupported-type；对照：换成认识的类型不报错', () => {
  const bad = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    weird: makeNode('Foo', { bar: fArr([1], [1]) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'weird'], ['weird', 'out']]);
  assertSimError(() => compileGraph(doc(bad)), 'unsupported-type', '未知类型');
  const good = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    sc: makeNode('Scale', { scale: fArr([1], [1]) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'sc'], ['sc', 'out']]);
  compileGraph(doc(good)); // 不抛
});

test('输入长度不匹配 → bad-input；对照：长度正确不报错', () => {
  const bad = graphOf({
    input: makeNode('Input', { shape: iShape(3) }),
    out: makeNode('Output', { shape: iShape(3) }),
  }, [['input', 'out']]);
  assertSimError(
    () => runSimulation(doc(bad), { dt: 0.001, steps: 2, inputs: { input: iv([1, 2]) } }),
    'bad-input', '输入太短');
  runSimulation(doc(bad), { dt: 0.001, steps: 2, inputs: { input: iv([1, 2, 3, 4, 5, 6]) } }); // 对照
});

test('probes 里出现未知名字 → bad-input；对照：合法 probes 不报错', () => {
  const g = okGraph();
  assertSimError(
    () => runSimulation(doc(g), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3]) }, probes: ['nope'] }),
    'bad-input', '未知 probes');
  const res = runSimulation(doc(g), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3]) }, probes: ['lin', 'out'] });
  assert.deepEqual(Object.keys(res.records), ['lin', 'out']);
});

test('dt 非法（0 / 负数 / NaN）→ bad-input；对照：正 dt 不报错', () => {
  const g = okGraph();
  for (const dt of [0, -0.1, Number.NaN]) {
    assertSimError(() => runSimulation(doc(g), { dt, steps: 1, inputs: { input: iv([1, 2, 3]) } }),
      'bad-input', `dt=${dt}`);
  }
  runSimulation(doc(g), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3]) } }); // 对照
});

test('steps 非法（0 / 1.5）→ bad-input；对照：steps=1 不报错', () => {
  const g = okGraph();
  for (const steps of [0, 1.5]) {
    assertSimError(() => runSimulation(doc(g), { dt: 0.001, steps, inputs: { input: iv([1, 2, 3]) } }),
      'bad-input', `steps=${steps}`);
  }
  runSimulation(doc(g), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3]) } }); // 对照
});

test('inputs 里出现非 Input 的名字 → bad-input；对照：正确键名不报错', () => {
  const g = okGraph();
  assertSimError(
    () => runSimulation(doc(g), { dt: 0.001, steps: 1, inputs: { lin: iv([1, 2, 3]) } }),
    'bad-input', '未知 inputs 键');
  runSimulation(doc(g), { dt: 0.001, steps: 1, inputs: { input: iv([1, 2, 3]) } }); // 对照
});

test('边形状对不上（Linear 期望 3 输入实收 4）→ shape-mismatch；对照：一致不报错', () => {
  const bad = graphOf({
    input: makeNode('Input', { shape: iShape(4) }),
    lin: makeNode('Linear', { weight: fArr([2, 3], [1, 0, 2, 0, 1, 1]) }),
    out: makeNode('Output', { shape: iShape(2) }),
  }, [['input', 'lin'], ['lin', 'out']]);
  assertSimError(() => compileGraph(doc(bad)), 'shape-mismatch', '形状不匹配');
  compileGraph(doc(okGraph())); // 对照
});

test('节点缺必需参数（Linear 无 weight）→ bad-params；对照：补上不报错', () => {
  const bad = graphOf({
    input: makeNode('Input', { shape: iShape(3) }),
    lin: makeNode('Linear', {}),
    out: makeNode('Output', { shape: iShape(2) }),
  }, [['input', 'lin'], ['lin', 'out']]);
  assertSimError(() => compileGraph(doc(bad)), 'bad-params', '缺 weight');
  compileGraph(doc(okGraph())); // 对照
});

test('空图 → no-order；对照：非空图不报错', () => {
  assertSimError(() => compileGraph(doc(graphOf({}, []))), 'no-order', '空图');
  compileGraph(doc(okGraph())); // 对照
});

test('边引用不存在的节点 → bad-params；对照：边完整不报错', () => {
  const bad = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'ghost'], ['ghost', 'out']]);
  assertSimError(() => compileGraph(doc(bad)), 'bad-params', '悬挂边');
  compileGraph(doc(graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'out']])));
});

// ---------------------------------------------------------------------------
// 刺激生成器
// ---------------------------------------------------------------------------

test('constant：全为 value；非法 steps 报 bad-input', () => {
  const a = constant({ steps: 4, n: 2, value: 0.25 });
  assert.equal(a.length, 8);
  for (const v of a) assert.equal(v, 0.25);
  assertSimError(() => constant({ steps: 0, n: 2, value: 1 }), 'bad-input', 'steps=0');
  assert.ok(constant({ steps: 1, n: 1, value: 1 }).length === 1); // 对照
});

test('periodic：every/phase 精确（每 3 步第 1 相给 5）', () => {
  const a = periodic({ steps: 7, n: 2, every: 3, value: 5, phase: 1 });
  const want = [0,0, 5,5, 0,0, 0,0, 5,5, 0,0, 0,0];
  assert.equal(a.length, want.length);
  for (let i = 0; i < want.length; i += 1) assert.equal(a[i], want[i], `#${i}`);
  assertSimError(() => periodic({ steps: 3, n: 1, every: 0, value: 1 }), 'bad-input', 'every=0');
  assert.ok(periodic({ steps: 3, n: 1, every: 1, value: 1 }).length === 3); // 对照
});

test('poisson：同种子逐位确定，不同种子不同；rate·dt≥1 全 1、rate 0 全 0', () => {
  const a = poisson({ steps: 50, n: 3, rate: 0.3, seed: 20261130 });
  const b = poisson({ steps: 50, n: 3, rate: 0.3, seed: 20261130 });
  const c = poisson({ steps: 50, n: 3, rate: 0.3, seed: 1 });
  assert.deepEqual(a, b);
  assert.ok(!a.every((v, i) => v === c[i]), '不同种子应产生不同序列');
  assert.ok(a.some((v) => v === 1) && a.some((v) => v === 0), '中等速率应 0/1 混合');
  for (const v of poisson({ steps: 5, n: 2, rate: 2, dt: 1, seed: 7 })) assert.equal(v, 1);
  for (const v of poisson({ steps: 5, n: 2, rate: 0, seed: 7 })) assert.equal(v, 0);
  assertSimError(() => poisson({ steps: 2, n: 1, rate: -1, seed: 1 }), 'bad-input', 'rate<0');
  assert.ok(poisson({ steps: 2, n: 1, rate: 0.5, seed: 1 }).length === 2); // 对照
});

test('rate：每步按 rates[i] 独立伯努利；rate 1 全 1、0 全 0；同种子逐位相同', () => {
  const rates = [1, 0, 0.5];
  const a = rate({ steps: 20, n: 3, rates, seed: 42 });
  const b = rate({ steps: 20, n: 3, rates, seed: 42 });
  assert.deepEqual(a, b);
  for (let t = 0; t < 20; t += 1) {
    assert.equal(a[t * 3 + 0], 1, 'rate=1 通道必须全 1');
    assert.equal(a[t * 3 + 1], 0, 'rate=0 通道必须全 0');
  }
  assert.ok(Array.from(a).some((v, i) => i % 3 === 2 && v === 0) && Array.from(a).some((v, i) => i % 3 === 2 && v === 1));
  assertSimError(() => rate({ steps: 2, n: 2, rates: [1], seed: 1 }), 'bad-input', 'rates 长度不符');
  assert.ok(rate({ steps: 2, n: 2, rates: [0.5, 0.5], seed: 1 }).length === 4); // 对照
});

test('mulberry32：同种子序列确定且在 [0,1)', () => {
  const a = mulberry32(7);
  const b = mulberry32(7);
  for (let i = 0; i < 10; i += 1) {
    const x = a();
    assert.equal(x, b());
    assert.ok(x >= 0 && x < 1);
  }
});

// ---------------------------------------------------------------------------
// NIRData 往返
// ---------------------------------------------------------------------------

test('NIRData 往返：encode → parse 同构（含嵌套子图与 v 观测量）', async () => {
  const backend = await getBackend();
  const blk = graphOf({
    sin: makeNode('Input', { shape: iShape(1) }),
    slif: makeNode('LIF', {
      tau: fArr([1], [1]), r: fArr([1], [1]), v_leak: fArr([1], [0]),
      v_threshold: fArr([1], [0.5]), v_reset: fArr([1], [0]),
    }),
    sout: makeNode('Output', { shape: iShape(1) }),
  }, [['sin', 'slif'], ['slif', 'sout']]);
  const graph = graphOf({
    in: makeNode('Input', { shape: iShape(1) }),
    blk,
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['in', 'blk'], ['blk', 'out']]);
  const res = runSimulation(doc(graph), { dt: 0.001, steps: 6, inputs: { in: iv([1,1,1,1,1,1]) }, probes: '*' });
  const bytes = await encodeNirData(backend, res.records, { dt: 0.001, graph });
  const parsed = await parseNirData(backend, bytes);
  assert.equal(parsed.type, 'NIRGraphData');
  // 层级：根有 in/out 与子图 blk；blk 里只有 sout（sin 是 Input 也应有记录）
  assert.ok(parsed.nodes.in && parsed.nodes.out && parsed.nodes.blk);
  assert.equal(parsed.nodes.blk.type, 'NIRGraphData');
  assert.ok(parsed.nodes.blk.nodes.sin && parsed.nodes.blk.nodes.slif && parsed.nodes.blk.nodes.sout);
  // 数值逐位一致，形状 (1, steps, N)，dt 相等
  const obs = parsed.nodes.blk.nodes.slif;
  assert.equal(obs.type, 'NIRNodeData');
  const tg = obs.observables.output;
  assert.equal(tg.type, 'TimeGriddedData');
  assert.deepEqual(tg.shape, [1, 6, 1]);
  assert.equal(tg.dt, 0.001);
  assert.deepEqual(Array.from(tg.data), Array.from(res.records['blk.slif'].output));
  const tv = obs.observables.v;
  assert.deepEqual(Array.from(tv.data), Array.from(res.records['blk.slif'].v));
});

test('NIRData：非 NIRData 的 HDF5（如 .nir 文件）解析 → bad-input；对照：真 NIRData 可解析', async () => {
  const backend = await getBackend();
  const g = graphOf({
    input: makeNode('Input', { shape: iShape(1) }),
    out: makeNode('Output', { shape: iShape(1) }),
  }, [['input', 'out']]);
  const res = runSimulation(doc(g), { dt: 0.001, steps: 2, inputs: { input: iv([1, 2]) }, probes: ['out'] });
  const goodBytes = await encodeNirData(backend, res.records, { dt: 0.001, graph: g });
  // 用 writeNir 造一个"是 HDF5 但不是 NIRData"的文件
  const { writeNir } = await import('../../src/core/nir/write.js');
  const nirBytes = await writeNir(doc(g), backend);
  await assert.rejects(() => parseNirData(backend, nirBytes),
    (e) => e instanceof SimError && e.code === 'bad-input');
  const parsed = await parseNirData(backend, goodBytes); // 对照
  assert.equal(parsed.type, 'NIRGraphData');
});

// ---------------------------------------------------------------------------
// 对拍输出落盘 + 阴性对照（模型与输入文件存在时执行）
// ---------------------------------------------------------------------------

const MODELS_DIR = new URL('../../test/output/sim/', import.meta.url);
const MODELS = ['sample_chain', 'cuba_conv', 'all_types_sim', 'recurrent', 'nonsquare_conv'];

const mutantCache = new Map();

/** 把 engine.js 源码文本级改错后动态 import（阴性对照必须真的把 bug 造回去） */
async function loadMutatedEngine(kind) {
  if (mutantCache.has(kind)) return mutantCache.get(kind);
  const engineUrl = new URL('../../src/core/sim/engine.js', import.meta.url);
  const opUrl = new URL('../../src/core/nir/operatorTable.js', import.meta.url);
  let src = await readFile(fileURLToPath(engineUrl), 'utf8');
  const anchor = "from '../nir/operatorTable.js'";
  assert.ok(src.split(anchor).length - 1 === 1, 'engine.js 的 import 锚点变了，阴性对照需要更新');
  src = src.replace(anchor, `from '${opUrl.href}'`);
  const patches = {
    ge: [
      ['return v > thr; /* SPIKE-CMP', 'return v >= thr; /* SPIKE-CMP', 1],
      ['xin[i] > thr[i] ? 1 : 0; /* THR-CMP', 'xin[i] >= thr[i] ? 1 : 0; /* THR-CMP', 1],
    ],
    resetsub: [
      ['vArr[i] = vReset[i]; /* SPIKE-RESET', 'vArr[i] = vArr[i] - vThr[i]; /* SPIKE-RESET', 1],
    ],
    // 把输入项退回"R·x 当每步电荷"的错误语义：删掉全部 (1−a) 输入系数与 I/IF 的 ·dt
    'input-unscaled': [
      ['* inpM[i]', '', 4],
      ['* inpS[i]', '', 2],
      ['* dtSim', '', 2],
    ],
  };
  for (const [from, to, want] of patches[kind]) {
    const got = src.split(from).length - 1;
    assert.ok(got === want, `变异锚点数量不符：${JSON.stringify(from)} 期望 ${want} 实得 ${got}`);
    src = src.split(from).join(to);
  }
  const outUrl = new URL(`../../test/output/sim/_mutated_engine_${kind}.mjs`, import.meta.url);
  await writeFile(fileURLToPath(outUrl), src, 'utf8');
  const mod = import(outUrl.href);
  mutantCache.set(kind, mod);
  return mod;
}

/** 把 records 序列化成 json+bin（offset 以元素计） */
function serializeRecords(order, records) {
  const parts = [];
  const specs = {};
  let total = 0;
  for (const name of order) {
    const rec = records[name];
    if (!rec) continue;
    const spec = { shape: rec.shape };
    spec.output = { offset: total, count: rec.output.length };
    parts.push(rec.output);
    total += rec.output.length;
    if (rec.v) {
      spec.v = { offset: total, count: rec.v.length };
      parts.push(rec.v);
      total += rec.v.length;
    }
    specs[name] = spec;
  }
  const bin = new F32(total);
  let at = 0;
  for (const p of parts) {
    bin.set(p, at);
    at += p.length;
  }
  return { specs, bin };
}

async function writeJsArtifacts(model, tag, order, records, dt, steps) {
  const { specs, bin } = serializeRecords(order, records);
  const base = `${model}${tag}`;
  const meta = { model, tag, dt, steps, order, bin: `${base}.js.bin`, records: specs };
  writeOutputAtomic(new URL(`${base}.js.json`, MODELS_DIR).pathname, new TextEncoder().encode(JSON.stringify(meta)));
  writeOutputAtomic(new URL(`${base}.js.bin`, MODELS_DIR).pathname, new Uint8Array(bin.buffer, 0, bin.length * 4));
}

test('对拍输出：五个模型的 JS 引擎输出落盘（含 NIRData 与三个阴性对照）', async (t) => {
  const modelPath = (m) => new URL(`${m}.nir`, MODELS_DIR).pathname;
  const inputPath = (m) => new URL(`${m}.input.json`, MODELS_DIR).pathname;
  if (!existsSync(modelPath('sample_chain')) || !existsSync(inputPath('sample_chain'))) {
    t.skip('模型或输入文件不存在（先跑 gen_sim_models.py 与 run_sim_cross_checks.py 的输入生成）');
    return;
  }
  const backend = await getBackend();
  await mkdir(MODELS_DIR, { recursive: true });

  for (const model of MODELS) {
    const bytes = new Uint8Array(await readFile(modelPath(model)));
    const docNir = await readNir(bytes, backend);
    const meta = JSON.parse(await readFile(inputPath(model), 'utf8'));
    // 拷进对齐的缓冲再当 float32 读（readFile 的 Buffer 可能带非对齐偏移）
    const binBytes = new Uint8Array(await readFile(new URL(meta.bin, MODELS_DIR).pathname));
    const raw = new F32(binBytes.buffer, 0, binBytes.byteLength / 4);
    const inputs = {};
    for (const [name, spec] of Object.entries(meta.inputs)) {
      inputs[name] = raw.slice(spec.offset, spec.offset + spec.count);
    }
    const opts = { dt: meta.dt, steps: meta.steps, inputs, probes: '*' };

    // 正常运行 + 落盘 + NIRData
    const res = runSimulation(docNir, opts);
    const compiled = compileGraph(docNir, {});
    await writeJsArtifacts(model, '', compiled.order, res.records, meta.dt, meta.steps);
    const dataBytes = await encodeNirData(backend, res.records, { dt: meta.dt, graph: docNir.graph });
    writeOutputAtomic(new URL(`${model}.jsdata.h5`, MODELS_DIR).pathname, dataBytes);

    // 阴性对照 1：dt 两倍
    const mutDt = runSimulation(docNir, { ...opts, dt: meta.dt * 2 });
    await writeJsArtifacts(model, '.mut-dt2', compiled.order, mutDt.records, meta.dt * 2, meta.steps);

    // 阴性对照 2/3/4：语义变异引擎（复位改减阈值 / 严格大于改大于等于 / 输入项退回电荷语义）
    for (const kind of ['resetsub', 'ge', 'input-unscaled']) {
      const mod = await loadMutatedEngine(kind);
      const mut = mod.runSimulation(docNir, opts);
      await writeJsArtifacts(model, `.mut-${kind}`, compiled.order, mut.records, meta.dt, meta.steps);
    }
  }
});
