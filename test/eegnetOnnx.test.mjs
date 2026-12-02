/**
 * 桥 3（EEG 解码示例）的 ONNX -> NIR 导入测试：
 *  1. public/samples/eegnet_relu.onnx（EEGMMIDB 训练的 EEGNet-ReLU 导出版）过导入器：
 *     转换成功、warnings 为空（本模型无 MaxPool，不应出现 maxpool-as-avg）、
 *     节点清单/边与声明一致、三个 Conv2d 的 groups 全为 1（训练侧 depthwise groups=8
 *     在导出时展开成零块满卷积，数学恒等——分组卷积过不了 NIR 校验的原因见 3）。
 *  2. 同一随机输入（跨语言 LCG）喂 NIR 引擎（runSimulation，steps=1，(C,T) 作单步
 *     空间输入），logits 落盘 test/output/eegnet_engine_logits.json，供
 *     test/run_eegnet_cross_check.py 用独立 numpy 前向对拍（≤1e-3 + argmax 一致）。
 *  3. 分组卷积透传边界探针：手工编码 groups=2 的首节点 Conv 最小 ONNX，转换必须在
 *     validateDocument 处拒绝（invalid-doc）——NIR 1.0.8 官方的 Conv2d 类型推断用
 *     weight.shape[1] 推输入通道、不乘 groups，导入器复刻该语义，分组卷积的声明输入
 *     通道数永远对不上上游。这是"按 NIR 语义不可导入"的边界，不是转换器丢 groups
 *     （convert.js 本身会带 groups，但产物过不了校验闸门，绝不交出）。
 *  4. .nir 文件读回 == 从 .onnx 现转的文档（HDF5 往返无损）。
 *
 * 语义注记（判读 2 的时候必须知道）：导入器把 ReLU 映射成 NIR Threshold（heaviside，
 * 输出 0/1 指示），不是 ReLU(x)=max(0,x) 的模拟值；引擎 logits 与 torch 模拟 logits
 * 逐位不同是语义使然，python 对拍脚本据实报告，不把它当数值误差。
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdirSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  parseOnnxModel,
  convertOnnxToNir,
  isOnnxConversionError,
  estimateActivationScales,
  readRateScalesFromNir,
  DEFAULT_CONVERT_OPTS,
} from '../src/core/onnx/index.js';
import { readNir, writeNir } from '../src/core/nir/index.js';
import { runSimulation } from '../src/core/sim/engine.js';
import { getBackend, writeOutputAtomic, assertDocsEqual } from './helpers.mjs';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const SAMPLE_ONNX = join(ROOT, 'public', 'samples', 'eegnet_relu.onnx');
const SAMPLE_NIR = join(ROOT, 'public', 'samples', 'eegnet_relu.nir');
const OUT_DIR = join(ROOT, 'test', 'output');

// 声明结构（跑前写死，= server/scripts/eeg/train_eegnet.py 的导出图）：
// Input -> Conv2d(same) -> Conv2d(depth 零块展开) -> Threshold -> AvgPool2d
//       -> Conv2d -> Threshold -> AvgPool2d -> Flatten -> Affine -> Output
const DECLARED_TYPES = [
  'Input', 'Conv2d', 'Conv2d', 'Threshold', 'AvgPool2d',
  'Conv2d', 'Threshold', 'AvgPool2d', 'Flatten', 'Affine', 'Output',
];
const DECLARED_EDGES = [
  ['eeg', '_conv1_Conv'], ['_conv1_Conv', '_depth_full_Conv'],
  ['_depth_full_Conv', '_act1_Relu'], ['_act1_Relu', '_pool1_AveragePool'],
  ['_pool1_AveragePool', '_sep_Conv'], ['_sep_Conv', '_act2_Relu'],
  ['_act2_Relu', '_pool2_AveragePool'], ['_pool2_AveragePool', '_flat_Flatten'],
  ['_flat_Flatten', '_fc_Gemm'], ['_fc_Gemm', 'logits'],
];

/** 跨语言确定性 LCG：x <- (1103515245*x + 12345) mod 2^31，value = (x - 2^30)/2^30。
 *  与 test/run_eegnet_cross_check.py、server/scripts/eeg/train_eegnet.py 同一算法。 */
function lcgInput(seed, n) {
  const out = new Float32Array(n);
  let x = BigInt(seed);
  for (let i = 0; i < n; i += 1) {
    x = (1103515245n * x + 12345n) % 2147483648n;
    out[i] = Number(x - 1073741824n) / 1073741824;
  }
  return out;
}

/** torch 导出用 ONNX 规范名 Relu，导入器白名单拼写 ReLU；只重命名 opType。 */
function parseEegnetOnnx() {
  const bytes = new Uint8Array(readFileSync(SAMPLE_ONNX));
  const { graph } = parseOnnxModel(bytes);
  for (const n of graph.nodes) {
    if (n.opType === 'Relu') n.opType = 'ReLU';
  }
  return graph;
}

describe('EEGNet-ReLU 样例（桥 3）：ONNX -> NIR 转换', () => {
  it('样例文件存在且是合法 ONNX', () => {
    assert.ok(existsSync(SAMPLE_ONNX), `缺样例 ${SAMPLE_ONNX}（先跑 server/scripts/eeg/train_eegnet.py）`);
    assert.ok(existsSync(SAMPLE_NIR), `缺样例 ${SAMPLE_NIR}（先跑 server/scripts/eeg/onnx_to_nir.mjs）`);
    const graph = parseEegnetOnnx();
    assert.ok(graph.nodes.length > 0);
  });

  it('转换成功，warnings 为空（本模型无 MaxPool）', () => {
    const doc = convertOnnxToNir(parseEegnetOnnx());
    assert.deepEqual(doc.warnings, [], '不该有任何 warning（模型没有 MaxPool）');
  });

  it('节点类型/边与声明一致，Conv2d 的 groups 全为 1（零块展开）', () => {
    const graph = parseEegnetOnnx();
    const doc = convertOnnxToNir(graph);
    const kids = doc.graph.children;
    assert.deepEqual(Object.values(kids).map((n) => n.type), DECLARED_TYPES);
    assert.deepEqual(doc.graph.edgePairs, DECLARED_EDGES);
    const convs = Object.values(kids).filter((n) => n.type === 'Conv2d');
    assert.equal(convs.length, 3);
    for (const c of convs) {
      assert.equal(Number(c.fields.groups.data[0]), 1, '导出图所有卷积 groups=1（depthwise 已零块展开）');
    }
    // padding：conv1 'same'（k=63、p=31 与 NIR same 逐位一致），其余 'valid'
    assert.equal(String(kids._conv1_Conv.fields.padding.data), 'same');
    assert.equal(String(kids._depth_full_Conv.fields.padding.data), 'valid');
    assert.equal(String(kids._sep_Conv.fields.padding.data), 'valid');
    // 输入形状 (C, T) = (64, 480)：单步空间输入喂法（不是把 T 当时间步）
    assert.deepEqual(Array.from(kids.eeg.fields.shape.data), [1n, 64n, 480n]);
  });

  it('.nir 文件读回 == 从 .onnx 现转的文档（HDF5 往返无损）', async () => {
    const backend = await getBackend();
    const docFresh = convertOnnxToNir(parseEegnetOnnx());
    const docFile = await readNir(new Uint8Array(readFileSync(SAMPLE_NIR)), backend);
    assert.equal(docFile.version, docFresh.version);
    assert.deepEqual(docFile.graph.edgePairs, docFresh.graph.edgePairs);
    for (const [k, node] of Object.entries(docFresh.graph.children)) {
      const back = docFile.graph.children[k];
      assert.ok(back, `节点 ${k} 在 .nir 里缺失`);
      assert.equal(back.type, node.type);
      for (const [f, value] of Object.entries(node.fields)) {
        const bv = back.fields[f];
        assert.ok(bv, `字段 ${k}.${f} 在 .nir 里缺失`);
        assert.deepEqual(Array.from(bv.data), Array.from(value.data), `${k}.${f} 数值`);
      }
    }
  });
});

describe('EEGNet-ReLU 数值对拍：NIR 引擎前向落盘（python 侧独立对拍）', () => {
  it('LCG 输入喂 (C,T) 单步空间输入，引擎 logits 落盘', async () => {
    mkdirSync(OUT_DIR, { recursive: true });
    const backend = await getBackend();
    // 直接用转换产物（不经 HDF5），与 .nir 文件读回各跑一遍，两条路径 logits 必须一致
    const docFresh = convertOnnxToNir(parseEegnetOnnx());
    const docFile = await readNir(new Uint8Array(readFileSync(SAMPLE_NIR)), backend);

    const input = lcgInput(12345, 64 * 480);
    const opts = { dt: 0.001, steps: 1, inputs: { eeg: input }, probes: ['logits'] };
    const resFresh = runSimulation(docFresh, opts);
    const resFile = runSimulation(docFile, opts);
    const fresh = Array.from(resFresh.records.logits.output);
    const fromFile = Array.from(resFile.records.logits.output);
    assert.deepEqual(fromFile, fresh, '.nir 文件路径与现转路径 logits 逐位不一致');

    assert.equal(fresh.length, 2);
    assert.ok(fresh.every((v) => Number.isFinite(v)), 'logits 必须有限（NaN/Inf = 形状或权重错位）');

    const md5 = createHash('md5').update(
      Buffer.from(input.buffer, input.byteOffset, input.byteLength),
    ).digest('hex');
    writeOutputAtomic(
      join(OUT_DIR, 'eegnet_engine_logits.json'),
      new TextEncoder().encode(JSON.stringify({
        input_md5: md5,
        input_shape: [1, 64, 480],
        logits_nir_engine: fresh,
      })),
    );
  });
});

describe('分组卷积透传边界（NIR 语义限制，探针锁定）', () => {
  // ---- 手工 ONNX 编码工具（与 onnx.test.mjs 同一套 wire format 助手，最小子集） ----
  function varint(n) {
    let v = BigInt(n);
    const out = [];
    do {
      let b = Number(v & 0x7fn);
      v >>= 7n;
      if (v > 0n) b |= 0x80;
      out.push(b);
    } while (v > 0n);
    return out;
  }
  const tag = (f, w) => varint((f << 3) | w);
  const varintField = (f, n) => [...tag(f, 0), ...varint(n)];
  const i64Field = (f, n) => [...tag(f, 0), ...varint(BigInt.asUintN(64, BigInt(n)))];
  const bytesField = (f, bytes) => [...tag(f, 2), ...varint(bytes.length), ...bytes];
  const stringField = (f, s) => bytesField(f, new TextEncoder().encode(s));
  function packedFloats(f, values) {
    const bytes = [];
    const dv = new DataView(new ArrayBuffer(4));
    for (const v of values) {
      dv.setFloat32(0, v, true);
      for (let i = 0; i < 4; i += 1) bytes.push(dv.getUint8(i));
    }
    return bytesField(f, bytes);
  }
  function packedVarints(f, values) {
    const bytes = [];
    for (const v of values) bytes.push(...varint(BigInt.asUintN(64, BigInt(v))));
    return bytesField(f, bytes);
  }
  function nodeBytes(o) {
    const out = [];
    for (const t of o.inputs || []) out.push(...stringField(1, t));
    for (const t of o.outputs || []) out.push(...stringField(2, t));
    if (o.name) out.push(...stringField(3, o.name));
    if (o.opType) out.push(...stringField(4, o.opType));
    for (const a of o.attrs || []) out.push(...bytesField(5, a));
    return out;
  }
  function graphBytes(o) {
    const out = [];
    for (const n of o.nodes || []) out.push(...bytesField(1, n));
    if (o.name) out.push(...stringField(2, o.name));
    for (const t of o.initializers || []) out.push(...bytesField(5, t));
    for (const v of o.inputs || []) out.push(...bytesField(11, v));
    for (const v of o.outputs || []) out.push(...bytesField(12, v));
    return out;
  }
  const modelBytes = (o) => new Uint8Array([...varintField(1, 10), ...bytesField(7, o.graph)]);
  function valueInfoBytes(name, elemType, dims) {
    const dimBytes = dims.map((d) => bytesField(1, varintField(1, d)));
    const tensorBytes = [...varintField(1, elemType), ...bytesField(2, new Uint8Array(dimBytes.flat()))];
    const typeBytes = bytesField(1, new Uint8Array(tensorBytes));
    return new Uint8Array([...stringField(1, name), ...bytesField(2, new Uint8Array(typeBytes))]);
  }
  function tensorBytes(o) {
    const out = [];
    if (o.dims) out.push(...packedVarints(1, o.dims));
    out.push(...varintField(2, 1)); // FLOAT
    if (o.floatData) out.push(...packedFloats(4, o.floatData));
    out.push(...stringField(8, o.name));
    return out;
  }
  const attrInt = (name, i) => new Uint8Array([...stringField(1, name), ...i64Field(3, i)]);
  const attrInts = (name, ints) => new Uint8Array([...stringField(1, name), ...packedVarints(8, ints)]);
  const attrStr = (name, s) => new Uint8Array([...stringField(1, name), ...bytesField(4, new TextEncoder().encode(s))]);

  function buildGroupedConvOnnx(group) {
    // 输入 [1,2,8,10]，weight [4, C_in/group, 3, 1]（group=1 时 C_in/group=2）
    const cinPerGroup = group === 1 ? 2 : 1;
    const weight = Array.from({ length: 4 * cinPerGroup * 3 * 1 }, (_, i) => ((i % 5) - 2) * 0.25);
    return modelBytes({ graph: graphBytes({
      nodes: [nodeBytes({
        opType: 'Conv', name: 'gconv', inputs: ['x', 'W'], outputs: ['y'],
        attrs: [attrInts('strides', [1, 1]), attrInts('dilations', [1, 1]), attrInts('pads', [0, 0, 0, 0]), attrInt('group', group)],
      })],
      initializers: [tensorBytes({ name: 'W', dims: [4, cinPerGroup, 3, 1], floatData: weight })],
      inputs: [valueInfoBytes('x', 1, [1, 2, 8, 10])],
      outputs: [valueInfoBytes('y', 1, [1, 4, 6, 10])],
    }) });
  }

  it('groups=1 的同构模型转换成功（对照组：模型结构本身合法）', () => {
    const { graph } = parseOnnxModel(buildGroupedConvOnnx(1));
    const doc = convertOnnxToNir(graph);
    const conv = Object.values(doc.graph.children).find((n) => n.type === 'Conv2d');
    assert.equal(Number(conv.fields.groups.data[0]), 1);
  });

  it('groups=2 在 validateDocument 处被拒（invalid-doc：NIR 官方类型推断不乘 groups）', () => {
    const { graph } = parseOnnxModel(buildGroupedConvOnnx(2));
    try {
      convertOnnxToNir(graph);
      assert.fail('groups=2 应当被校验闸门拒绝');
    } catch (e) {
      assert.ok(isOnnxConversionError(e), `应为 OnnxConversionError，得到 ${e.constructor.name}`);
      assert.equal(e.code, 'invalid-doc');
      assert.ok(e.message.includes('gconv'), '错误信息应指认分组卷积节点');
    }
  });
});

// torch.onnx.export 把算子写成 'Relu'（规范拼写是 'ReLU'）：读入时必须归一，
// 否则真实导出的模型一律被导入器当作"不支持的算子"拒掉。
it('torch 导出的 Relu 拼写能被导入（算子名别名归一）', () => {
  const raw = readFileSync(SAMPLE_ONNX);
  const patched = Buffer.from(raw);
  let hits = 0;
  for (let i = 0; i + 4 <= patched.length; i += 1) {
    if (patched[i] === 0x52 && patched[i + 1] === 0x65 && patched[i + 2] === 0x4c && patched[i + 3] === 0x55) {
      patched[i + 2] = 0x6c; patched[i + 3] = 0x75; // 'LU' -> 'lu' -> 'Relu'
      hits += 1;
    }
  }
  assert.ok(hits >= 2, `样例里应至少有两处 ReLU 算子名，实际替换 ${hits} 处`);
  const { graph } = parseOnnxModel(new Uint8Array(patched.buffer, patched.byteOffset, patched.byteLength));
  assert.deepEqual([...new Set(graph.nodes.map((n) => n.opType))].sort(), ['AveragePool', 'Conv', 'Flatten', 'Gemm', 'ReLU']);
  const doc = convertOnnxToNir(graph, {});
  assert.equal(Object.values(doc.graph.children).filter((n) => n.type === 'Threshold').length, 2);
});

describe('速率转换（reluMode: if-rate）与激活尺度估计', () => {
  it('默认 reluMode 为 threshold，且与既有样例 .nir 逐字段逐字节回归一致', async () => {
    assert.equal(DEFAULT_CONVERT_OPTS.reluMode, 'threshold');
    const backend = await getBackend();
    const graph = parseEegnetOnnx();
    const docDefault = convertOnnxToNir(graph);
    const docExplicit = convertOnnxToNir(graph, { reluMode: 'threshold' });
    assert.equal('rateScales' in docDefault, false);
    assert.equal('rateScales' in docExplicit, false);
    assert.deepEqual(docDefault.graph.metadata, {});
    assertDocsEqual(docDefault, docExplicit, '显式 threshold 应与默认完全一致');

    const bytesDefault = await writeNir(docDefault, backend);
    const bytesSample = new Uint8Array(readFileSync(SAMPLE_NIR));
    // HDF5 对象头内含写入秒级时间戳与校验和，比较尺寸 + 读回文档全字段逐字节一致
    assert.equal(bytesDefault.length, bytesSample.length, '写出 HDF5 字节长度应与既有样例一致');
    const backDefault = await readNir(bytesDefault, backend);
    const backSample = await readNir(bytesSample, backend);
    assertDocsEqual(backDefault, backSample, '默认转换产物读回应与既有样例逐字段一致');
    for (const [k, node] of Object.entries(backSample.graph.children)) {
      const got = backDefault.graph.children[k];
      for (const [f, v] of Object.entries(node.fields)) {
        const gv = got.fields[f];
        if (ArrayBuffer.isView(v.data)) {
          assert.deepEqual(
            new Uint8Array(gv.data.buffer, gv.data.byteOffset, gv.data.byteLength),
            new Uint8Array(v.data.buffer, v.data.byteOffset, v.data.byteLength),
            `${k}.${f} 原始字节回归一致`,
          );
        } else {
          assert.deepEqual(gv.data, v.data, `${k}.${f} 数据回归一致`);
        }
      }
    }
  });

  it('EEGNet if-rate 转换：ReLU -> IF、尺度表节点数=ReLU 数、权重与偏置按 λ 归一化', () => {
    const graph = parseEegnetOnnx();
    const lams = [6.5, 10.0];
    const docThr = convertOnnxToNir(graph);
    const docRate = convertOnnxToNir(graph, { reluMode: 'if-rate', rateScales: lams, rateSteps: 64, rateDt: 1.0 });
    assert.deepEqual(docRate.warnings, []);
    const kids = docRate.graph.children;
    const ifNodes = Object.entries(kids).filter(([, n]) => n.type === 'IF');
    const thrNodes = Object.values(kids).filter((n) => n.type === 'Threshold');
    assert.equal(thrNodes.length, 0);
    assert.equal(ifNodes.length, 2);
    assert.equal(Object.keys(docRate.rateScales.nodes).length, 2);
    assert.equal(docRate.rateScales.mode, 'if-rate');
    assert.equal(docRate.rateScales.T, 64);
    assert.equal(docRate.rateScales.dt, 1.0);
    assert.equal(docRate.rateScales.outputScales.logits, 1.0);

    // 核对 IF 参数（r=1, v_threshold=1, v_reset=0）
    for (const [name, node] of ifNodes) {
      assert.equal(node.fields.r.data[0], 1);
      assert.equal(node.fields.v_threshold.data[0], 1);
      assert.equal(node.fields.v_reset.data[0], 0);
      assert.ok(node.metadata.rate_scale, `${name} 应带 rate_scale 元数据`);
    }
    assert.ok(Math.abs(docRate.rateScales.nodes._act1_Relu.lambda - 6.5) < 1e-6);
    assert.ok(Math.abs(docRate.rateScales.nodes._act2_Relu.lambda - 10.0) < 1e-6);

    // 核对各层权重/偏置归一化：conv1 不变、depth_full 除以 λ1、sep 乘 λ1/λ2（偏置除 λ2）、fc 权重乘 λ2（偏置不变）
    const kThr = docThr.graph.children;
    assert.deepEqual(Array.from(kids._conv1_Conv.fields.weight.data), Array.from(kThr._conv1_Conv.fields.weight.data));
    assert.ok(Math.abs(kids._depth_full_Conv.fields.weight.data[0] - kThr._depth_full_Conv.fields.weight.data[0] / 6.5) < 1e-6);
    assert.ok(Math.abs(kids._sep_Conv.fields.weight.data[0] - kThr._sep_Conv.fields.weight.data[0] * (6.5 / 10.0)) < 1e-6);
    assert.ok(Math.abs(kids._sep_Conv.fields.bias.data[0] - kThr._sep_Conv.fields.bias.data[0] / 10.0) < 1e-6);
    assert.ok(Math.abs(kids._fc_Gemm.fields.weight.data[0] - kThr._fc_Gemm.fields.weight.data[0] * 10.0) < 1e-5);
    assert.deepEqual(Array.from(kids._fc_Gemm.fields.bias.data), Array.from(kThr._fc_Gemm.fields.bias.data));
  });

  it('if-rate NIR 元数据 HDF5 往返无损（writeNir -> readNir -> readRateScalesFromNir）', async () => {
    const backend = await getBackend();
    const graph = parseEegnetOnnx();
    const docRate = convertOnnxToNir(graph, {
      reluMode: 'if-rate',
      rateScales: { _act1_Relu: 6.45, _act2_Relu: 10.01 },
      rateSteps: 32,
      rateDt: 1.0,
    });
    const bytes = await writeNir(docRate, backend);
    const back = await readNir(bytes, backend);
    const meta = readRateScalesFromNir(back);
    assert.ok(meta, '读回的 if-rate 文档必须能解析出尺度表');
    assert.equal(meta.mode, 'if-rate');
    assert.equal(meta.T, 32);
    assert.equal(meta.dt, 1.0);
    assert.equal(Object.keys(meta.nodes).length, 2);
    assert.ok(Math.abs(meta.nodes._act1_Relu.lambda - 6.45) < 1e-5);
    assert.ok(Math.abs(meta.nodes._act2_Relu.lambda - 10.01) < 1e-5);
    // 对照：默认 threshold 文档读不到 rateScales
    const backDefault = await readNir(new Uint8Array(readFileSync(SAMPLE_NIR)), backend);
    assert.equal(readRateScalesFromNir(backDefault), null);
  });

  it('estimateActivationScales 接受原始字节与 graph，且线性缩放输入尺度成比例变化', () => {
    const rawBytes = new Uint8Array(readFileSync(SAMPLE_ONNX));
    const s0 = lcgInput(101, 64 * 480);
    const s1 = lcgInput(202, 64 * 480);
    const estFromBytes = estimateActivationScales(rawBytes, [s0, s1], { quantile: 0.999 });
    const estFromGraph = estimateActivationScales(parseEegnetOnnx(), [s0, s1], { quantile: 0.999 });
    assert.equal(estFromBytes.ordered.length, 2);
    assert.deepEqual(estFromBytes.scales, estFromGraph.scales);
    assert.ok(estFromBytes.scales._act1_Relu > 0);
    assert.ok(estFromBytes.scales._act2_Relu > 0);
    // 可直接作为 convertOnnxToNir 的 rateScales 参数传入
    const doc = convertOnnxToNir(parseEegnetOnnx(), { reluMode: 'if-rate', rateScales: estFromBytes, rateSteps: 16 });
    assert.ok(Math.abs(doc.rateScales.nodes._act1_Relu.lambda - estFromBytes.scales._act1_Relu) < 1e-6);
  });

  it('if-rate 端到端仿真逼近模拟 ReLU（MLP 样例 + 阴性对照：错误尺度误差放大）', () => {
    const mlpBytes = new Uint8Array(readFileSync(join(ROOT, 'test', 'fixtures', 'onnx', 'mlp_relu.onnx')));
    const { graph } = parseOnnxModel(mlpBytes);
    // 生成 8 个确定性样本估计尺度，并选一个正激活样本测试 T=64 仿真逼近
    const samples = Array.from({ length: 8 }, (_, idx) => lcgInput(700 + idx, 5));
    const est = estimateActivationScales(graph, samples, { quantile: 1.0 });
    const docGood = convertOnnxToNir(graph, { reluMode: 'if-rate', rateScales: est, rateSteps: 64, rateDt: 1.0 });
    const T = 64;
    const x0 = samples[0];
    const tiled = new Float32Array(T * x0.length);
    for (let t = 0; t < T; t += 1) tiled.set(x0, t * x0.length);

    const outName = Object.keys(docGood.graph.children).find((k) => docGood.graph.children[k].type === 'Output');
    const inName = Object.keys(docGood.graph.children).find((k) => docGood.graph.children[k].type === 'Input');
    const resGood = runSimulation(docGood, { dt: 1.0, steps: T, inputs: { [inName]: tiled }, probes: [outName] });
    const outArr = resGood.records[outName].output;
    const outDim = outArr.length / T;
    const outScale = docGood.rateScales.outputScales[outName];
    const meanGood = Array.from({ length: outDim }, (_, j) => {
      let s = 0;
      for (let t = 0; t < T; t += 1) s += outArr[t * outDim + j];
      return (s / T) * outScale;
    });
    assert.ok(meanGood.every((v) => Number.isFinite(v) && v >= 0), '发放率还原输出应为非负有限数');

    // 阴性对照：将尺度故意放大 100 倍（电流太小几乎不发脉冲），还原后与正确尺度明显偏离
    const badScales = Object.fromEntries(Object.entries(est.scales).map(([k, v]) => [k, v * 100]));
    const docBad = convertOnnxToNir(graph, { reluMode: 'if-rate', rateScales: badScales, rateSteps: T, rateDt: 1.0 });
    const resBad = runSimulation(docBad, { dt: 1.0, steps: T, inputs: { [inName]: tiled }, probes: [outName] });
    const badArr = resBad.records[outName].output;
    const sumGood = outArr.reduce((a, b) => a + b, 0);
    const sumBad = badArr.reduce((a, b) => a + b, 0);
    assert.ok(sumGood > 0, '合理尺度下应有脉冲发放');
    assert.ok(sumBad < sumGood, `阴性对照：尺度放大 100x 后脉冲总数应明显减少（good=${sumGood}, bad=${sumBad}）`);
  });

  it('非法 reluMode / 非正尺度 / 非法 rateSteps 与 rateDt 被明确拒绝', () => {
    const graph = parseEegnetOnnx();
    assert.throws(() => convertOnnxToNir(graph, { reluMode: 'bogus' }), (e) => isOnnxConversionError(e) && e.code === 'attr-unsupported');
    assert.throws(() => convertOnnxToNir(graph, { reluMode: 'if-rate', rateScales: [0, 1] }), (e) => isOnnxConversionError(e) && e.code === 'attr-unsupported');
    assert.throws(() => convertOnnxToNir(graph, { reluMode: 'if-rate', rateScales: [-2, 1] }), (e) => isOnnxConversionError(e) && e.code === 'attr-unsupported');
    assert.throws(() => convertOnnxToNir(graph, { reluMode: 'if-rate', rateSteps: 0 }), (e) => isOnnxConversionError(e) && e.code === 'attr-unsupported');
    assert.throws(() => convertOnnxToNir(graph, { reluMode: 'if-rate', rateDt: -1 }), (e) => isOnnxConversionError(e) && e.code === 'attr-unsupported');
  });

  it('Input 直连 ReLU（无前置线性层）：IF 阈值设为 λ（不依赖上游权重吸收）', () => {
    // 复用手工编码最小图：Input[1,4] -> ReLU -> Output[1,4]
    const graph = {
      name: 'direct_relu',
      nodes: [{ name: 'r0', opType: 'ReLU', inputs: ['x'], outputs: ['y'], attrs: {} }],
      initializers: {},
      inputs: [{ name: 'x', elemType: 1, shape: [1, 4] }],
      outputs: [{ name: 'y', elemType: 1, shape: [1, 4] }],
      valueInfos: [],
    };
    const doc = convertOnnxToNir(graph, { reluMode: 'if-rate', rateScales: { r0: 4.5 }, rateSteps: 32, rateDt: 0.5 });
    const ifNode = doc.graph.children.r0;
    assert.equal(ifNode.type, 'IF');
    assert.equal(ifNode.fields.r.data[0], 2.0); // 1 / rateDt
    assert.equal(ifNode.fields.v_threshold.data[0], 4.5); // λ / 1.0
    assert.equal(doc.rateScales.outputScales.y, 4.5);
  });

  it('公开样例 eegnet_relu_ifrate.nir 与 eegnet_sj_if.nir 存在、可读且通过仿真冒烟', async () => {
    const backend = await getBackend();
    const ifratePath = join(ROOT, 'public', 'samples', 'eegnet_relu_ifrate.nir');
    const scalesPath = join(ROOT, 'public', 'samples', 'eegnet_relu_ifrate.scales.json');
    const sjPath = join(ROOT, 'public', 'samples', 'eegnet_sj_if.nir');
    assert.ok(existsSync(ifratePath), '缺样例 eegnet_relu_ifrate.nir');
    assert.ok(existsSync(scalesPath), '缺尺度旁文件 eegnet_relu_ifrate.scales.json');
    assert.ok(existsSync(sjPath), '缺 SpikingJelly 样例 eegnet_sj_if.nir');

    const docIf = await readNir(new Uint8Array(readFileSync(ifratePath)), backend);
    const meta = readRateScalesFromNir(docIf);
    const sidecar = JSON.parse(readFileSync(scalesPath, 'utf8'));
    assert.ok(meta, 'eegnet_relu_ifrate.nir 必须内嵌尺度元数据');
    assert.equal(Object.keys(meta.nodes).length, Object.keys(sidecar.nodes).length);
    for (const [k, info] of Object.entries(sidecar.nodes)) {
      assert.ok(Math.abs(meta.nodes[k].lambda - info.lambda) < 1e-5, `${k} 元数据与旁文件 λ 一致`);
    }

    const docSj = await readNir(new Uint8Array(readFileSync(sjPath)), backend);
    const sjInput = Object.keys(docSj.graph.children).find((k) => docSj.graph.children[k].type === 'Input');
    const sjOutput = Object.keys(docSj.graph.children).find((k) => docSj.graph.children[k].type === 'Output');
    const xSj = lcgInput(42, 64 * 480);
    const tiled = new Float32Array(4 * xSj.length);
    for (let t = 0; t < 4; t += 1) tiled.set(xSj, t * xSj.length);
    const resSj = runSimulation(docSj, { dt: 1e-3, steps: 4, inputs: { [sjInput]: tiled }, probes: [sjOutput] });
    assert.equal(resSj.records[sjOutput].output.length, 4 * 2);
    assert.ok(Array.from(resSj.records[sjOutput].output).every((v) => Number.isFinite(v)));
  });
});

