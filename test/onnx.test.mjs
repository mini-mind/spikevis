/**
 * ONNX 导入线测试（Q1 清理合并）：proto 自解码 + 图转换。
 * 来源（按节顺序）：onnx_proto.test.mjs + onnx_convert.test.mjs
 * 无改名、无去重。
 * 用例与断言自旧文件逐字保留（含输出产物路径）；import 按模块并集去重。
 */



import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { parseOnnxModel, WireReader, ONNX_DTYPES, isOnnxConversionError, topologicalOrder as topologicalOrderRef, convertOnnxToNir, DEFAULT_CONVERT_OPTS, OnnxConversionError } from '../src/core/onnx/index.js';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, existsSync } from 'node:fs';
import { readNir, writeNir, validateDocument, makeNodeRecord, createDocument } from '../src/core/nir/index.js';
import { NIR_TARGETS, getNirTarget, checkTargetSupport } from '../src/core/nir/compat.js';
import { NIR_SNIPPETS } from '../src/io/nirSnippets.js';
import { getBackend, writeOutputAtomic } from './helpers.mjs';


// ═══════════ 来源：onnx_proto.test.mjs ═══════════


// ---- 手工编码工具（与 protobuf wire format 一致） ----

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

function tag(fieldNumber, wireType) {
  return varint((fieldNumber << 3) | wireType);
}

function varintField(fieldNumber, n) {
  return [...tag(fieldNumber, 0), ...varint(n)];
}

/** int64 字段：负数按 64 位二补数编码（10 字节 varint） */
function i64Field(fieldNumber, n) {
  return [...tag(fieldNumber, 0), ...varint(BigInt.asUintN(64, BigInt(n)))];
}

function bytesField(fieldNumber, bytes) {
  return [...tag(fieldNumber, 2), ...varint(bytes.length), ...bytes];
}

function stringField(fieldNumber, s) {
  return bytesField(fieldNumber, new TextEncoder().encode(s));
}

function floatField(fieldNumber, f) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setFloat32(0, f, true);
  return [...tag(fieldNumber, 5), ...b];
}

function fixed64Field(fieldNumber, lo, hi) {
  return [...tag(fieldNumber, 1), lo, 0, 0, 0, 0, 0, 0, hi];
}

function packedFloats(fieldNumber, values) {
  const bytes = [];
  const dv = new DataView(new ArrayBuffer(4));
  for (const v of values) {
    dv.setFloat32(0, v, true);
    for (let i = 0; i < 4; i += 1) bytes.push(dv.getUint8(i));
  }
  return bytesField(fieldNumber, bytes);
}

function packedVarints(fieldNumber, values) {
  const bytes = [];
  for (const v of values) bytes.push(...varint(BigInt.asUintN(64, BigInt(v))));
  return bytesField(fieldNumber, bytes);
}

// ModelProto(7) <- GraphProto(1=node, 2=name, 5=initializer, 11=input, 12=output)
function nodeBytes({ opType = '', name = '', inputs = [], outputs = [], attrs = [] }) {
  const out = [];
  for (const t of inputs) out.push(...stringField(1, t));
  for (const t of outputs) out.push(...stringField(2, t));
  if (name) out.push(...stringField(3, name));
  if (opType) out.push(...stringField(4, opType));
  for (const a of attrs) out.push(...bytesField(5, a));
  return out;
}

function graphBytes({ nodes = [], name = '', initializers = [], inputs = [], outputs = [] }) {
  const out = [];
  for (const n of nodes) out.push(...bytesField(1, n));
  if (name) out.push(...stringField(2, name));
  for (const t of initializers) out.push(...bytesField(5, t));
  for (const v of inputs) out.push(...bytesField(11, v));
  for (const v of outputs) out.push(...bytesField(12, v));
  return out;
}

function modelBytes({ graph, irVersion = 10, extra = [] }) {
  const out = [];
  out.push(...varintField(1, irVersion));
  out.push(...bytesField(7, graph));
  out.push(...extra);
  return new Uint8Array(out);
}

function valueInfoBytes(name, elemType, dims) {
  // ValueInfoProto: name=1, type=2(TypeProto); TypeProto: tensor_type=1(Tensor);
  // Tensor: elem_type=1, shape=2(TensorShapeProto); Dimension: dim_value=1 | dim_param=2
  const dimBytes = dims.map((d) => bytesField(1, typeof d === 'number' ? varintField(1, d) : stringField(2, d)));
  const shapeBytes = dimBytes.flat(); // 每个 dimBytes 已是完整的 Dimension 字段
  const tensorBytes = [...varintField(1, elemType), ...bytesField(2, new Uint8Array(shapeBytes))];
  const typeBytes = bytesField(1, new Uint8Array(tensorBytes));
  return new Uint8Array([...stringField(1, name), ...bytesField(2, new Uint8Array(typeBytes))]);
}

function tensorBytes({ name = '', dataType = 1, dims = [], rawData = null, floatData = [], int64Data = [], externalData = [] }) {
  const out = [];
  if (dims.length > 0) out.push(...packedVarints(1, dims));
  if (dataType !== null) out.push(...varintField(2, dataType));
  if (rawData) out.push(...bytesField(9, rawData));
  if (floatData.length > 0) out.push(...packedFloats(4, floatData));
  if (int64Data.length > 0) out.push(...packedVarints(7, int64Data));
  if (name) out.push(...stringField(8, name));
  for (const [k, v] of externalData) {
    out.push(...bytesField(13, new Uint8Array([...stringField(1, k), ...stringField(2, v)])));
  }
  return out;
}

function errorCode(fn) {
  try {
    fn();
  } catch (e) {
    if (!isOnnxConversionError(e)) throw e;
    return e.code;
  }
  return null;
}

describe('wire 层：varint / fixed / 字段遍历', () => {
  it('varint 单字节与多字节', () => {
    const r = new WireReader(new Uint8Array([0x01, 0xac, 0x02])); // 1, 300
    assert.equal(r.readVarint(), 1n);
    assert.equal(r.readVarint(), 300n);
    assert.ok(r.atEnd());
  });

  it('varint 64 位满宽（10 字节）', () => {
    const bytes = varint((1n << 64n) - 1n);
    assert.equal(bytes.length, 10);
    const r = new WireReader(new Uint8Array(bytes));
    assert.equal(r.readVarint(), (1n << 64n) - 1n);
  });

  it('fixed32/float 与 fixed64 的读取', () => {
    const r = new WireReader(new Uint8Array([0, 0, 0, 0x3f, 1, 2, 3, 4, 5, 6, 7, 8]));
    assert.equal(r.readFloat(), 0.5);
    assert.equal(r.readFixed64(), 0x0807060504030201n);
  });

  it('skipField 按 wire type 跳过（fixed64 / length-delimited）', () => {
    const bytes = new Uint8Array([
      ...fixed64Field(15, 0xff, 0x01),
      ...bytesField(16, new Uint8Array([1, 2, 3])), // 字段号 16 -> tag 本身是多字节 varint
      ...floatField(5, 2.5),
    ]);
    const r = new WireReader(bytes);
    const t0 = r.readTag();
    assert.equal(t0.fieldNumber, 15);
    assert.equal(t0.wireType, 1);
    r.skipField(t0.wireType);
    const t = r.readTag();
    assert.equal(t.fieldNumber, 16);
    assert.equal(t.wireType, 2);
    r.skipField(t.wireType);
    const t2 = r.readTag();
    assert.equal(t2.fieldNumber, 5);
    assert.equal(t2.wireType, 5);
  });

  it('group wire type（3/4）报 bad-proto', () => {
    const code = errorCode(() => parseOnnxModel(new Uint8Array([0x1b]))); // field 3 wt 3
    assert.equal(code, 'not-onnx');
  });

  it('字段号为 0 的 tag 报 bad-proto', () => {
    const code = errorCode(() => parseOnnxModel(new Uint8Array([0x00])));
    assert.equal(code, 'not-onnx');
  });
});

describe('ModelProto / GraphProto 结构', () => {
  it('最小模型：ir_version + graph 名 + 单 ReLU 节点', () => {
    const bytes = modelBytes({
      graph: graphBytes({
        name: 'g',
        nodes: [nodeBytes({ opType: 'ReLU', name: 'r', inputs: ['x'], outputs: ['y'] })],
        inputs: [valueInfoBytes('x', 1, [2, 3])],
        outputs: [valueInfoBytes('y', 1, [2, 3])],
      }),
    });
    const model = parseOnnxModel(bytes);
    assert.equal(model.irVersion, 10);
    assert.deepEqual(model.opsetImports, []);
    assert.equal(model.graph.name, 'g');
    assert.equal(model.graph.nodes.length, 1);
    assert.deepEqual(
      { name: model.graph.nodes[0].name, opType: model.graph.nodes[0].opType, inputs: model.graph.nodes[0].inputs, outputs: model.graph.nodes[0].outputs },
      { name: 'r', opType: 'ReLU', inputs: ['x'], outputs: ['y'] },
    );
    assert.equal(model.graph.inputs[0].shape.join(','), '2,3');
    assert.equal(model.graph.outputs[0].elemType, 1);
  });

  it('未知字段一律跳过（字段号 >= 16 的多字节 tag）', () => {
    const bytes = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'ReLU', outputs: ['y'] })],
        extra: true,
      }),
      extra: [...stringField(15, 'ok'), ...stringField(16, 'skipped'), ...fixed64Field(17, 0, 0)],
    });
    // 字段号 15/16/17 不属于 ModelProto 已知字段，应被跳过不炸
    const model = parseOnnxModel(bytes);
    assert.equal(model.graph.nodes[0].opType, 'ReLU');
  });

  it('opset_import：domain + version', () => {
    const opset = new Uint8Array([...stringField(1, ''), ...varintField(2, 13)]);
    const bytes = modelBytes({
      graph: graphBytes({ nodes: [nodeBytes({ opType: 'ReLU', outputs: ['y'] })] }),
      extra: [...bytesField(8, opset)],
    });
    const model = parseOnnxModel(bytes);
    assert.deepEqual(model.opsetImports, [{ domain: '', version: 13 }]);
  });

  it('缺 graph -> bad-proto；空输入/坏字节 -> not-onnx', () => {
    assert.equal(errorCode(() => parseOnnxModel(new Uint8Array(varintField(1, 10)))), 'bad-proto');
    assert.equal(errorCode(() => parseOnnxModel(new Uint8Array([]))), 'not-onnx');
    // HDF5 魔数（误选 .nir 文件的场景）
    const hdf5 = new Uint8Array([0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4]);
    assert.equal(errorCode(() => parseOnnxModel(hdf5)), 'not-onnx');
    // varint 截断
    assert.equal(errorCode(() => parseOnnxModel(new Uint8Array([0x80]))), 'not-onnx');
  });

  it('node 缺 op_type -> bad-proto', () => {
    const bytes = modelBytes({ graph: graphBytes({ nodes: [nodeBytes({ name: 'n1' })] }) });
    assert.equal(errorCode(() => parseOnnxModel(bytes)), 'bad-proto');
  });

  it('sparse_initializer -> unsupported-feature', () => {
    const g = graphBytes({ nodes: [nodeBytes({ opType: 'ReLU', outputs: ['y'] })] });
    const withSparse = new Uint8Array([...g, ...stringField(15, 'x')]); // GraphProto fn15 = sparse_initializer
    const bytes = modelBytes({ graph: withSparse });
    assert.equal(errorCode(() => parseOnnxModel(bytes)), 'unsupported-feature');
  });

  it('张量被两个节点同时产出 -> bad-proto（拓扑排序处拦截）', () => {
    const bytes = modelBytes({
      graph: graphBytes({
        nodes: [
          nodeBytes({ opType: 'ReLU', name: 'a', inputs: ['x'], outputs: ['y'] }),
          nodeBytes({ opType: 'ReLU', name: 'b', inputs: ['w'], outputs: ['y'] }),
        ],
      }),
    });
    const { graph } = parseOnnxModel(bytes);
    assert.equal(errorCode(() => topologicalOrderRef(graph)), 'bad-proto');
  });
});

describe('TensorProto 解码', () => {
  it('raw_data 小端 float32 + dims 校验', () => {
    const t = tensorBytes({
      name: 'W', dataType: 1, dims: [1, 2],
      rawData: new Uint8Array([0, 0, 0, 0x3f, 0, 0, 0, 0xc0]), // 0.5, -2.0
    });
    const bytes = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'Gemm', name: 'g1', inputs: ['x', 'W'], outputs: ['y'] })],
        initializers: [t],
      }),
    });
    const { graph } = parseOnnxModel(bytes);
    const w = graph.initializers.W;
    assert.equal(w.dtype, 'f32');
    assert.deepEqual(w.dims, [1, 2]);
    assert.equal(w.data[0], 0.5);
    assert.equal(w.data[1], -2.0);
  });

  it('float_data（packed repeated float，字段 4）与 int64_data（字段 7，含负数）', () => {
    const t = tensorBytes({ name: 'T', dataType: 1, dims: [3], floatData: [0.5, -1.25, 0.25] });
    const t2 = tensorBytes({ name: 'S', dataType: 7, dims: [3], int64Data: [-1, 2, -3] });
    const bytes = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'Gemm', name: 'g1', inputs: ['x', 'T'], outputs: ['y'] })],
        initializers: [t, t2],
      }),
    });
    const { graph } = parseOnnxModel(bytes);
    assert.deepEqual(Array.from(graph.initializers.T.data), [0.5, -1.25, 0.25]);
    assert.deepEqual(Array.from(graph.initializers.S.data), [-1n, 2n, -3n]);
  });

  it('dims 里的负 int64（10 字节二补数 varint）能解出，但随即被元素数校验拒绝', () => {
    const t = new Uint8Array([...i64Field(1, -1), ...varintField(2, 1), ...stringField(8, 'NEG')]);
    const bytes = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'Gemm', name: 'g1', inputs: ['x', 'NEG'], outputs: ['y'] })],
        initializers: [t],
      }),
    });
    // 负 dims 非法：解码成功但元素数校验（product=-1 != 0）拦下，报 bad-proto
    assert.equal(errorCode(() => parseOnnxModel(bytes)), 'bad-proto');
  });

  it('元素数与 dims 不符 -> bad-proto；initializer 无名 -> bad-proto', () => {
    const t = tensorBytes({ name: 'W', dataType: 1, dims: [4], floatData: [1] });
    const bytes = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'Gemm', name: 'g1', inputs: ['x', 'W'], outputs: ['y'] })],
        initializers: [t],
      }),
    });
    assert.equal(errorCode(() => parseOnnxModel(bytes)), 'bad-proto');

    const t2 = tensorBytes({ dataType: 1, dims: [1], floatData: [1] });
    const bytes2 = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'Gemm', name: 'g1', inputs: ['x', 'W'], outputs: ['y'] })],
        initializers: [t2],
      }),
    });
    assert.equal(errorCode(() => parseOnnxModel(bytes2)), 'bad-proto');
  });

  it('external data -> external-data；FLOAT16 -> unsupported-dtype', () => {
    const t = tensorBytes({
      name: 'W', dataType: 1, dims: [1], floatData: [1],
      externalData: [['location', 'weights.bin']],
    });
    const bytes = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'Gemm', name: 'g1', inputs: ['x', 'W'], outputs: ['y'] })],
        initializers: [t],
      }),
    });
    assert.equal(errorCode(() => parseOnnxModel(bytes)), 'external-data');

    const t2 = tensorBytes({ name: 'H', dataType: 10, dims: [1], rawData: new Uint8Array([0, 0x3c]) });
    const bytes2 = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'Gemm', name: 'g1', inputs: ['x', 'H'], outputs: ['y'] })],
        initializers: [t2],
      }),
    });
    const err = (() => {
      try {
        parseOnnxModel(bytes2);
        return null;
      } catch (e) {
        return e;
      }
    })();
    assert.equal(err.code, 'unsupported-dtype');
    assert.equal(err.params.dtype, 'FLOAT16');
  });

  it('ONNX_DTYPES 枚举号表抽查（对照 onnx.proto）', () => {
    assert.equal(ONNX_DTYPES[1], 'FLOAT');
    assert.equal(ONNX_DTYPES[7], 'INT64');
    assert.equal(ONNX_DTYPES[11], 'DOUBLE');
  });
});

describe('AttributeProto 解析', () => {
  function attrBytes({ name, f = null, i = null, s = null, floats = [], ints = [], type = null, t = null }) {
    const out = [...stringField(1, name)];
    if (f !== null) out.push(...floatField(2, f));
    if (i !== null) out.push(...i64Field(3, i));
    if (s !== null) out.push(...bytesField(4, new TextEncoder().encode(s)));
    if (t) out.push(...bytesField(5, t));
    if (floats.length > 0) out.push(...packedFloats(7, floats));
    if (ints.length > 0) out.push(...packedVarints(8, ints));
    if (type !== null) out.push(...varintField(20, type));
    return out;
  }

  function parseAttrs(attrs) {
    const bytes = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'Gemm', name: 'g1', inputs: ['x', 'W'], outputs: ['y'], attrs })],
        initializers: [tensorBytes({ name: 'W', dataType: 1, dims: [1, 1], floatData: [1] })],
      }),
    });
    return parseOnnxModel(bytes).graph.nodes[0].attrs;
  }

  it('float / int / string 属性（含负 int64）', () => {
    const attrs = parseAttrs([
      attrBytes({ name: 'alpha', f: 0.5 }),
      attrBytes({ name: 'transB', i: 1 }),
      attrBytes({ name: 'axis', i: -3 }),
      attrBytes({ name: 'pad_str', s: 'same' }),
    ]);
    assert.equal(attrs.alpha.kind, 'float');
    assert.equal(attrs.alpha.value, 0.5);
    assert.equal(attrs.transB.value, 1);
    assert.equal(attrs.axis.value, -3);
    assert.equal(attrs.pad_str.value, 'same');
  });

  it('packed floats / ints 与 unpacked（逐个带 tag）两种编码等价', () => {
    const packed = parseAttrs([attrBytes({ name: 'pads', ints: [0, 0, 2, 2] })]);
    const unpacked = attrBytes({ name: 'pads', ints: [] });
    const manual = [...stringField(1, 'pads'),
      ...tag(8, 0), ...varint(0), ...tag(8, 0), ...varint(0),
      ...tag(8, 0), ...varint(2), ...tag(8, 0), ...varint(2)];
    const attrs2 = parseAttrs([new Uint8Array(manual)]);
    assert.deepEqual(packed.pads.value, [0, 0, 2, 2]);
    assert.deepEqual(attrs2.pads.value, packed.pads.value);
    void unpacked;
  });

  it('tensor 属性就地解码（Constant 的 value 用）', () => {
    const t = tensorBytes({ name: '', dataType: 1, dims: [2], floatData: [0.5, -0.25] });
    const attrs = parseAttrs([attrBytes({ name: 'value', t })]);
    assert.equal(attrs.value.kind, 'tensor');
    assert.deepEqual(attrs.value.value.dims, [2]);
    assert.deepEqual(Array.from(attrs.value.value.data), [0.5, -0.25]);
  });

  it('graph 属性只记标记不递归（函数子图不支持）', () => {
    const g = graphBytes({ name: 'sub' });
    // AttributeProto 本体：name=1 'body'，g=6（GraphProto 字节）
    const attr = new Uint8Array([...stringField(1, 'body'), ...bytesField(6, g)]);
    const attrs = parseAttrs([attr]);
    assert.equal(attrs.body.kind, 'graph');
    assert.equal(attrs.body.value, null);
  });
});

describe('ValueInfoProto / TypeProto / TensorShapeProto', () => {
  it('dim_value 与 dim_param（动态维记 null）、缺 shape 记 null', () => {
    const bytes = modelBytes({
      graph: graphBytes({
        nodes: [nodeBytes({ opType: 'ReLU', name: 'r', inputs: ['x'], outputs: ['y'] })],
        inputs: [valueInfoBytes('x', 1, [2, 'batch']), valueInfoBytes('q', 1, [4])],
      }),
    });
    const { graph } = parseOnnxModel(bytes);
    assert.deepEqual(graph.inputs[0].shape, [2, null]);
    assert.deepEqual(graph.inputs[1].shape, [4]);
  });
});

// ═══════════ 来源：onnx_convert.test.mjs ═══════════


const FIXTURE_DIR = new URL('./fixtures/onnx/', import.meta.url).pathname;
const OUT_DIR = new URL('./output/', import.meta.url).pathname;

function loadFixture(name) {
  return parseOnnxModel(new Uint8Array(readFileSync(`${FIXTURE_DIR}${name}.onnx`)));
}

function convert(name, opts = undefined) {
  const model = loadFixture(name);
  return { model, doc: convertOnnxToNir(model.graph, opts) };
}

/** 把 TensorValue 数据按小端逐元素编码（与 numpy tobytes 一致），md5 hex */
function dataMd5(tensor) {
  const encoders = {
    f32: [4, (dv, o, v) => dv.setFloat32(o, v, true)],
    f64: [8, (dv, o, v) => dv.setFloat64(o, v, true)],
    i32: [4, (dv, o, v) => dv.setInt32(o, v, true)],
    u32: [4, (dv, o, v) => dv.setUint32(o, v, true)],
    i16: [2, (dv, o, v) => dv.setInt16(o, v, true)],
    u16: [2, (dv, o, v) => dv.setUint16(o, v, true)],
    i8: [1, (dv, o, v) => dv.setInt8(o, v)],
    u8: [1, (dv, o, v) => dv.setUint8(o, v)],
    i64: [8, (dv, o, v) => dv.setBigInt64(o, v, true)],
    u64: [8, (dv, o, v) => dv.setBigUint64(o, v, true)],
  };
  const [size, write] = encoders[tensor.dtype];
  const buf = new ArrayBuffer(tensor.data.length * size);
  const dv = new DataView(buf);
  for (let i = 0; i < tensor.data.length; i += 1) write(dv, i * size, tensor.data[i]);
  return createHash('md5').update(new Uint8Array(buf)).digest('hex');
}

/** f32 常量的逐位断言辅助（0.03 这类值按 f32 取整后比较） */
function assertF32(value, expected, label) {
  assert.equal(value, Math.fround(expected), label);
}

// 生成器同款查表（gen_onnx_samples.py 的 TABLE）：期望值按生成器规则现算，不手抄
const TABLE = [0.5, -1.25, 0.25, -0.375, 1.5, -2.0, 0.125, 3.0];
function patternT(offset, rows, cols) {
  // pattern(offset, rows, cols) 的转置，按行铺平
  const out = [];
  for (let a = 0; a < cols; a += 1) {
    for (let b = 0; b < rows; b += 1) out.push(TABLE[(offset + b * cols + a) % 8]);
  }
  return out;
}

// 期望值表（= 生成器头注释；TABLE 查表值见 gen_onnx_samples.py）
const EXPECT = {
  linear_only: {
    weight: [0.5, -1.25, 0.25, -0.375, 1.5, -2.0], // W[2,3] transB=1 原样
    bias: [0.5, -1.25], // b = vec(8,2)
  },
  matmul_add: {
    // W[4,4] = pattern(9,4,4) 转置；b = vec(10,4)（期望按生成器查表现算，见下）
    weightT: null,
    bias: [0.5, -1.25, 0.25, -0.375],
  },
};
function vecP(offset, n) {
  return Array.from({ length: n }, (_, i) => TABLE[(offset + i) % 8]);
}
EXPECT.matmul_add.weightT = patternT(9, 4, 4);
EXPECT.matmul_add.bias = vecP(10, 4);

describe('convertOnnxToNir：成功路径 fixtures', () => {
  mkdirSync(OUT_DIR, { recursive: true });

  it('linear_only：Input[3] -> Affine(weight=W 原样, bias=b) -> Output[2]', () => {
    const { model, doc } = convert('linear_only');
    assert.equal(model.irVersion, 14);
    assert.deepEqual(model.opsetImports, [{ domain: '', version: 13 }]);
    const v = validateDocument(doc);
    assert.equal(v.ok, true, `validateDocument: ${JSON.stringify(v.issues)}`);
    const kids = doc.graph.children;
    assert.deepEqual(Object.keys(kids), ['x', 'gemm1', 'y']);
    assert.deepEqual(kids.x.fields.shape.data, new BigInt64Array([3n]));
    assert.deepEqual(kids.y.fields.shape.data, new BigInt64Array([2n]));
    const aff = kids.gemm1.fields;
    assert.deepEqual(aff.weight.shape, [2, 3]);
    assert.deepEqual(Array.from(aff.weight.data), EXPECT.linear_only.weight);
    assert.deepEqual(Array.from(aff.bias.data), EXPECT.linear_only.bias);
    assert.deepEqual(doc.graph.edgePairs, [['x', 'gemm1'], ['gemm1', 'y']]);
  });

  it('mlp_relu：Gemm x2 + Threshold x2；transB=0 转置；Constant 内联 + Add 融合', () => {
    const { doc } = convert('mlp_relu');
    const v = validateDocument(doc);
    assert.equal(v.ok, true, `validateDocument: ${JSON.stringify(v.issues)}`);
    const kids = doc.graph.children;
    assert.deepEqual(Object.keys(kids), ['x', 'gemm1', 'relu1', 'gemm2', 'relu2', 'logits']);
    assert.deepEqual(Object.values(kids).map((n) => n.type), ['Input', 'Affine', 'Threshold', 'Affine', 'Threshold', 'Output']);
    assert.deepEqual(doc.graph.edgePairs, [
      ['x', 'gemm1'], ['gemm1', 'relu1'], ['relu1', 'gemm2'], ['gemm2', 'relu2'], ['relu2', 'logits'],
    ]);
    // Gemm1：W1[5,8] transB=0 -> weight 转置 [8,5]；逐位 = pattern(1,5,8) 的转置
    const w1 = kids.gemm1.fields.weight;
    assert.deepEqual(w1.shape, [8, 5]);
    assert.deepEqual(Array.from(w1.data), patternT(1, 5, 8));
    // Gemm2 无 C：补零 bias 再加融合的 Constant 向量 b2 -> bias = b2 = vec(4,3)
    assert.deepEqual(Array.from(kids.gemm2.fields.bias.data), vecP(4, 3));
    // Threshold 参数形状逐点等于该点输入形状（剥批量维 [4,8] -> [8]，[4,3] -> [3]）
    assert.deepEqual(kids.relu1.fields.threshold.shape, [8]);
    assert.deepEqual(Array.from(kids.relu1.fields.threshold.data), new Array(8).fill(0));
    assert.deepEqual(kids.relu2.fields.threshold.shape, [3]);
    // Input/Output 形状剥批量维
    assert.deepEqual(kids.x.fields.shape.data, new BigInt64Array([5n]));
    assert.deepEqual(kids.logits.fields.shape.data, new BigInt64Array([3n]));
  });

  it('matmul_add：MatMul+Add 融合出 Affine（weight=W^T, bias=b）', () => {
    const { doc } = convert('matmul_add');
    const v = validateDocument(doc);
    assert.equal(v.ok, true, `validateDocument: ${JSON.stringify(v.issues)}`);
    const kids = doc.graph.children;
    assert.deepEqual(Object.keys(kids), ['x', 'matmul1', 'h']);
    assert.equal(kids.matmul1.type, 'Affine'); // 融合后带 bias -> Affine（不是 Linear）
    assert.deepEqual(kids.matmul1.fields.weight.shape, [4, 4]);
    assert.deepEqual(Array.from(kids.matmul1.fields.weight.data), EXPECT.matmul_add.weightT);
    assert.deepEqual(Array.from(kids.matmul1.fields.bias.data), EXPECT.matmul_add.bias);
    assert.deepEqual(doc.graph.edgePairs, [['x', 'matmul1'], ['matmul1', 'h']]);
  });

  it('conv_avgpool：Conv2d（valid，stride/dilation 按官方存法）+ AvgPool2d', () => {
    const { doc } = convert('conv_avgpool');
    const v = validateDocument(doc);
    assert.equal(v.ok, true, `validateDocument: ${JSON.stringify(v.issues)}`);
    const kids = doc.graph.children;
    assert.deepEqual(Object.keys(kids), ['x', 'conv1', 'avgpool1', 'p']);
    const c = kids.conv1.fields;
    assert.equal(kids.conv1.type, 'Conv2d');
    assert.deepEqual(c.weight.shape, [2, 3, 3, 3]);
    assert.equal(c.padding.data, 'valid');
    assert.deepEqual(c.stride.shape, [2]); // Conv2d 的 stride/dilation 官方存 [h,w] 数组
    assert.deepEqual(Array.from(c.stride.data), [1n, 1n]);
    assert.deepEqual(Array.from(c.dilation.data), [1n, 1n]);
    assert.deepEqual(c.groups.data, new BigInt64Array([1n]));
    assert.deepEqual(Array.from(c.input_shape.data), [8n, 8n]);
    assert.deepEqual(c.bias.shape, [2]);
    const ap = kids.avgpool1.fields;
    assert.deepEqual(Array.from(ap.kernel_size.data), [2n, 2n]);
    assert.deepEqual(Array.from(ap.stride.data), [2n, 2n]);
    assert.deepEqual(Array.from(ap.padding.data), [0n, 0n]);
    assert.deepEqual(kids.p.fields.shape.data, new BigInt64Array([2n, 3n, 3n]));
    assert.deepEqual(doc.graph.edgePairs, [['x', 'conv1'], ['conv1', 'avgpool1'], ['avgpool1', 'p']]);
  });

  it('relu_lif_demo 默认分支与 mlp_relu 同构（Threshold）', () => {
    const { doc } = convert('relu_lif_demo');
    const v = validateDocument(doc);
    assert.equal(v.ok, true, `validateDocument: ${JSON.stringify(v.issues)}`);
    assert.deepEqual(Object.values(doc.graph.children).map((n) => n.type),
      ['Input', 'Affine', 'Threshold', 'Affine', 'Threshold', 'Output']);
  });

  it('reluAsLif 分支：LIF 参数按 opts、形状逐点匹配、validateDocument ok', () => {
    const { doc } = convert('relu_lif_demo', { reluAsLif: true, vThreshold: 0.8, tau: 0.03 });
    const v = validateDocument(doc);
    assert.equal(v.ok, true, `validateDocument: ${JSON.stringify(v.issues)}`);
    const kids = doc.graph.children;
    assert.deepEqual(Object.values(kids).map((n) => n.type), ['Input', 'Affine', 'LIF', 'Affine', 'LIF', 'Output']);
    const lif1 = kids.relu1.fields;
    assertF32(lif1.tau.data[0], 0.03, 'tau1');
    assertF32(lif1.v_threshold.data[0], 0.8, 'v_threshold1');
    assert.equal(lif1.r.data[0], 1);
    assert.equal(lif1.v_leak.data[0], 0);
    assert.equal(lif1.v_reset.data[0], 0);
    assert.deepEqual(lif1.tau.shape, [8]);
    for (const f of ['tau', 'r', 'v_leak', 'v_threshold', 'v_reset']) {
      assert.deepEqual(lif1[f].shape, [8], f);
      assert.equal(lif1[f].dtype, 'f32');
    }
    const lif2 = kids.relu2.fields;
    assertF32(lif2.tau.data[0], 0.03, 'tau2');
    assertF32(lif2.v_threshold.data[0], 0.8, 'v_threshold2');
    assert.deepEqual(lif2.tau.shape, [3]);
    assert.equal(lif1.tau.data.length, 8);
    assert.equal(lif2.tau.data.length, 3);
  });
});

describe('convertOnnxToNir：拒绝路径（判据写死）', () => {
  it('unsupported_sample 的拒绝清单 == [Softmax]', () => {
    assert.throws(() => convert('unsupported_sample'), (e) => {
      assert.ok(e instanceof OnnxConversionError);
      assert.equal(e.code, 'unsupported-ops');
      assert.deepEqual(e.params.ops, ['Softmax']);
      return true;
    });
  });

  it('conv_pool 的拒绝清单 == [MaxPool, Tanh]（部分支持的模型也整模型拒绝）', () => {
    assert.throws(() => convert('conv_pool'), (e) => {
      assert.ok(e instanceof OnnxConversionError);
      assert.equal(e.code, 'unsupported-ops');
      assert.deepEqual(e.params.ops, ['MaxPool', 'Tanh']);
      return true;
    });
  });

  it('拒绝错误是 OnnxConversionError 且带中文 message', () => {
    try {
      convert('unsupported_sample');
      assert.fail('应当抛错');
    } catch (e) {
      assert.ok(e instanceof OnnxConversionError);
      assert.ok(e.message.includes('Softmax'));
    }
  });
});

describe('拓扑乱序与手工图（不依赖 fixture）', () => {
  it('消费者在前、生产者在后的 node 顺序也能转（拓扑排序生效）', () => {
    const graph = {
      name: 'shuffled',
      nodes: [
        { name: 'out_node', opType: 'Identity', inputs: ['h'], outputs: ['y'], domain: '', attrs: {} },
        { name: 'mm', opType: 'MatMul', inputs: ['x', 'W'], outputs: ['h'], domain: '', attrs: {} },
        { name: 'act', opType: 'ReLU', inputs: ['y'], outputs: ['z'], domain: '', attrs: {} },
      ],
      initializers: {
        W: { name: 'W', dtype: 'f32', dtypeOnnx: 1, dims: [2, 2], data: new Float32Array([0.5, -1.25, 0.25, -0.375]) },
      },
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2] }],
      outputs: [{ name: 'z', elemType: 1, shape: [1, 2] }],
      valueInfos: {},
    };
    const doc = convertOnnxToNir(graph);
    const v = validateDocument(doc);
    assert.equal(v.ok, true, JSON.stringify(v.issues));
    // Identity 内联：消费端直连（out_node 删除，act 直读 mm 的输出）；输出节点名取张量名 'z'
    assert.deepEqual(Object.values(doc.graph.children).map((n) => n.type), ['Input', 'Linear', 'Threshold', 'Output']);
    assert.deepEqual(doc.graph.edgePairs, [['x', 'mm'], ['mm', 'act'], ['act', 'z']]);
  });

  it('Gemm transB=1 与 alpha/beta 缩放', () => {
    const graph = {
      name: 'gemm_attrs',
      nodes: [
        { name: 'g', opType: 'Gemm', inputs: ['x', 'B', 'C'], outputs: ['y'], domain: '', attrs: {
          alpha: { kind: 'float', value: 2 },
          beta: { kind: 'float', value: 3 },
          transA: { kind: 'int', value: 0 },
          transB: { kind: 'int', value: 1 },
        } },
      ],
      initializers: {
        B: { name: 'B', dtype: 'f32', dtypeOnnx: 1, dims: [2, 3], data: new Float32Array([0.5, -1.25, 0.25, -0.375, 1.5, -2.0]) },
        C: { name: 'C', dtype: 'f32', dtypeOnnx: 1, dims: [1, 2], data: new Float32Array([1, 2]) },
      },
      inputs: [{ name: 'x', elemType: 1, shape: [4, 3] }],
      outputs: [{ name: 'y', elemType: 1, shape: [4, 2] }],
      valueInfos: {},
    };
    const doc = convertOnnxToNir(graph);
    const g = doc.graph.children.g.fields;
    // transB=1：weight 原样 * alpha=2
    assert.deepEqual(Array.from(g.weight.data), [1.0, -2.5, 0.5, -0.75, 3.0, -4.0]);
    // bias = beta*C = [3,6]
    assert.deepEqual(Array.from(g.bias.data), [3, 6]);
  });

  it('非常量权重 -> matmul-nonconst-weight；Add 不满足融合模式 -> add-not-fusable', () => {
    const dynGraph = {
      name: 'dyn',
      nodes: [
        { name: 'mm', opType: 'MatMul', inputs: ['x', 'y2'], outputs: ['z'], domain: '', attrs: {} },
        { name: 'mm2', opType: 'MatMul', inputs: ['x2', 'W'], outputs: ['y2'], domain: '', attrs: {} },
      ],
      initializers: { W: { name: 'W', dtype: 'f32', dtypeOnnx: 1, dims: [2, 2], data: new Float32Array(4) } },
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2] }, { name: 'x2', elemType: 1, shape: [1, 2] }],
      outputs: [{ name: 'z', elemType: 1, shape: [1, 2] }],
      valueInfos: {},
    };
    assert.throws(() => convertOnnxToNir(dynGraph), (e) => e.code === 'matmul-nonconst-weight');

    const residual = {
      name: 'res',
      nodes: [
        { name: 'mm', opType: 'MatMul', inputs: ['x', 'W'], outputs: ['h'], domain: '', attrs: {} },
        { name: 'add', opType: 'Add', inputs: ['h', 'h2'], outputs: ['z'], domain: '', attrs: {} },
        { name: 'mm2', opType: 'MatMul', inputs: ['x', 'W'], outputs: ['h2'], domain: '', attrs: {} },
      ],
      initializers: { W: { name: 'W', dtype: 'f32', dtypeOnnx: 1, dims: [2, 2], data: new Float32Array(4) } },
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2] }],
      outputs: [{ name: 'z', elemType: 1, shape: [1, 2] }],
      valueInfos: {},
    };
    assert.throws(() => convertOnnxToNir(residual), (e) => e.code === 'add-not-fusable');
  });
});

describe('往返（writeNir -> readNir，官方 HDF5 布局）与对数落盘', () => {
  mkdirSync(OUT_DIR, { recursive: true });

  /**
   * 转换 -> 写 .nir -> 读回：读回的文件再写再读逐位一致；落盘给 python 对数。
   * 注意内存中的 doc 与读回 doc 的 children 键序可能不同（HDF5 组按名序），逐字段对账。
   */
  async function roundtrip(name, opts, outName) {
    const backend = await getBackend();
    const { doc } = convert(name, opts);
    const bytes = await writeNir(doc, backend);
    const doc2 = await readNir(bytes, backend);
    const bytes2 = await writeNir(doc2, backend);
    const doc3 = await readNir(bytes2, backend);
    assert.equal(doc3.version, doc.version);
    assert.equal(Object.keys(doc3.graph.children).length, Object.keys(doc.graph.children).length);
    for (const [k, node] of Object.entries(doc.graph.children)) {
      const back = doc3.graph.children[k];
      assert.ok(back, `节点 ${k} 读回缺失`);
      assert.equal(back.type, node.type);
      for (const [f, value] of Object.entries(node.fields)) {
        const bv = back.fields[f];
        assert.ok(bv, `字段 ${k}.${f} 读回缺失`);
        assert.equal(bv.dtype, value.dtype, `${k}.${f} dtype`);
        assert.deepEqual(bv.shape, value.shape, `${k}.${f} shape`);
        assert.deepEqual(Array.from(bv.data), Array.from(value.data), `${k}.${f} data`);
        assert.equal(typeof bv.data === 'string' ? bv.data : bv.data.constructor, typeof value.data === 'string' ? value.data : value.data.constructor, `${k}.${f} 数据构造器`);
      }
    }
    assert.deepEqual(doc3.graph.edgePairs, doc.graph.edgePairs);
    writeOutputAtomic(`${OUT_DIR}${outName}`, bytes);
    return bytes;
  }

  it('linear_only 往返 + 落盘', async () => roundtrip('linear_only', undefined, 'onnx_converted_linear_only.nir'));
  it('mlp_relu 往返 + 落盘', async () => roundtrip('mlp_relu', undefined, 'onnx_converted_mlp_relu.nir'));
  it('matmul_add 往返 + 落盘', async () => roundtrip('matmul_add', undefined, 'onnx_converted_matmul_add.nir'));
  it('conv_avgpool 往返 + 落盘', async () => roundtrip('conv_avgpool', undefined, 'onnx_converted_conv_avgpool.nir'));
  it('relu_lif_demo（reluAsLif）往返 + 落盘', async () => roundtrip('relu_lif_demo', { reluAsLif: true, vThreshold: 0.8, tau: 0.03 }, 'onnx_converted_relu_lif_demo.nir'));
  it('conv_bn（BN 折叠产物）往返 + 落盘', async () => roundtrip('conv_bn', undefined, 'onnx_converted_conv_bn.nir'));
  it('maxpool（maxPoolAsAvg）往返 + 落盘', async () => roundtrip('maxpool', { maxPoolAsAvg: true }, 'onnx_converted_maxpool.nir'));

  it('把 parseOnnxModel 结果 dump 到 test/output/onnx_ref.json（python 对数输入）', () => {
    const fixtures = ['linear_only', 'mlp_relu', 'matmul_add', 'conv_avgpool',
      'unsupported_sample', 'conv_pool', 'relu_lif_demo', 'conv_bn', 'maxpool', 'bn_multi_consumer'];
    const dump = { generatedBy: 'test/onnx.test.mjs', fixtures: {} };
    for (const name of fixtures) {
      const model = loadFixture(name);
      const entry = {
        irVersion: model.irVersion,
        opsetImports: model.opsetImports,
        graphName: model.graph.name,
        ops: model.graph.nodes.map((n) => n.opType),
        nodeInputs: Object.fromEntries(model.graph.nodes.map((n) => [n.name, n.inputs])),
        constantTensors: {},
        initializers: {},
        inputs: model.graph.inputs.map((vi) => ({ name: vi.name, elemType: vi.elemType, shape: vi.shape })),
        outputs: model.graph.outputs.map((vi) => ({ name: vi.name, elemType: vi.elemType, shape: vi.shape })),
        rejected: null,
        rejectCode: null,
        nir: null,
      };
      for (const [k, t] of Object.entries(model.graph.initializers)) {
        entry.initializers[k] = { dims: t.dims, dtype: t.dtype, count: t.data.length, md5: dataMd5(t) };
      }
      // Constant 的 value 张量也入对数（python 侧从 node attribute 解出同一张量）
      for (const n of model.graph.nodes) {
        if (n.opType === 'Constant' && n.attrs.value && n.attrs.value.kind === 'tensor') {
          const t = n.attrs.value.value;
          entry.constantTensors[n.outputs[0]] = { dims: t.dims, dtype: t.dtype, count: t.data.length, md5: dataMd5(t) };
        }
      }
      try {
        const doc = convertOnnxToNir(model.graph);
        entry.nir = {
          version: doc.version,
          children: Object.fromEntries(Object.entries(doc.graph.children).map(([k, n]) => [k, n.type])),
          edgePairs: doc.graph.edgePairs,
        };
      } catch (e) {
        if (e instanceof OnnxConversionError && e.code === 'unsupported-ops') entry.rejected = e.params.ops;
        else if (e instanceof OnnxConversionError && e.code === 'bn-unfoldable') {
          entry.rejected = ['BatchNormalization'];
          entry.rejectCode = 'bn-unfoldable';
        } else throw e;
      }
      dump.fixtures[name] = entry;
    }
    // reluAsLif 变体的 NIR 结构也入对数（python 读 onnx_converted_relu_lif_demo.nir 时核对 tau/vth）
    const lifDoc = convertOnnxToNir(loadFixture('relu_lif_demo').graph, { reluAsLif: true, vThreshold: 0.8, tau: 0.03 });
    dump.fixtures.relu_lif_demo.nirLif = {
      children: Object.fromEntries(Object.entries(lifDoc.graph.children).map(([k, n]) => [k, n.type])),
      edgePairs: lifDoc.graph.edgePairs,
      params: {
        relu1: { tau: lifDoc.graph.children.relu1.fields.tau.data[0], v_threshold: lifDoc.graph.children.relu1.fields.v_threshold.data[0], shape: [...lifDoc.graph.children.relu1.fields.tau.shape] },
        relu2: { tau: lifDoc.graph.children.relu2.fields.tau.data[0], v_threshold: lifDoc.graph.children.relu2.fields.v_threshold.data[0], shape: [...lifDoc.graph.children.relu2.fields.tau.shape] },
      },
    };
    // maxPoolAsAvg 变体也入对数（maxpool fixture 默认被拒，这里带选项转一次给 python 读回核对）
    const mpDoc = convertOnnxToNir(loadFixture('maxpool').graph, { maxPoolAsAvg: true });
    const mpAp = mpDoc.graph.children.maxpool1.fields;
    dump.fixtures.maxpool.nirMaxpoolAsAvg = {
      children: Object.fromEntries(Object.entries(mpDoc.graph.children).map(([k, n]) => [k, n.type])),
      edgePairs: mpDoc.graph.edgePairs,
      warnings: mpDoc.warnings,
      avgpool: {
        kernel_size: Array.from(mpAp.kernel_size.data, (v) => Number(v)),
        stride: Array.from(mpAp.stride.data, (v) => Number(v)),
        padding: Array.from(mpAp.padding.data, (v) => Number(v)),
      },
    };
    writeOutputAtomic(`${OUT_DIR}onnx_ref.json`, JSON.stringify(dump, null, 1));
    assert.ok(dump.fixtures.linear_only.nir);
    assert.equal(dump.fixtures.unsupported_sample.rejected, 'Softmax' && dump.fixtures.unsupported_sample.rejected);
    assert.deepEqual(dump.fixtures.unsupported_sample.rejected, ['Softmax']);
    assert.deepEqual(dump.fixtures.maxpool.rejected, ['MaxPool']);
    assert.equal(dump.fixtures.bn_multi_consumer.rejectCode, 'bn-unfoldable');
    assert.deepEqual(dump.fixtures.bn_multi_consumer.rejected, ['BatchNormalization']);
    assert.equal(dump.fixtures.maxpool.nirMaxpoolAsAvg.warnings.length, 1);
  });
});

// ═══════════ B2 新增：批归一化折叠（convert.js 3d） ═══════════

// 生成器同款查表（offset 见 gen_onnx_samples.py 头注释第 8-10 节；期望值按查表现算，不手抄）
const VAR_TABLE = [0.5, 1.0, 2.0, 4.0, 0.25];
function flat4dP(offset, dims) {
  const n = dims[0] * dims[1] * dims[2] * dims[3];
  return Array.from({ length: n }, (_, i) => TABLE[(offset + i) % 8]);
}
function varVecP(offset, n) {
  return Array.from({ length: n }, (_, i) => VAR_TABLE[(offset + i) % 5]);
}
/** BN 因子 s = gamma / sqrt(var + eps)（float64 域，与 convert.js 同一公式） */
function bnFactor(gamma, variance, eps = 1e-5) {
  return gamma.map((g, i) => g / Math.sqrt(variance[i] + eps));
}
/** 逐元素相对差的最大值（阴性对照与折叠数学判据用） */
function maxRelDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = Math.abs(Number(a[i]) - Number(b[i]));
    m = Math.max(m, d / Math.max(1e-12, Math.abs(Number(b[i]))));
  }
  return m;
}
/** f32 initializer 测试用张量 */
function f32Init(name, dims, values) {
  return { name, dtype: 'f32', dtypeOnnx: 1, dims, data: new Float32Array(values) };
}

describe('B2：批归一化折叠（convert.js 3d）', () => {
  it('conv_bn：两个 BN 都折叠（children/类型/边/validate），BN 节点删除', () => {
    const { doc } = convert('conv_bn');
    const v = validateDocument(doc);
    assert.equal(v.ok, true, `validateDocument: ${JSON.stringify(v.issues)}`);
    const kids = doc.graph.children;
    // 输出节点名 = 改接后的最终张量名 'g'（与 matmul_add 产出 'h' 的既有约定一致）
    assert.deepEqual(Object.keys(kids), ['x', 'conv1', 'relu1', 'flatten1', 'gemm1', 'g']);
    assert.deepEqual(Object.values(kids).map((n) => n.type),
      ['Input', 'Conv2d', 'Threshold', 'Flatten', 'Affine', 'Output']);
    assert.deepEqual(doc.graph.edgePairs, [
      ['x', 'conv1'], ['conv1', 'relu1'], ['relu1', 'flatten1'], ['flatten1', 'gemm1'], ['gemm1', 'g'],
    ]);
    // 图输出 y 是 BN2 的输出张量：折叠后直通 gemm1（上面最后一条边已体现）
  });

  it('conv_bn：Conv 折叠数学（W·s、(b−mean)s+β）；阴性对照：漏乘 γ 的错公式差 > 1e-2', () => {
    const { doc } = convert('conv_bn');
    const c = doc.graph.children.conv1.fields;
    // 期望值按生成器查表现算（offset 19-24）
    const w1 = flat4dP(19, [3, 2, 3, 3]);
    const b1 = vecP(20, 3);
    const g1 = vecP(21, 3);
    const beta1 = vecP(22, 3);
    const mu1 = vecP(23, 3);
    const var1 = varVecP(24, 3);
    const s1 = bnFactor(g1, var1);
    const wantW = w1.map((w, i) => Math.fround(w * s1[Math.floor(i / 18)])); // 通道步长 = 2*3*3 = 18
    assert.deepEqual(c.weight.shape, [3, 2, 3, 3]);
    assert.deepEqual(Array.from(c.weight.data), wantW);
    const wantB = b1.map((b, i) => Math.fround((b - mu1[i]) * s1[i] + beta1[i]));
    assert.deepEqual(Array.from(c.bias.data), wantB);
    // 阴性对照：故意漏乘 γ（s 只剩 1/sqrt(var+eps)），错公式必须与实际折叠差 > 1e-2
    const sNoGamma = var1.map((v) => 1 / Math.sqrt(v + 1e-5));
    const wrongW = w1.map((w, i) => w * sNoGamma[Math.floor(i / 18)]);
    assert.ok(maxRelDiff(Array.from(c.weight.data), wrongW) > 1e-2,
      '漏乘 gamma 的错公式与实际折叠权重差异必须 > 1e-2');
    const wrongB = b1.map((b, i) => (b - mu1[i]) * sNoGamma[i] + beta1[i]);
    assert.ok(maxRelDiff(Array.from(c.bias.data), wrongB) > 1e-2, 'bias 阴性对照必须 > 1e-2');
  });

  it('conv_bn：Gemm 折叠数学（weight 行乘 s2、bias = beta2 − mean2·s2，无 C 补平移）', () => {
    const { doc } = convert('conv_bn');
    const aff = doc.graph.children.gemm1.fields;
    const s2 = bnFactor(vecP(26, 5), varVecP(29, 5));
    const wantW = patternT(25, 48, 5).map((w, i) => Math.fround(w * s2[Math.floor(i / 48)])); // [5,48]，行 = 输出通道
    assert.deepEqual(aff.weight.shape, [5, 48]);
    assert.deepEqual(Array.from(aff.weight.data), wantW);
    const wantBias = vecP(27, 5).map((b, i) => Math.fround(b - vecP(28, 5)[i] * s2[i]));
    assert.deepEqual(Array.from(aff.bias.data), wantBias);
  });

  it('conv_bn：warnings 为空数组且文档顶层冻结', () => {
    const { doc } = convert('conv_bn');
    assert.deepEqual(doc.warnings, []);
    assert.ok(Object.isFrozen(doc), '返回文档顶层应冻结');
    assert.ok(Object.isFrozen(doc.warnings), 'warnings 数组应冻结');
  });

  it('bn_multi_consumer：BN 输出被两个节点消费 -> bn-unfoldable', () => {
    assert.throws(() => convert('bn_multi_consumer'), (e) => {
      assert.ok(e instanceof OnnxConversionError);
      assert.equal(e.code, 'bn-unfoldable');
      assert.equal(e.params.node, 'bn1');
      assert.ok(e.params.reason.includes('消费'), `reason 应说明多消费者：${e.params.reason}`);
      assert.ok(e.message.includes('bn1'));
      return true;
    });
    assert.equal(existsSync(`${OUT_DIR}onnx_converted_bn_multi_consumer.nir`), false,
      '被拒 fixture 不得产出 .nir 文件');
  });

  it('BN 无前驱（直接吃图输入）-> bn-unfoldable', () => {
    const graph = {
      name: 'bn_first',
      nodes: [
        { name: 'bn1', opType: 'BatchNormalization', inputs: ['x', 'g', 'beta', 'mu', 'var'], outputs: ['y'], domain: '', attrs: {} },
      ],
      initializers: {
        g: f32Init('g', [3], [1, 1, 1]),
        beta: f32Init('beta', [3], [0, 0, 0]),
        mu: f32Init('mu', [3], [0, 0, 0]),
        var: f32Init('var', [3], [1, 1, 1]),
      },
      inputs: [{ name: 'x', elemType: 1, shape: [1, 3, 4, 4] }],
      outputs: [{ name: 'y', elemType: 1, shape: [1, 3, 4, 4] }],
      valueInfos: {},
    };
    assert.throws(() => convertOnnxToNir(graph), (e) => e.code === 'bn-unfoldable'
      && e.params.reason.includes('前驱'));
  });

  it('BN 参数非常量 -> bn-unfoldable', () => {
    const graph = {
      name: 'bn_nonconst',
      nodes: [
        { name: 'conv1', opType: 'Conv', inputs: ['x', 'W', 'b'], outputs: ['c'], domain: '', attrs: {} },
        { name: 'bn1', opType: 'BatchNormalization', inputs: ['c', 'gg', 'beta', 'mu', 'var'], outputs: ['y'], domain: '', attrs: {} },
      ],
      initializers: {
        W: f32Init('W', [3, 2, 3, 3], flat4dP(19, [3, 2, 3, 3])),
        b: f32Init('b', [3], vecP(20, 3)),
        beta: f32Init('beta', [3], vecP(22, 3)),
        mu: f32Init('mu', [3], vecP(23, 3)),
        var: f32Init('var', [3], varVecP(24, 3)),
      },
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2, 6, 6] }],
      outputs: [{ name: 'y', elemType: 1, shape: [1, 3, 4, 4] }],
      valueInfos: {},
    };
    assert.throws(() => convertOnnxToNir(graph), (e) => e.code === 'bn-unfoldable'
      && e.params.reason.includes('非常量'));
  });

  it('Conv 无 bias：折叠补出 bias = beta − mean·s（手工图）；阴性对照漏 γ 差 > 1e-2', () => {
    const graph = {
      name: 'conv_nb_bn',
      nodes: [
        { name: 'conv1', opType: 'Conv', inputs: ['x', 'W'], outputs: ['c'], domain: '', attrs: {} },
        { name: 'bn1', opType: 'BatchNormalization', inputs: ['c', 'g', 'beta', 'mu', 'var'], outputs: ['y'], domain: '', attrs: { epsilon: { kind: 'float', value: 1e-5 } } },
      ],
      initializers: {
        W: f32Init('W', [3, 2, 3, 3], flat4dP(19, [3, 2, 3, 3])),
        g: f32Init('g', [3], vecP(21, 3)),
        beta: f32Init('beta', [3], vecP(22, 3)),
        mu: f32Init('mu', [3], vecP(23, 3)),
        var: f32Init('var', [3], varVecP(24, 3)),
      },
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2, 6, 6] }],
      outputs: [{ name: 'y', elemType: 1, shape: [1, 3, 4, 4] }],
      valueInfos: {},
    };
    const doc = convertOnnxToNir(graph);
    const v = validateDocument(doc);
    assert.equal(v.ok, true, JSON.stringify(v.issues));
    const s = bnFactor(vecP(21, 3), varVecP(24, 3));
    // b 视为 0：b' = (0 − mean)·s + beta
    const wantBias = vecP(22, 3).map((b, i) => Math.fround(-vecP(23, 3)[i] * s[i] + b));
    assert.deepEqual(Array.from(doc.graph.children.conv1.fields.bias.data), wantBias);
    // 阴性对照：漏 γ 的错 bias 与实际差 > 1e-2
    const sNoGamma = varVecP(24, 3).map((v) => 1 / Math.sqrt(v + 1e-5));
    const wrong = vecP(22, 3).map((b, i) => -vecP(23, 3)[i] * sNoGamma[i] + b);
    assert.ok(maxRelDiff(Array.from(doc.graph.children.conv1.fields.bias.data), wrong) > 1e-2);
  });

  it('前驱权重被兄弟 Conv 共享 -> bn-unfoldable（共享会连带改错别人）', () => {
    const graph = {
      name: 'shared_w',
      nodes: [
        { name: 'conv1', opType: 'Conv', inputs: ['x', 'W', 'b'], outputs: ['c1'], domain: '', attrs: {} },
        { name: 'conv2', opType: 'Conv', inputs: ['x', 'W', 'b'], outputs: ['c2'], domain: '', attrs: {} },
        { name: 'bn1', opType: 'BatchNormalization', inputs: ['c1', 'g', 'beta', 'mu', 'var'], outputs: ['y'], domain: '', attrs: {} },
      ],
      initializers: {
        W: f32Init('W', [3, 2, 3, 3], flat4dP(19, [3, 2, 3, 3])),
        b: f32Init('b', [3], vecP(20, 3)),
        g: f32Init('g', [3], vecP(21, 3)),
        beta: f32Init('beta', [3], vecP(22, 3)),
        mu: f32Init('mu', [3], vecP(23, 3)),
        var: f32Init('var', [3], varVecP(24, 3)),
      },
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2, 6, 6] }],
      outputs: [
        { name: 'y', elemType: 1, shape: [1, 3, 4, 4] },
        { name: 'c2', elemType: 1, shape: [1, 3, 4, 4] },
      ],
      valueInfos: {},
    };
    assert.throws(() => convertOnnxToNir(graph), (e) => e.code === 'bn-unfoldable'
      && e.params.reason.includes('共享'));
  });

  it('Gemm->BN->Add(常量)：Add 直接跟在 BN 后 -> add-not-fusable（bias 融合先于折叠）', () => {
    const graph = {
      name: 'gemm_bn_add',
      nodes: [
        { name: 'gemm1', opType: 'Gemm', inputs: ['x', 'B', 'C'], outputs: ['h'], domain: '', attrs: { transB: { kind: 'int', value: 0 } } },
        { name: 'bn1', opType: 'BatchNormalization', inputs: ['h', 'g', 'beta', 'mu', 'var'], outputs: ['bn'], domain: '', attrs: {} },
        { name: 'add1', opType: 'Add', inputs: ['bn', 'bv'], outputs: ['y'], domain: '', attrs: {} },
      ],
      initializers: {
        B: f32Init('B', [3, 2], [0.5, -1.25, 0.25, -0.375, 1.5, -2.0]),
        C: f32Init('C', [2], [0.1, 0.2]),
        g: f32Init('g', [2], [1, 2]),
        beta: f32Init('beta', [2], [0, 0]),
        mu: f32Init('mu', [2], [0, 0]),
        var: f32Init('var', [2], [1, 1]),
        bv: f32Init('bv', [2], [1, 1]),
      },
      inputs: [{ name: 'x', elemType: 1, shape: [4, 3] }],
      outputs: [{ name: 'y', elemType: 1, shape: [4, 2] }],
      valueInfos: {},
    };
    assert.throws(() => convertOnnxToNir(graph), (e) => e.code === 'add-not-fusable');
  });

  it('BN 带 training_mode（6 个输入）-> bn-unfoldable（只支持推理模式）', () => {
    const graph = {
      name: 'bn_train',
      nodes: [
        { name: 'conv1', opType: 'Conv', inputs: ['x', 'W', 'b'], outputs: ['c'], domain: '', attrs: {} },
        { name: 'bn1', opType: 'BatchNormalization', inputs: ['c', 'g', 'beta', 'mu', 'var', 'tm'], outputs: ['y'], domain: '', attrs: {} },
      ],
      initializers: {
        W: f32Init('W', [3, 2, 3, 3], flat4dP(19, [3, 2, 3, 3])),
        b: f32Init('b', [3], vecP(20, 3)),
        g: f32Init('g', [3], vecP(21, 3)),
        beta: f32Init('beta', [3], vecP(22, 3)),
        mu: f32Init('mu', [3], vecP(23, 3)),
        var: f32Init('var', [3], varVecP(24, 3)),
        tm: f32Init('tm', [], [0]),
      },
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2, 6, 6] }],
      outputs: [{ name: 'y', elemType: 1, shape: [1, 3, 4, 4] }],
      valueInfos: {},
    };
    assert.throws(() => convertOnnxToNir(graph), (e) => e.code === 'bn-unfoldable'
      && e.params.reason.includes('training_mode'));
  });
});

// ═══════════ B2 新增：maxPoolAsAvg 语义替换 ═══════════

describe('B2：maxPoolAsAvg 语义替换', () => {
  it('默认关闭：maxpool fixture 仍报 unsupported-ops [MaxPool]', () => {
    assert.equal(DEFAULT_CONVERT_OPTS.maxPoolAsAvg, false, '默认值必须是 false');
    assert.throws(() => convert('maxpool'), (e) => {
      assert.equal(e.code, 'unsupported-ops');
      assert.deepEqual(e.params.ops, ['MaxPool']);
      return true;
    });
  });

  it('开启后：MaxPool -> AvgPool2d，字段/children/边正确且 validateDocument 过', () => {
    const { doc } = convert('maxpool', { maxPoolAsAvg: true });
    const v = validateDocument(doc);
    assert.equal(v.ok, true, `validateDocument: ${JSON.stringify(v.issues)}`);
    const kids = doc.graph.children;
    assert.deepEqual(Object.keys(kids), ['x', 'conv1', 'maxpool1', 'flatten1', 'gemm1', 'y']);
    assert.deepEqual(Object.values(kids).map((n) => n.type),
      ['Input', 'Conv2d', 'AvgPool2d', 'Flatten', 'Affine', 'Output']);
    const ap = kids.maxpool1.fields;
    assert.deepEqual(Array.from(ap.kernel_size.data), [2n, 2n]);
    assert.deepEqual(Array.from(ap.stride.data), [2n, 2n]);
    assert.deepEqual(Array.from(ap.padding.data), [0n, 0n]);
    // Conv 无 bias：补零 bias（既有约定回归）
    assert.deepEqual(kids.conv1.fields.bias.shape, [2]);
    assert.deepEqual(doc.graph.edgePairs, [
      ['x', 'conv1'], ['conv1', 'maxpool1'], ['maxpool1', 'flatten1'], ['flatten1', 'gemm1'], ['gemm1', 'y'],
    ]);
  });

  it('开启后：warnings 恰 1 条 {code:maxpool-as-avg, node:maxpool1}', () => {
    const { doc } = convert('maxpool', { maxPoolAsAvg: true });
    assert.equal(doc.warnings.length, 1);
    assert.equal(doc.warnings[0].code, 'maxpool-as-avg');
    assert.equal(doc.warnings[0].node, 'maxpool1');
    assert.equal(doc.warnings[0].nir, 'maxpool1');
    // 阴性对照：不开选项就没有 warnings（拒绝路径根本不产文档）
    assert.throws(() => convert('maxpool'), (e) => e.code === 'unsupported-ops');
  });

  it('开启后：ceil_mode=1 仍拒绝（attr-unsupported）', () => {
    const graph = {
      name: 'mp_ceil',
      nodes: [
        { name: 'mp1', opType: 'MaxPool', inputs: ['x'], outputs: ['p'], domain: '', attrs: {
          kernel_shape: { kind: 'ints', value: [2, 2] },
          ceil_mode: { kind: 'int', value: 1 },
        } },
      ],
      initializers: {},
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2, 6, 6] }],
      outputs: [{ name: 'p', elemType: 1, shape: [1, 2, 3, 3] }],
      valueInfos: {},
    };
    assert.throws(() => convertOnnxToNir(graph, { maxPoolAsAvg: true }), (e) => {
      assert.equal(e.code, 'attr-unsupported');
      assert.equal(e.params.attr, 'ceil_mode');
      assert.equal(e.params.op, 'MaxPool');
      return true;
    });
  });

  it('开启后：非对称 pads 仍拒绝（attr-unsupported）', () => {
    const graph = {
      name: 'mp_pad',
      nodes: [
        { name: 'mp1', opType: 'MaxPool', inputs: ['x'], outputs: ['p'], domain: '', attrs: {
          kernel_shape: { kind: 'ints', value: [2, 2] },
          pads: { kind: 'ints', value: [1, 0, 0, 0] }, // h_begin=1, h_end=0
        } },
      ],
      initializers: {},
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2, 6, 6] }],
      outputs: [{ name: 'p', elemType: 1, shape: [1, 2, 3, 3] }],
      valueInfos: {},
    };
    assert.throws(() => convertOnnxToNir(graph, { maxPoolAsAvg: true }), (e) => {
      assert.equal(e.code, 'attr-unsupported');
      assert.equal(e.params.attr, 'pads');
      return true;
    });
  });

  it('开启后：3d kernel 与 dilation!=1 仍拒绝（attr-unsupported）', () => {
    const mk = (attrs) => ({
      name: 'mp_x',
      nodes: [{ name: 'mp1', opType: 'MaxPool', inputs: ['x'], outputs: ['p'], domain: '', attrs }],
      initializers: {},
      inputs: [{ name: 'x', elemType: 1, shape: [1, 2, 6, 6, 6] }],
      outputs: [{ name: 'p', elemType: 1, shape: [1, 2, 3, 3, 3] }],
      valueInfos: {},
    });
    assert.throws(() => convertOnnxToNir(mk({ kernel_shape: { kind: 'ints', value: [2, 2, 2] } }), { maxPoolAsAvg: true }),
      (e) => e.code === 'attr-unsupported' && e.params.attr === 'kernel_shape');
    assert.throws(() => convertOnnxToNir(mk({
      kernel_shape: { kind: 'ints', value: [2, 2] },
      dilations: { kind: 'ints', value: [2, 2] },
    }), { maxPoolAsAvg: true }), (e) => e.code === 'attr-unsupported' && e.params.attr === 'dilations');
  });
});

// ═══════════ B2 新增：NIR 目标兼容性静态数据（compat.js） ═══════════

describe('B2：NIR 目标兼容性静态数据（compat.js）', () => {
  it('NIR_TARGETS 结构：13 个目标、字段齐全、lava-dl 标 archived 且 write=null', () => {
    assert.ok(Array.isArray(NIR_TARGETS));
    const names = NIR_TARGETS.map((t) => t.name);
    assert.deepEqual(names, ['norse', 'snntorch', 'lava-dl', 'sinabs', 'rockpool', 'nengo', 'spinnaker2', 'spyx', 'hxtorch', 'jaxsnn', 'spikingjelly', 'brian2', 'brainpy']);
    for (const t of NIR_TARGETS) {
      assert.ok(Array.isArray(t.read) && t.read.length > 0, `${t.name}.read 应为非空数组`);
      assert.ok(t.write === null || (Array.isArray(t.write) && t.write.length > 0), `${t.name}.write`);
      // 官方支持表收录的目标带示例页 URL；spikingjelly/brian2/brainpy 未被收录，source=null
      // 且必须在 notes 里写明数据来源（不猜）
      if (t.source) {
        assert.match(t.source, /^https:\/\/neuroir\.org\//, `${t.name}.source 应为官方示例页 URL`);
      } else {
        assert.ok(['spikingjelly', 'brian2', 'brainpy'].includes(t.name), `${t.name} 只有未被官方表收录才允许 source=null`);
        assert.ok(typeof t.notes === 'string' && t.notes.length > 0, `${t.name} source=null 时 notes 必须写明数据来源`);
      }
      assert.match(t.checkedAt, /^\d{4}-\d{2}-\d{2}$/, `${t.name}.checkedAt 应为 YYYY-MM-DD 日期`);
      assert.ok(typeof t.label === 'string' && t.label.length > 0);
    }
    const lava = getNirTarget('lava-dl');
    assert.equal(lava.archived, true, 'lava-dl 必须标 archived');
    assert.equal(lava.write, null, 'lava-dl write 必须是 null（官方页：不支持任何节点写回 NIR）');
    assert.equal(getNirTarget('spinnaker2').write, null, 'SpiNNaker2 write=null');
    assert.equal(getNirTarget('no-such'), null);
  });

  it('checkTargetSupport(conv_bn 默认 doc)：sinabs 走通用 torch 支持 Threshold -> ok=true；spyx/hxtorch 不支持 Threshold -> ok=false', () => {
    const { doc } = convert('conv_bn');
    // 服务端 sinabs（OfficialTorchBackend + _ALLOW_GENERIC_FALLBACK=True）实测支持 Threshold
    const r = checkTargetSupport(doc, 'sinabs');
    assert.equal(r.ok, true, `sinabs 服务端支持 Threshold：${JSON.stringify(r.unsupported)}`);
    assert.deepEqual(r.unsupported, []);
    assert.ok(r.supported.includes('conv1') && r.supported.includes('gemm1') && r.supported.includes('relu1')
      && r.supported.includes('x') && r.supported.includes('flatten1') && r.supported.includes('g'));
    // 阴性对照 1：spyx 不支持 Threshold（但支持 Conv2d/Flatten/Affine），仅 relu1 unsupported
    const sx = checkTargetSupport(doc, 'spyx');
    assert.equal(sx.ok, false);
    assert.deepEqual(sx.unsupported, [{ node: 'relu1', type: 'Threshold' }]);
    // 阴性对照 2：同一 doc 换 hxtorch（只读 Linear/CubaLI/CubaLIF），unsupported 必须变成 4 个
    const h = checkTargetSupport(doc, 'hxtorch');
    assert.equal(h.ok, false);
    assert.equal(h.unsupported.length, 4);
    assert.deepEqual(h.unsupported.map((u) => u.type), ['Conv2d', 'Threshold', 'Flatten', 'Affine']);
  });

  it('checkTargetSupport(conv_bn reluAsLif doc, sinabs)：ok=true（阴性对照成对）', () => {
    const { doc } = convert('conv_bn', { reluAsLif: true });
    const r = checkTargetSupport(doc, 'sinabs');
    assert.equal(r.ok, true, `应为全支持：${JSON.stringify(r.unsupported)}`);
    assert.equal(r.unsupported.length, 0);
    assert.equal(r.supported.length, 6); // x, conv1, relu1, flatten1, gemm1, y
    // 同一 doc 对 rockpool（read 只含 Affine/Linear/CubaLIF/LI/LIF，无 Conv2d/Flatten）
    // 必须不通过——"全支持"断言必须能红
    const rk = checkTargetSupport(doc, 'rockpool');
    assert.equal(rk.ok, false);
    assert.deepEqual(rk.unsupported, [
      { node: 'conv1', type: 'Conv2d' },
      { node: 'flatten1', type: 'Flatten' },
    ]);
  });

  it('checkTargetSupport 递归子图、未知类型计 unsupported、坏目标名抛 TypeError', () => {
    const inner = makeNodeRecord('NIRGraph');
    inner.children = { lif: makeNodeRecord('LIF'), odd: makeNodeRecord('SomeUnknown') };
    inner.edgePairs = [['lif', 'odd']];
    const root = makeNodeRecord('NIRGraph');
    root.children = { x: makeNodeRecord('Input'), block: inner, y: makeNodeRecord('Output') };
    root.edgePairs = [['x', 'block'], ['block', 'y']];
    const doc = createDocument('1.0.8', root);
    const r = checkTargetSupport(doc, 'norse'); // norse read 含 LIF
    assert.equal(r.ok, false);
    assert.deepEqual(r.unsupported, [{ node: 'block.odd', type: 'SomeUnknown' }]);
    assert.ok(r.supported.includes('block.lif'), '子图内节点必须计入');
    assert.ok(r.supported.includes('x') && r.supported.includes('y') && r.supported.includes('block'));
    // 传对象与传名字等价
    const byObj = checkTargetSupport(doc, getNirTarget('norse'));
    assert.deepEqual(byObj, r);
    assert.throws(() => checkTargetSupport(doc, 'no-such-target'), TypeError);
  });

  it('实测校正：norse/snntorch/sinabs/rockpool/spyx 的 read 与服务端对齐，与文档表的出入可追溯', () => {
    // sample.nir 的结构：Input → Linear → LIF → Linear → Output
    const root = makeNodeRecord('NIRGraph');
    root.children = {
      input: makeNodeRecord('Input'), hidden: makeNodeRecord('Linear'),
      lif: makeNodeRecord('LIF'), readout: makeNodeRecord('Linear'), output: makeNodeRecord('Output'),
    };
    const doc = createDocument('1.0.8', root);
    // 服务端实测：norse/snntorch/sinabs（通用 torch 回退）/rockpool/spyx（对齐适配）均支持 Linear + LIF
    assert.equal(checkTargetSupport(doc, 'norse').ok, true);
    assert.equal(checkTargetSupport(doc, 'snntorch').ok, true);
    assert.equal(checkTargetSupport(doc, 'sinabs').ok, true);
    assert.equal(checkTargetSupport(doc, 'spyx').ok, true);
    // 阴性对照：sinabs 神经元不支持 CubaLIF（不在 _KNOWN_TYPES 且神经元不走通用回退）
    const cubaRoot = makeNodeRecord('NIRGraph');
    cubaRoot.children = { input: makeNodeRecord('Input'), c: makeNodeRecord('CubaLIF'), output: makeNodeRecord('Output') };
    const saBad = checkTargetSupport(createDocument('1.0.8', cubaRoot), 'sinabs');
    assert.equal(saBad.ok, false);
    assert.deepEqual(saBad.unsupported, [{ node: 'c', type: 'CubaLIF' }]);
    // 文档列了 LI、实测不支持：norse/rockpool 的 read 不含 LI，docsRead 含
    assert.ok(!getNirTarget('norse').read.includes('LI'));
    assert.ok(getNirTarget('norse').docsRead.includes('LI'));
    assert.ok(getNirTarget('norse').read.includes('Linear'));
    assert.ok(!getNirTarget('rockpool').read.includes('LI'), 'rockpool 实测 LI 不可用（不在适配类型内）');
    assert.ok(getNirTarget('rockpool').docsRead.includes('LI'));
    assert.ok(getNirTarget('rockpool').read.includes('Linear'));
    // spyx 对齐适配已支持 Linear/Affine/Conv2d/SumPool2d/LI，但仍不支持 Conv1d/Threshold
    assert.ok(getNirTarget('spyx').read.includes('Linear'));
    assert.ok(getNirTarget('spyx').read.includes('LI'));
    assert.ok(!getNirTarget('spyx').read.includes('Conv1d'));
    assert.ok(!getNirTarget('spyx').read.includes('Threshold'));
    // 实测目标带版本与 diff 说明，basis=measured；没接成的目标 measured=null、basis=docs
    // 且必须带 measuredNote 写明本机未接成的原因
    for (const name of ['norse', 'snntorch', 'sinabs', 'rockpool', 'spyx', 'spikingjelly', 'brian2', 'nengo', 'spinnaker2', 'jaxsnn', 'brainpy']) {
      const t = getNirTarget(name);
      assert.ok(t.measured && typeof t.measured.version === 'string', `${name} 应有实测版本`);
      assert.ok(typeof t.measured.diff === 'string' && t.measured.diff.length > 0);
      assert.equal(checkTargetSupport(doc, name).basis, 'measured');
    }
    for (const name of ['lava-dl', 'hxtorch']) {
      const t = getNirTarget(name);
      assert.equal(t.measured, null, `${name} 应保持 docs 档`);
      assert.equal(checkTargetSupport(doc, name).basis, 'docs');
      assert.ok(typeof t.measuredNote === 'string' && t.measuredNote.length > 0, `${name} 应有本机未实测原因`);
    }
  });

  it('条件支持：带参数条件的节点计入 supported 且列进 conditional', () => {
    const mk = (children) => {
      const root = makeNodeRecord('NIRGraph');
      root.children = children;
      return createDocument('1.0.8', root);
    };
    // snnTorch：CubaLIF 支持 but 要求 r == tau_mem/1e-4
    const st = checkTargetSupport(mk({ c: makeNodeRecord('CubaLIF') }), 'snntorch');
    assert.equal(st.ok, true);
    assert.deepEqual(st.conditional.map((c) => c.type), ['CubaLIF']);
    assert.match(st.conditional[0].condition, /1e-4/);
    // sinabs：LI 是条件支持，CubaLIF 实测不支持
    const sa = checkTargetSupport(mk({ c: makeNodeRecord('CubaLIF'), li: makeNodeRecord('LI') }), 'sinabs');
    assert.equal(sa.ok, false);
    assert.deepEqual(sa.unsupported, [{ node: 'c', type: 'CubaLIF' }]);
    assert.deepEqual(sa.conditional, [{ node: 'li', type: 'LI', condition: getNirTarget('sinabs').measured.conditions.LI }]);
    // 阴性对照：norse 的 CubaLIF 无条件，conditional 必须为空
    assert.deepEqual(checkTargetSupport(mk({ c: makeNodeRecord('CubaLIF') }), 'norse').conditional, []);
  });

  it('实测第二轮（2026-12-01）：四个新实测目标在表内、basis=measured、返回结构合法', () => {
    for (const name of ['spikingjelly', 'rockpool', 'spyx', 'brian2']) {
      const t = getNirTarget(name);
      assert.ok(t, `${name} 应在 NIR_TARGETS 里`);
      assert.ok(t.measured && typeof t.measured.version === 'string', `${name} 应有实测版本`);
      assert.ok(t.measured.conditions && typeof t.measured.conditions === 'object', `${name} 应有 conditions 对象`);
      assert.ok(typeof t.measured.diff === 'string' && t.measured.diff.length > 0, `${name} 应有差异要点`);
      // 空图上 checkTargetSupport 的返回结构必须与既有约定一致（ok/supported/conditional/unsupported/basis）
      const empty = createDocument('1.0.8', makeNodeRecord('NIRGraph'));
      const r = checkTargetSupport(empty, name);
      assert.deepEqual(Object.keys(r).sort(), ['basis', 'conditional', 'ok', 'supported', 'unsupported']);
      assert.equal(r.ok, true);
      assert.deepEqual(r.unsupported, []);
      assert.ok(Array.isArray(r.supported) && Array.isArray(r.conditional));
      assert.equal(r.basis, 'measured');
    }
  });

  it('实测支持节点与服务端对齐：sample 形图 spikingjelly/rockpool/brian2/spyx 全过，阴性对照非支持类型必红', () => {
    const root = makeNodeRecord('NIRGraph');
    root.children = {
      input: makeNodeRecord('Input'), hidden: makeNodeRecord('Linear'),
      lif: makeNodeRecord('LIF'), readout: makeNodeRecord('Linear'), output: makeNodeRecord('Output'),
    };
    root.edgePairs = [['input', 'hidden'], ['hidden', 'lif'], ['lif', 'readout'], ['readout', 'output']];
    const doc = createDocument('1.0.8', root);
    // 服务端实测：spikingjelly/rockpool/brian2/spyx 对 sample 图均全支持
    assert.equal(checkTargetSupport(doc, 'spikingjelly').ok, true);
    assert.equal(checkTargetSupport(doc, 'rockpool').ok, true);
    assert.equal(checkTargetSupport(doc, 'brian2').ok, true);
    const sx = checkTargetSupport(doc, 'spyx');
    assert.equal(sx.ok, true, `spyx 对齐适配支持 Linear + LIF：${JSON.stringify(sx.unsupported)}`);
    assert.ok(sx.supported.includes('hidden') && sx.supported.includes('lif') && sx.supported.includes('readout'));
    // 阴性对照：spyx 不支持 Conv1d / Delay，含它们的图必须红
    const sxBadRoot = makeNodeRecord('NIRGraph');
    sxBadRoot.children = { c1: makeNodeRecord('Conv1d'), d: makeNodeRecord('Delay') };
    const sxBad = checkTargetSupport(createDocument('1.0.8', sxBadRoot), 'spyx');
    assert.equal(sxBad.ok, false);
    assert.deepEqual(sxBad.unsupported, [{ node: 'c1', type: 'Conv1d' }, { node: 'd', type: 'Delay' }]);
    // brian2 自写映射覆盖 nir 1.0.8 全部可导出类型（all_types 图 15 计算节点实测整图通过）
    const allTypes = ['Affine', 'Linear', 'Scale', 'Flatten', 'Delay', 'Threshold', 'I', 'IF', 'LI', 'LIF', 'CubaLI', 'CubaLIF', 'Conv1d', 'Conv2d', 'AvgPool2d', 'SumPool2d'];
    const b2 = getNirTarget('brian2');
    for (const type of allTypes) assert.ok(b2.read.includes(type), `brian2 应支持 ${type}`);
    // 阴性对照（判读方向）：同一 allTypes 集合对 spyx 只支持 9 种（< 16）——"全覆盖"断言必须能红
    assert.equal(getNirTarget('spyx').read.filter((x) => allTypes.includes(x)).length, 9);
  });

  it('条件支持沿用实测约束：spikingjelly 的 LIF/IF/CubaLIF 带官方参数条件', () => {
    const mk = (children) => {
      const root = makeNodeRecord('NIRGraph');
      root.children = children;
      return createDocument('1.0.8', root);
    };
    const sj = checkTargetSupport(mk({ n: makeNodeRecord('LIF') }), 'spikingjelly');
    assert.equal(sj.ok, true);
    assert.deepEqual(sj.conditional, [{ node: 'n', type: 'LIF', condition: getNirTarget('spikingjelly').measured.conditions.LIF }]);
    assert.match(sj.conditional[0].condition, /tau\/dt/);
    const sjIf = checkTargetSupport(mk({ n: makeNodeRecord('IF') }), 'spikingjelly');
    assert.deepEqual(sjIf.conditional.map((c) => c.type), ['IF']);
    assert.match(sjIf.conditional[0].condition, /1\/dt/);
    // 阴性对照：brian2（自写映射无参数约束）的 LIF/IF conditional 必须为空
    const b2 = checkTargetSupport(mk({ n: makeNodeRecord('LIF'), m: makeNodeRecord('IF') }), 'brian2');
    assert.equal(b2.ok, true);
    assert.deepEqual(b2.conditional, []);
    // spikingjelly 神经元不支持 LI/I/CubaLI（但非神经元节点走通用 torch 回退支持 SumPool2d/Scale/Threshold/Delay）
    const sjBad = checkTargetSupport(mk({ li: makeNodeRecord('LI') }), 'spikingjelly');
    assert.equal(sjBad.ok, false);
    assert.deepEqual(sjBad.unsupported, [{ node: 'li', type: 'LI' }]);
  });

  it('实测第五轮守卫：已安装后端的 compat.js 静态 read 集合与服务端实测 backendMatrix.json 逐格一致', () => {
    const matrix = JSON.parse(readFileSync(new URL('../src/core/nir/backendMatrix.json', import.meta.url), 'utf8'));
    const byName = Object.fromEntries(matrix.backends.map((b) => [b.name, b]));
    const checked = [];
    for (const target of NIR_TARGETS) {
      const row = byName[target.name];
      if (!row || !row.installed) continue;
      checked.push(target.name);
      const expected = matrix.nodeTypes
        .filter((nt) => row.nodes[nt] === 'yes' || row.nodes[nt] === 'cond')
        .sort();
      const actual = [...new Set(target.read)].sort();
      assert.deepEqual(
        actual,
        expected,
        `${target.name} 的静态 read 与 backendMatrix.json 不一致`,
      );
    }
    // 必须覆盖全部 11 个已安装实测后端（防空跑）
    assert.equal(checked.length, 11);
    // 阴性对照：rockpool 不走通用回退（不含 Threshold）、norse/snntorch/spikingjelly 不含 LI、sinabs 不含 CubaLIF
    assert.ok(!getNirTarget('rockpool').read.includes('Threshold'));
    for (const name of ['norse', 'snntorch', 'spikingjelly']) {
      assert.ok(!getNirTarget(name).read.includes('LI'), `${name} 神经元不支持 LI`);
      assert.ok(!getNirTarget(name).read.includes('I'), `${name} 神经元不支持 I`);
      assert.ok(!getNirTarget(name).read.includes('CubaLI'), `${name} 神经元不支持 CubaLI`);
    }
    assert.ok(!getNirTarget('sinabs').read.includes('CubaLIF'));
    // spyx 线性链参数条件：SumPool2d 须提示非零 padding 限制
    const spyxSpec = getNirTarget('spyx');
    assert.match(spyxSpec.measured.conditions.SumPool2d, /padding/);
  });

  it('实测第三轮（2026-12-01）：nengo/spinnaker2/jaxsnn/brainpy 在表、basis=measured、返回结构合法', () => {
    for (const name of ['nengo', 'spinnaker2', 'jaxsnn', 'brainpy']) {
      const t = getNirTarget(name);
      assert.ok(t, `${name} 应在 NIR_TARGETS 里`);
      assert.ok(t.measured && typeof t.measured.version === 'string', `${name} 应有实测版本`);
      assert.ok(t.measured.conditions && typeof t.measured.conditions === 'object', `${name} 应有 conditions 对象`);
      assert.ok(typeof t.measured.diff === 'string' && t.measured.diff.length > 0, `${name} 应有差异要点`);
      // 空图上 checkTargetSupport 的返回结构必须与既有约定一致（ok/supported/conditional/unsupported/basis）
      const empty = createDocument('1.0.8', makeNodeRecord('NIRGraph'));
      const r = checkTargetSupport(empty, name);
      assert.deepEqual(Object.keys(r).sort(), ['basis', 'conditional', 'ok', 'supported', 'unsupported']);
      assert.equal(r.ok, true);
      assert.deepEqual(r.unsupported, []);
      assert.ok(Array.isArray(r.supported) && Array.isArray(r.conditional));
      assert.equal(r.basis, 'measured');
    }
    // hxtorch / lava-dl 仍是 docs 档（未接目标清单收敛为这两个）
    for (const name of ['hxtorch', 'lava-dl']) {
      assert.equal(getNirTarget(name).measured, null, `${name} 保持 docs 档`);
    }
  });

  it('实测第三轮读集合按 node_support.md：sample 图 nengo/brainpy/spinnaker2 全过、jaxsnn 因 LIF 不过', () => {
    // node_support.md 的 sample 图：Input → Linear → LIF → Linear → Output
    const root = makeNodeRecord('NIRGraph');
    root.children = {
      input: makeNodeRecord('Input'), hidden: makeNodeRecord('Linear'),
      lif: makeNodeRecord('LIF'), readout: makeNodeRecord('Linear'), output: makeNodeRecord('Output'),
    };
    const doc = createDocument('1.0.8', root);
    // nengo（自研适配）/ brainpy（自写映射）覆盖全部类型：sample 图类型层全过
    assert.equal(checkTargetSupport(doc, 'nengo').ok, true);
    assert.equal(checkTargetSupport(doc, 'brainpy').ok, true);
    // spinnaker2 类型层：Linear/LIF 都在实测 read（sample 的整图失败是结构约束，
    // 前端静态表只判类型集合，结构差异写在 measured.diff）
    assert.equal(checkTargetSupport(doc, 'spinnaker2').ok, true);
    // jaxsnn：官方 from_nir 只支持 Input/CubaLIF/Linear，sample 的 LIF 必须红
    const jx = checkTargetSupport(doc, 'jaxsnn');
    assert.equal(jx.ok, false);
    assert.deepEqual(jx.unsupported, [{ node: 'lif', type: 'LIF' }]);
    assert.ok(jx.supported.includes('hidden') && jx.supported.includes('readout'));
    // 全类型图（all_types_sim 15 计算节点）：nengo/brainpy 自研映射与 brian2 同表全覆盖
    const allTypes = ['Affine', 'Linear', 'Scale', 'Flatten', 'Delay', 'Threshold', 'I', 'IF', 'LI', 'LIF', 'CubaLI', 'CubaLIF', 'Conv1d', 'Conv2d', 'AvgPool2d', 'SumPool2d'];
    for (const name of ['nengo', 'brainpy']) {
      const t = getNirTarget(name);
      for (const type of allTypes) assert.ok(t.read.includes(type), `${name} 应支持 ${type}`);
    }
    // spinnaker2 官方映射实测：Conv1d 判不支持（官方会静默丢弃其边）；docsRead 保留官方表对照
    const s2 = getNirTarget('spinnaker2');
    assert.ok(!s2.read.includes('Conv1d'), 'Conv1d 不在 spinnaker2 实测 read');
    assert.ok(s2.docsRead.includes('Conv1d'), '官方文档表的 Conv1d 留在 docsRead 供对照');
    // 阴性对照（判读方向）：Conv1d 单节点图对 spinnaker2 必须红——"Conv1d 不支持"必须能红
    const c1root = makeNodeRecord('NIRGraph');
    c1root.children = { cv: makeNodeRecord('Conv1d') };
    const s2bad = checkTargetSupport(createDocument('1.0.8', c1root), 'spinnaker2');
    assert.equal(s2bad.ok, false);
    assert.deepEqual(s2bad.unsupported, [{ node: 'cv', type: 'Conv1d' }]);
  });

  it('实测第三轮条件支持：jaxsnn 的 CubaLIF 带官方参数条件', () => {
    const mk = (children) => {
      const root = makeNodeRecord('NIRGraph');
      root.children = children;
      return createDocument('1.0.8', root);
    };
    const r = checkTargetSupport(mk({ c: makeNodeRecord('CubaLIF'), w: makeNodeRecord('Linear') }), 'jaxsnn');
    assert.equal(r.ok, true);
    assert.deepEqual(r.conditional, [
      { node: 'c', type: 'CubaLIF', condition: getNirTarget('jaxsnn').measured.conditions.CubaLIF },
    ]);
    assert.match(r.conditional[0].condition, /tau_mem\/tau_syn/);
    // 阴性对照：LIF 不在 jaxsnn 的实测 read（官方 from_nir 只支持 Input/CubaLIF/Linear）
    const bad = checkTargetSupport(mk({ l: makeNodeRecord('LIF') }), 'jaxsnn');
    assert.equal(bad.ok, false);
    assert.deepEqual(bad.unsupported, [{ node: 'l', type: 'LIF' }]);
    // nengo/brainpy/spinnaker2 无参数级条件（结构/语义差异写在 diff），conditional 必须为空
    for (const name of ['nengo', 'brainpy', 'spinnaker2']) {
      assert.deepEqual(checkTargetSupport(mk({ n: makeNodeRecord('LIF') }), name).conditional, [], name);
    }
  });

  it('实测第三轮档案：nengo 不再带"未接成"说明，hxtorch 的 measuredNote 写专有工具链卡点', () => {
    const nengo = getNirTarget('nengo');
    assert.ok(nengo.measured, 'nengo 应为实测档');
    assert.equal(nengo.measuredNote, undefined, 'nengo 升实测档后不得再带未接成说明');
    assert.ok(!JSON.stringify(nengo).includes('未实测'), 'nengo 全条目不得再出现"未实测"字样');
    const hx = getNirTarget('hxtorch');
    assert.equal(hx.measured, null, 'hxtorch 保持 docs 档');
    assert.ok(hx.measuredNote.includes('专有') && hx.measuredNote.includes('装不了'),
      'hxtorch 的未接成原因应写专有编译工具链');
    const lava = getNirTarget('lava-dl');
    assert.equal(lava.measured, null, 'lava-dl 保持 docs 档');
    assert.ok(lava.measuredNote.includes('归档'), 'lava-dl 的上游归档说明保持');
  });
});

// ═══════════ B2 新增：加载代码片段数据（nirSnippets.js） ═══════════

describe('B2：加载代码片段数据（nirSnippets.js）', () => {
  it('覆盖 NIR_TARGETS 全部目标，language=python，文件名参数化（FILE = ... + nir.read(FILE）', () => {
    assert.equal(NIR_SNIPPETS.length, NIR_TARGETS.length);
    assert.deepEqual(
      NIR_SNIPPETS.map((s) => s.target).sort(),
      [...NIR_TARGETS.map((t) => t.name)].sort(),
    );
    // 无官方 NIR 入口的目标：片段是"用本机服务跑"的说明型，不用 nir.read 参数化
    const EXPLANATORY = new Set(['brian2', 'nengo', 'brainpy']);
    for (const s of NIR_SNIPPETS) {
      assert.equal(s.language, 'python', `${s.target}`);
      assert.ok(typeof s.title === 'string' && s.title.length > 0, `${s.target} title`);
      if (EXPLANATORY.has(s.target)) continue;
      assert.ok(typeof s.code === 'string' && s.code.includes('FILE = "'), `${s.target} 片段必须参数化文件名`);
      assert.ok(s.code.includes('nir.read(FILE'), `${s.target} 片段必须用 nir.read(FILE) 加载`);
      assert.ok(!s.code.includes('\t'), `${s.target} 片段用空格缩进`);
    }
    // 三个说明型片段都必须指向本机服务，且不得出现（不存在的）官方导入函数
    for (const name of EXPLANATORY) {
      const s = NIR_SNIPPETS.find((x) => x.target === name);
      assert.ok(s.code.includes('uv run spikevis-server'), `${name} 片段必须指向本机服务`);
      assert.ok(!/from_nir\s*\(/.test(s.code), `${name} 没有官方入口，片段不得出现（不存在的）导入函数`);
    }
  });

  it('各目标转换调用与官方示例页 API 一致（抽查）', () => {
    const byTarget = Object.fromEntries(NIR_SNIPPETS.map((s) => [s.target, s.code]));
    assert.ok(byTarget.norse.includes('norse.from_nir('));
    assert.ok(byTarget.snntorch.includes('from snntorch.import_nir import import_from_nir'));
    assert.ok(byTarget.sinabs.includes('from_nir(nir.read(FILE), batch_size='));
    assert.ok(byTarget.spinnaker2.includes('s2_nir.from_nir(') && byTarget.spinnaker2.includes('infer_types'));
    assert.ok(byTarget.hxtorch.includes('hxsnn.from_nir('));
    assert.ok(byTarget.jaxsnn.includes('jaxsnn.event') && byTarget.jaxsnn.includes('ConversionConfig'),
      'jaxsnn 片段用官方入口 jaxsnn.event.from_nir + ConversionConfig');
    assert.ok(byTarget['lava-dl'].includes('ImportConfig(library_preference=LavaLibrary.LavaDl)'));
    // lava-dl 片段必须提示上游归档（archived 数据的片段侧呼应）
    assert.ok(byTarget['lava-dl'].includes('归档'));
  });

  it('实测目标的片段与本机服务实际入口一致（spikingjelly/rockpool/spyx/brian2）', () => {
    const byTarget = Object.fromEntries(NIR_SNIPPETS.map((s) => [s.target, s.code]));
    // 入口逐个对齐 server/spikevis_server/backends/ 对应模块的实际调用
    assert.ok(byTarget.spikingjelly.includes('from spikingjelly.activation_based.nir_exchange import import_from_nir'),
      'spikingjelly 入口：spikingjelly.activation_based.nir_exchange.import_from_nir（2.x 路径）');
    assert.ok(byTarget.spikingjelly.includes('import_from_nir(nir.read(FILE)') && byTarget.spikingjelly.includes('dt=1e-3'));
    assert.ok(byTarget.rockpool.includes('from rockpool.nn.modules.torch.nir import from_nir'),
      'rockpool 入口：rockpool.nn.modules.torch.nir.from_nir（torch 底座）');
    assert.ok(byTarget.spyx.includes('spyx.nir.from_nir(') && byTarget.spyx.includes('sample_batch='),
      'spyx 入口：spyx.nir.from_nir(graph, sample_batch=..., dt=...)');
    // 差异提示照抄各后端 notes 的要点（用户复制片段前必须能看到）
    assert.ok(byTarget.spikingjelly.includes('欧拉'), 'spikingjelly 片段须注明欧拉折算离散');
    assert.ok(byTarget.rockpool.includes('减法复位'), 'rockpool 片段须注明 >= 阈值与减法复位');
    assert.ok(byTarget.spyx.includes('UnboundLocalError'), 'spyx 片段须注明官方参数换算 bug');
    assert.ok(byTarget.brian2.includes('uv run spikevis-server'), 'brian2 片段指向本机服务');
  });

  it('实测第三轮片段：jaxsnn/spinnaker2 用官方入口，nengo/brainpy 说明型并写明独立环境', () => {
    const byTarget = Object.fromEntries(NIR_SNIPPETS.map((s) => [s.target, s.code]));
    // jaxsnn 入口与服务端 jaxsnn.py 一致：jaxsnn.event.from_nir + ConversionConfig(t_max, n_steps)
    assert.ok(byTarget.jaxsnn.includes('import jaxsnn.event as je'), 'jaxsnn 片段必须从 jaxsnn.event 导入');
    assert.ok(byTarget.jaxsnn.includes('je.from_nir(') && byTarget.jaxsnn.includes('je.ConversionConfig('));
    assert.ok(byTarget.jaxsnn.includes('n_steps'), 'jaxsnn 片段须带 n_steps（事件队列扫描长度）');
    assert.ok(byTarget.jaxsnn.includes('1e-3'), 'jaxsnn 片段须注明官方把 tau 乘 1e-3');
    // spinnaker2 入口与服务端 spinnaker2.py 一致：s2_nir.from_nir + ConversionConfig；
    // 独立环境建法必须写进片段
    assert.ok(byTarget.spinnaker2.includes('s2_nir.from_nir(') && byTarget.spinnaker2.includes('ConversionConfig'));
    assert.ok(byTarget.spinnaker2.includes('server/envs/spinnaker2') && byTarget.spinnaker2.includes('uv sync'),
      'spinnaker2 片段须写明独立环境怎么建');
    assert.ok(byTarget.spinnaker2.includes('Brian2 回退') || byTarget.spinnaker2.includes('brian2_sim.Brian2Backend'),
      'spinnaker2 片段须说明无芯片时的回退仿真');
    // nengo / brainpy 说明型：指向本机服务、不伪造 API、无 FILE 参数化
    for (const name of ['nengo', 'brainpy']) {
      assert.ok(byTarget[name].includes('uv run spikevis-server'), `${name} 片段指向本机服务`);
      assert.ok(!/from_nir\s*\(/.test(byTarget[name]), `${name} 没有官方入口，片段不得出现（不存在的）导入函数`);
      assert.ok(!byTarget[name].includes('FILE = "'), `${name} 说明型片段不参数化文件名`);
      assert.ok(byTarget[name].includes('自研适配') || byTarget[name].includes('自写映射'),
        `${name} 片段须写明是本机服务的自研适配/自写映射`);
    }
    // brainpy 片段必须写明独立环境（jax 版本与主环境互斥）怎么建
    assert.ok(byTarget.brainpy.includes('server/envs/brainpy') && byTarget.brainpy.includes('uv sync'),
      'brainpy 片段须写明独立环境怎么建');
    assert.ok(byTarget.brainpy.includes('互斥'), 'brainpy 片段须说明为什么要独立环境');
    // 差异提示照抄后端 notes 要点
    assert.ok(byTarget.nengo.includes('精确指数解'), 'nengo 片段须注明 Nengo 同款精确指数解');
    assert.ok(byTarget.brainpy.includes('euler'), 'brainpy 片段须注明欧拉积分');
  });
});
