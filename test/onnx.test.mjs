/**
 * ONNX 导入线测试（Q1 清理合并）：proto 自解码 + 图转换。
 * 来源（按节顺序）：onnx_proto.test.mjs + onnx_convert.test.mjs
 * 无改名、无去重。
 * 用例与断言自旧文件逐字保留（含输出产物路径）；import 按模块并集去重。
 */



import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { parseOnnxModel, WireReader, ONNX_DTYPES, isOnnxConversionError, topologicalOrder as topologicalOrderRef, convertOnnxToNir, OnnxConversionError } from '../src/core/onnx/index.js';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync } from 'node:fs';
import { readNir, writeNir, validateDocument } from '../src/core/nir/index.js';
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

  it('把 parseOnnxModel 结果 dump 到 test/output/onnx_ref.json（python 对数输入）', () => {
    const fixtures = ['linear_only', 'mlp_relu', 'matmul_add', 'conv_avgpool',
      'unsupported_sample', 'conv_pool', 'relu_lif_demo'];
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
        else throw e;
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
    writeOutputAtomic(`${OUT_DIR}onnx_ref.json`, JSON.stringify(dump, null, 1));
    assert.ok(dump.fixtures.linear_only.nir);
    assert.equal(dump.fixtures.unsupported_sample.rejected, 'Softmax' && dump.fixtures.unsupported_sample.rejected);
    assert.deepEqual(dump.fixtures.unsupported_sample.rejected, ['Softmax']);
  });
});
