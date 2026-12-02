/**
 * ONNX protobuf wire format 手写解析器（零依赖：不用 protobufjs/npm，node 与浏览器通用）。
 *
 * 字段号权威来源：`.venv/lib/python3.12/site-packages/onnx/onnx.proto`
 * （onnx 1.23.2 自带的 onnx.proto，2026-11-29 逐字段对照；每个 parser 处注明对应 message）。
 * 只覆盖 spikevis 导入需要的消息子集；proto 语义允许的未知字段一律跳过。
 *
 * wire type（protobuf 通用约定）：0=varint、1=64-bit fixed、2=length-delimited、5=32-bit fixed；
 * 3/4（group，已废弃）ONNX 不用，出现即报 bad-proto。
 *
 * 解析目标 parseOnnxModel(bytes) -> { irVersion, opsetImports, graph }：
 *   graph = {
 *     name,
 *     nodes: [{ name, opType, domain, inputs[], outputs[], attrs: {attrName: AttrValue} }],
 *     initializers: { name -> TensorValue },   // 已按 dtype 解码成 TypedArray
 *     inputs: ValueInfo[], outputs: ValueInfo[],
 *     valueInfos: { name -> { elemType, shape } },
 *   }
 *   TensorValue = { name, dtype ('f32' 等 NirValue dtype 串), dtypeOnnx (枚举号), dims, data }
 *   ValueInfo = { name, elemType, shape }   // shape 里动态维（dim_param）记 null；无形状信息记 null
 *   AttrValue = { kind, value }             // kind: 'float'|'int'|'string'|'tensor'|'graph'|
 *                                           //        'floats'|'ints'|'strings'|'tensors'|...
 *
 * 对外抛 OnnxConversionError（见 errors.js 的约定码）。
 */

import { OnnxConversionError } from './errors.js';

// ---- TensorProto.DataType（onnx.proto 的枚举号 -> 名字 / NirValue dtype）----
// 判据：仅收 raw_data/类型字段里能按小端定宽解码、且 NIR 侧有对应数值 dtype 的类型。
// FLOAT16/BFLOAT16/FP8/复数/STRING 一律 unsupported-dtype（不猜位模式）。
export const ONNX_DTYPES = {
  1: 'FLOAT', 2: 'UINT8', 3: 'INT8', 4: 'UINT16', 5: 'INT16', 6: 'INT32',
  7: 'INT64', 8: 'STRING', 9: 'BOOL', 10: 'FLOAT16', 11: 'DOUBLE', 12: 'UINT32',
  13: 'UINT64', 14: 'COMPLEX64', 15: 'COMPLEX128', 16: 'BFLOAT16',
};

const DTYPE_TO_NIR = {
  1: 'f32', 2: 'u8', 3: 'i8', 4: 'u16', 5: 'i16', 6: 'i32', 7: 'i64',
  9: 'u8', // BOOL 按 0/1 单字节存，映射 u8
  11: 'f64', 12: 'u32', 13: 'u64',
};

// AttributeProto.AttributeType 枚举号 -> kind 名
const ATTR_TYPE_NAMES = {
  1: 'float', 2: 'int', 3: 'string', 4: 'tensor', 5: 'graph',
  6: 'floats', 7: 'ints', 8: 'strings', 9: 'tensors', 10: 'graphs',
  11: 'sparse_tensor', 12: 'sparse_tensors', 13: 'type_proto', 14: 'type_protos',
};

// 平台是否小端（TypedArray 直读路径需要；非小端平台走 DataView 慢路径）
const IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([0x01020304]).buffer)[0] === 0x04;

// ---- wire 层 ----

/** 顺序读一个 protobuf 字节串的游标（bytes 允许是父缓冲的 subarray 视图） */
export class WireReader {
  constructor(bytes, pos = 0, end = bytes.length) {
    this.bytes = bytes;
    this.pos = pos;
    this.end = end;
    this.dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  atEnd() {
    return this.pos >= this.end;
  }

  /** 原始 varint（无符号 64 位，BigInt） */
  readVarint() {
    let result = 0n;
    let shift = 0n;
    let count = 0;
    for (;;) {
      if (this.pos >= this.end) {
        throw new OnnxConversionError('bad-proto', {}, 'varint 超出缓冲末尾（输入截断或不是 protobuf）');
      }
      const b = this.bytes[this.pos];
      this.pos += 1;
      result |= BigInt(b & 0x7f) << shift;
      if ((b & 0x80) === 0) return result;
      shift += 7n;
      count += 1;
      if (count >= 10) {
        throw new OnnxConversionError('bad-proto', {}, 'varint 超过 10 字节（非法编码）');
      }
    }
  }

  /** 字段头 tag：{ fieldNumber, wireType } */
  readTag() {
    const tag = this.readVarint();
    const fieldNumber = Number(tag >> 3n);
    const wireType = Number(tag & 7n);
    if (fieldNumber === 0) {
      throw new OnnxConversionError('bad-proto', {}, '字段号为 0（非法 protobuf tag）');
    }
    return { fieldNumber, wireType };
  }

  need(n, what) {
    if (this.pos + n > this.end) {
      throw new OnnxConversionError('bad-proto', {}, `${what} 超出缓冲末尾（输入截断）`);
    }
  }

  readFixed32() {
    this.need(4, 'fixed32');
    const v = this.dv.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }

  readFixed64() {
    this.need(8, 'fixed64');
    const v = this.dv.getBigUint64(this.pos, true);
    this.pos += 8;
    return v;
  }

  readFloat() {
    this.need(4, 'float');
    const v = this.dv.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }

  readDouble() {
    this.need(8, 'double');
    const v = this.dv.getFloat64(this.pos, true);
    this.pos += 8;
    return v;
  }

  /** length-delimited 原始字节（父缓冲上的视图，不要改写） */
  readBytes() {
    const len = Number(this.readVarint());
    this.need(len, 'length-delimited 字段');
    const out = this.bytes.subarray(this.pos, this.pos + len);
    this.pos += len;
    return out;
  }

  readString() {
    return new TextDecoder('utf-8').decode(this.readBytes());
  }

  /** 跳过一个未知字段（按 wire type 定长/定界跳过） */
  skipField(wireType) {
    switch (wireType) {
      case 0: this.readVarint(); return;
      case 1: this.need(8, 'fixed64 skip'); this.pos += 8; return;
      case 2: this.readBytes(); return;
      case 5: this.need(4, 'fixed32 skip'); this.pos += 4; return;
      default:
        throw new OnnxConversionError('bad-proto', { wireType }, `wire type ${wireType}（group/未知）不受支持`);
    }
  }
}

/** 遍历一个 message 的全部字段；cb 消费字段本体后返回，游标停在下一字段头 */
export function forEachField(bytes, cb) {
  const r = new WireReader(bytes);
  while (!r.atEnd()) {
    const before = r.pos;
    const { fieldNumber, wireType } = r.readTag();
    cb(fieldNumber, wireType, r);
    if (r.pos <= before) {
      throw new OnnxConversionError('bad-proto', { fieldNumber }, `字段 ${fieldNumber} 的处理器没有消费数据`);
    }
  }
}

/** int64 varint -> 有符号 BigInt（protobuf int64 是二补数直接取 64 位） */
function asInt64(raw) {
  return BigInt.asIntN(64, raw);
}

/** int64 -> number；超出安全整数范围报 bad-proto（本模块场景不该出现） */
function int64ToNumber(raw, what) {
  const signed = typeof raw === 'bigint' ? BigInt.asIntN(64, raw) : raw;
  const n = Number(signed);
  if (!Number.isSafeInteger(n)) {
    throw new OnnxConversionError('bad-proto', { value: signed.toString() }, `${what} 的 int64 值超出安全整数范围`);
  }
  return n;
}

/**
 * repeated 标量的两种编码都收：packed（wire type 2，内部连续）与 unpacked（逐个带 tag）。
 * readSingle(r) 负责从给定游标读一个元素。
 */
function readScalarList(r, wireType, readSingle) {
  if (wireType === 2) {
    const chunk = r.readBytes();
    const sub = new WireReader(chunk);
    const out = [];
    while (!sub.atEnd()) out.push(readSingle(sub));
    return out;
  }
  return [readSingle(r)];
}

// ---- 消息解析（注释里的字段号 = onnx.proto 实测） ----

/** OperatorSetIdProto：domain=1(string), version=2(int64) */
function parseOpsetId(bytes) {
  let domain = '';
  let version = 0;
  forEachField(bytes, (fn, wt, r) => {
    if (fn === 1 && wt === 2) domain = r.readString();
    else if (fn === 2 && wt === 0) version = int64ToNumber(r.readVarint(), 'opset version');
    else r.skipField(wt);
  });
  return { domain, version };
}

/** StringStringEntryProto：key=1, value=2（external_data 键值对用） */
function parseStringStringEntry(bytes) {
  let key = '';
  let value = '';
  forEachField(bytes, (fn, wt, r) => {
    if (fn === 1 && wt === 2) key = r.readString();
    else if (fn === 2 && wt === 2) value = r.readString();
    else r.skipField(wt);
  });
  return { key, value };
}

/**
 * TensorShapeProto：dim=1(repeated Dimension)；
 * Dimension: dim_value=1(int64) | dim_param=2(string)，两者都不在 -> 动态未知（null）。
 */
function parseTensorShapeProto(bytes) {
  const dims = [];
  forEachField(bytes, (fn, wt, r) => {
    if (fn === 1 && wt === 2) {
      let dimValue = null;
      let hasValue = false;
      forEachField(r.readBytes(), (dfn, dwt, dr) => {
        if (dfn === 1 && dwt === 0) {
          dimValue = int64ToNumber(dr.readVarint(), 'dim_value');
          hasValue = true;
        } else if (dfn === 2 && dwt === 2) {
          dr.readString(); // dim_param：动态维，记 null
        } else dr.skipField(dwt);
      });
      dims.push(hasValue ? dimValue : null);
    } else r.skipField(wt);
  });
  return dims;
}

/**
 * TypeProto：oneof value { tensor_type=1, sequence_type=4, map_type=5, sparse_tensor_type=8,
 * opaque_type=7, optional_type=9 }。
 * 只展开 tensor_type（Tensor: elem_type=1(int32), shape=2(TensorShapeProto)）；
 * 其余类型记 null（后续按"形状未知"处理，转换期在需要形状处报 shape-failed）。
 */
function parseTypeProto(bytes) {
  let elemType = null;
  let shape = null;
  forEachField(bytes, (fn, wt, r) => {
    if (fn === 1 && wt === 2) {
      forEachField(r.readBytes(), (tfn, twt, tr) => {
        if (tfn === 1 && twt === 0) elemType = int64ToNumber(tr.readVarint(), 'elem_type');
        else if (tfn === 2 && twt === 2) shape = parseTensorShapeProto(tr.readBytes());
        else tr.skipField(twt);
      });
    } else r.skipField(wt);
  });
  return { elemType, shape };
}

/** ValueInfoProto：name=1(string), type=2(TypeProto) */
function parseValueInfoProto(bytes) {
  let name = '';
  let type = null;
  forEachField(bytes, (fn, wt, r) => {
    if (fn === 1 && wt === 2) name = r.readString();
    else if (fn === 2 && wt === 2) type = parseTypeProto(r.readBytes());
    else r.skipField(wt);
  });
  return {
    name,
    elemType: type ? type.elemType : null,
    shape: type ? type.shape : null,
  };
}

/**
 * 从定宽小端字节建 TypedArray。对齐且平台小端时直接视图（零拷贝），
 * 否则逐元素 DataView 读（保证任意偏移/任意平台正确）。
 */
function typedArrayFromRaw(Ctor, bytes, elemSize, readOne) {
  const n = Math.floor(bytes.length / elemSize);
  if (bytes.length % elemSize !== 0) {
    throw new OnnxConversionError('bad-proto', {}, `raw_data 长度 ${bytes.length} 不是 ${elemSize} 的整数倍`);
  }
  if (IS_LITTLE_ENDIAN && bytes.byteOffset % elemSize === 0) {
    return new Ctor(bytes.buffer, bytes.byteOffset, n);
  }
  const out = new Ctor(n);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < n; i += 1) out[i] = readOne(dv, i * elemSize);
  return out;
}

/**
 * TensorProto 原始字段（先收齐再解码，字段顺序无关）。
 * 字段号：dims=1, data_type=2, segment=3, float_data=4, int32_data=5, string_data=6,
 * int64_data=7, name=8, raw_data=9, double_data=10, uint64_data=11,
 * external_data=13, data_location=14。
 */
function parseTensorFields(bytes) {
  const t = {
    name: '',
    dataType: null,
    dims: null,
    floatData: [],
    doubleData: [],
    int32Data: [],
    int64Data: [],
    uint64Data: [],
    rawData: null,
    externalData: [],
    dataLocation: 0,
    hasSegment: false,
  };
  forEachField(bytes, (fn, wt, r) => {
    switch (fn) {
      case 1: // dims: packed/unpacked int64 varint
        if (wt === 0) (t.dims = t.dims || []).push(int64ToNumber(r.readVarint(), 'dim'));
        else if (wt === 2) (t.dims = t.dims || []).push(...readScalarList(r, 2, (sr) => int64ToNumber(sr.readVarint(), 'dim')));
        else r.skipField(wt);
        return;
      case 2:
        if (wt === 0) t.dataType = int64ToNumber(r.readVarint(), 'data_type');
        else r.skipField(wt);
        return;
      case 3:
        if (wt === 2) { r.readBytes(); t.hasSegment = true; } // segment 分块存储：标记，上层报不支持
        else r.skipField(wt);
        return;
      case 4:
        if (wt === 5) t.floatData.push(r.readFloat());
        else if (wt === 2) t.floatData.push(...readScalarList(r, 2, (sr) => sr.readFloat()));
        else r.skipField(wt);
        return;
      case 5:
        if (wt === 0) t.int32Data.push(int64ToNumber(BigInt.asIntN(32, r.readVarint() & 0xFFFFFFFFn), 'int32_data'));
        else if (wt === 2) t.int32Data.push(...readScalarList(r, 2, (sr) => int64ToNumber(BigInt.asIntN(32, sr.readVarint() & 0xFFFFFFFFn), 'int32_data')));
        else r.skipField(wt);
        return;
      case 6:
        if (wt === 2) r.readBytes(); // string_data：内容丢弃，dtype 层报 unsupported-dtype
        else r.skipField(wt);
        return;
      case 7:
        if (wt === 0) t.int64Data.push(asInt64(r.readVarint()));
        else if (wt === 2) t.int64Data.push(...readScalarList(r, 2, (sr) => asInt64(sr.readVarint())));
        else r.skipField(wt);
        return;
      case 8:
        if (wt === 2) t.name = r.readString();
        else r.skipField(wt);
        return;
      case 9:
        if (wt === 2) t.rawData = r.readBytes();
        else r.skipField(wt);
        return;
      case 10:
        if (wt === 1) t.doubleData.push(r.readDouble());
        else if (wt === 2) t.doubleData.push(...readScalarList(r, 2, (sr) => sr.readDouble()));
        else r.skipField(wt);
        return;
      case 11:
        if (wt === 0) t.uint64Data.push(r.readVarint());
        else if (wt === 2) t.uint64Data.push(...readScalarList(r, 2, (sr) => sr.readVarint()));
        else r.skipField(wt);
        return;
      case 13:
        if (wt === 2) t.externalData.push(parseStringStringEntry(r.readBytes()));
        else r.skipField(wt);
        return;
      case 14:
        if (wt === 0) t.dataLocation = int64ToNumber(r.readVarint(), 'data_location');
        else r.skipField(wt);
        return;
      default:
        r.skipField(wt);
    }
  });
  return t;
}

function productOf(dims) {
  return dims.reduce((a, b) => a * b, 1);
}

/**
 * TensorProto -> TensorValue（解码 data）。external data / segment / sparse 在这里报不支持。
 * 支持的 dtype：FLOAT/DOUBLE/INT64/INT32/UINT8/INT8/UINT16/INT16/UINT32/UINT64/BOOL。
 */
function decodeTensor(tf) {
  const dtypeName = ONNX_DTYPES[tf.dataType] || `UNKNOWN(${tf.dataType})`;
  if (tf.externalData.length > 0 || tf.dataLocation === 1) {
    throw new OnnxConversionError('external-data', { tensor: tf.name || '(unnamed)' },
      `张量 '${tf.name || '(unnamed)'}' 的数据在外部文件（external data），本转换器不支持`);
  }
  if (tf.hasSegment) {
    throw new OnnxConversionError('unsupported-feature', { feature: 'segment', tensor: tf.name || '(unnamed)' },
      `张量 '${tf.name || '(unnamed)'}' 使用 segment 分块存储，不支持`);
  }
  const nirDtype = DTYPE_TO_NIR[tf.dataType];
  if (!nirDtype) {
    throw new OnnxConversionError('unsupported-dtype', { dtype: dtypeName, tensor: tf.name || '(unnamed)' },
      `张量 '${tf.name || '(unnamed)'}' 的数据类型 ${dtypeName} 不受支持（支持 FLOAT/DOUBLE/INT*/UINT*/BOOL）`);
  }
  const dims = tf.dims || [];
  let data;
  switch (tf.dataType) {
    case 1: // FLOAT
      data = tf.rawData
        ? typedArrayFromRaw(Float32Array, tf.rawData, 4, (dv, o) => dv.getFloat32(o, true))
        : Float32Array.from(tf.floatData);
      break;
    case 11: // DOUBLE
      data = tf.rawData
        ? typedArrayFromRaw(Float64Array, tf.rawData, 8, (dv, o) => dv.getFloat64(o, true))
        : Float64Array.from(tf.doubleData);
      break;
    case 7: // INT64
      data = tf.rawData
        ? typedArrayFromRaw(BigInt64Array, tf.rawData, 8, (dv, o) => dv.getBigInt64(o, true))
        : BigInt64Array.from(tf.int64Data);
      break;
    case 13: // UINT64
      data = tf.rawData
        ? typedArrayFromRaw(BigUint64Array, tf.rawData, 8, (dv, o) => dv.getBigUint64(o, true))
        : BigUint64Array.from(tf.uint64Data);
      break;
    case 6: // INT32
      data = tf.rawData
        ? typedArrayFromRaw(Int32Array, tf.rawData, 4, (dv, o) => dv.getInt32(o, true))
        : Int32Array.from(tf.int32Data);
      break;
    case 12: // UINT32
      data = tf.rawData
        ? typedArrayFromRaw(Uint32Array, tf.rawData, 4, (dv, o) => dv.getUint32(o, true))
        : Uint32Array.from(tf.int32Data.map((x) => x >>> 0));
      break;
    case 2: // UINT8
      data = tf.rawData
        ? typedArrayFromRaw(Uint8Array, tf.rawData, 1, (dv, o) => dv.getUint8(o))
        : Uint8Array.from(tf.int32Data.map((x) => x & 0xff));
      break;
    case 3: // INT8
      data = tf.rawData
        ? typedArrayFromRaw(Int8Array, tf.rawData, 1, (dv, o) => dv.getInt8(o))
        : Int8Array.from(tf.int32Data.map((x) => x & 0xff));
      break;
    case 4: // UINT16
      data = tf.rawData
        ? typedArrayFromRaw(Uint16Array, tf.rawData, 2, (dv, o) => dv.getUint16(o, true))
        : Uint16Array.from(tf.int32Data.map((x) => x & 0xffff));
      break;
    case 5: // INT16
      data = tf.rawData
        ? typedArrayFromRaw(Int16Array, tf.rawData, 2, (dv, o) => dv.getInt16(o, true))
        : Int16Array.from(tf.int32Data.map((x) => x & 0xffff));
      break;
    case 9: // BOOL：0/1 单字节
      data = tf.rawData
        ? typedArrayFromRaw(Uint8Array, tf.rawData, 1, (dv, o) => dv.getUint8(o))
        : Uint8Array.from(tf.int32Data.map((x) => x & 1));
      break;
    default:
      throw new OnnxConversionError('unsupported-dtype', { dtype: dtypeName, tensor: tf.name || '(unnamed)' },
        `张量 '${tf.name || '(unnamed)'}' 的数据类型 ${dtypeName} 不受支持`);
  }
  const expected = productOf(dims);
  if (data.length !== expected) {
    throw new OnnxConversionError('bad-proto', { tensor: tf.name || '(unnamed)', dims, elements: data.length },
      `张量 '${tf.name || '(unnamed)'}' 的元素数 ${data.length} 与 dims ${JSON.stringify(dims)} 不符`);
  }
  return { name: tf.name, dtype: nirDtype, dtypeOnnx: tf.dataType, dims, data };
}

/**
 * AttributeProto 字段号：name=1, f=2(fixed32), i=3(int64), s=4(bytes), t=5(TensorProto),
 * g=6(GraphProto), floats=7, ints=8, strings=9, tensors=10, graphs=11, doc_string=13,
 * tp=14, type_protos=15, type=20(enum), ref_attr_name=21, sparse_tensor=22, sparse_tensors=23。
 * t/tensors 就地解码；g 只留标记不递归（函数子图不支持）。
 */
function parseAttributeProto(bytes) {
  let name = '';
  let declaredType = null;
  const slots = {
    f: undefined, i: undefined, s: undefined, t: undefined, g: undefined,
    floats: [], ints: [], strings: [], tensors: [], graphs: [],
  };
  forEachField(bytes, (fn, wt, r) => {
    switch (fn) {
      case 1:
        if (wt === 2) name = r.readString();
        else r.skipField(wt);
        return;
      case 2:
        if (wt === 5) slots.f = r.readFloat();
        else r.skipField(wt);
        return;
      case 3:
        if (wt === 0) slots.i = asInt64(r.readVarint());
        else r.skipField(wt);
        return;
      case 4:
        if (wt === 2) slots.s = r.readString();
        else r.skipField(wt);
        return;
      case 5:
        if (wt === 2) slots.t = decodeTensor(parseTensorFields(r.readBytes()));
        else r.skipField(wt);
        return;
      case 6:
        if (wt === 2) { r.readBytes(); slots.g = true; } // 子图本体不解析（不支持）
        else r.skipField(wt);
        return;
      case 7:
        if (wt === 5) slots.floats.push(r.readFloat());
        else if (wt === 2) slots.floats.push(...readScalarList(r, 2, (sr) => sr.readFloat()));
        else r.skipField(wt);
        return;
      case 8:
        if (wt === 0) slots.ints.push(asInt64(r.readVarint()));
        else if (wt === 2) slots.ints.push(...readScalarList(r, 2, (sr) => asInt64(sr.readVarint())));
        else r.skipField(wt);
        return;
      case 9:
        if (wt === 2) slots.strings.push(r.readString());
        else r.skipField(wt);
        return;
      case 10:
        if (wt === 2) slots.tensors.push(decodeTensor(parseTensorFields(r.readBytes())));
        else r.skipField(wt);
        return;
      case 11:
        if (wt === 2) { r.readBytes(); slots.graphs.push(true); }
        else r.skipField(wt);
        return;
      case 20:
        if (wt === 0) declaredType = int64ToNumber(r.readVarint(), 'attribute type');
        else r.skipField(wt);
        return;
      default:
        r.skipField(wt);
    }
  });

  // kind：优先用声明的 type 枚举；缺省时按实际出现的字段猜（proto2 老文件可能省 type）
  let kind = declaredType !== null ? ATTR_TYPE_NAMES[declaredType] : null;
  if (!kind) {
    if (slots.t !== undefined) kind = 'tensor';
    else if (slots.f !== undefined) kind = 'float';
    else if (slots.i !== undefined) kind = 'int';
    else if (slots.s !== undefined) kind = 'string';
    else if (slots.g !== undefined) kind = 'graph';
    else if (slots.floats.length > 0) kind = 'floats';
    else if (slots.ints.length > 0) kind = 'ints';
    else if (slots.strings.length > 0) kind = 'strings';
    else if (slots.tensors.length > 0) kind = 'tensors';
    else if (slots.graphs.length > 0) kind = 'graphs';
    else kind = 'undefined';
  }
  let value;
  switch (kind) {
    case 'float': value = slots.f !== undefined ? slots.f : 0; break;
    case 'int': value = slots.i !== undefined ? int64ToNumber(slots.i, `attr ${name}`) : 0; break;
    case 'string': value = slots.s !== undefined ? slots.s : ''; break;
    case 'tensor': value = slots.t; break;
    case 'floats': value = slots.floats; break;
    case 'ints': value = slots.ints.map((x) => int64ToNumber(x, `attr ${name}`)); break;
    case 'strings': value = slots.strings; break;
    case 'tensors': value = slots.tensors; break;
    case 'graph': value = null; break; // 本体已丢弃；kind 即足以让上层拒绝
    case 'graphs': value = null; break;
    default: value = null;
  }
  return { name, kind, value };
}

/**
 * op_type 的规范拼写别名：ONNX 算子名大小写敏感，但不同导出器写法不一
 * （PyTorch 的 torch.onnx.export 写 'Relu'，ONNX 规范与本仓库映射表写 'ReLU'）。
 * 读入时归一到规范拼写，后面所有查表只认规范拼写。
 */
const OP_TYPE_ALIASES = Object.freeze({ Relu: 'ReLU' });

/** NodeProto 字段号：input=1(repeated string), output=2, name=3, op_type=4, attribute=5, domain=7 */
function parseNodeProto(bytes) {
  const node = { name: '', opType: '', domain: '', inputs: [], outputs: [], attrs: {} };
  forEachField(bytes, (fn, wt, r) => {
    switch (fn) {
      case 1:
        if (wt === 2) node.inputs.push(r.readString());
        else r.skipField(wt);
        return;
      case 2:
        if (wt === 2) node.outputs.push(r.readString());
        else r.skipField(wt);
        return;
      case 3:
        if (wt === 2) node.name = r.readString();
        else r.skipField(wt);
        return;
      case 4:
        if (wt === 2) node.opType = r.readString();
        else r.skipField(wt);
        return;
      case 5:
        if (wt === 2) {
          const attr = parseAttributeProto(r.readBytes());
          node.attrs[attr.name] = attr;
        } else r.skipField(wt);
        return;
      case 7:
        if (wt === 2) node.domain = r.readString();
        else r.skipField(wt);
        return;
      default:
        r.skipField(wt);
    }
  });
  const canonical = OP_TYPE_ALIASES[node.opType];
  if (canonical && node.domain === '') node.opType = canonical;  // 只归一标准域（domain 为空）的算子
  return node;
}

/** GraphProto 字段号：node=1, name=2, initializer=5, doc_string=10, input=11, output=12, value_info=13, sparse_initializer=15 */
function parseGraphProto(bytes) {
  const g = {
    name: '',
    nodes: [],
    initializerTensors: [],
    inputs: [],
    outputs: [],
    valueInfos: [],
    hasSparseInitializer: false,
  };
  forEachField(bytes, (fn, wt, r) => {
    switch (fn) {
      case 1:
        if (wt === 2) g.nodes.push(parseNodeProto(r.readBytes()));
        else r.skipField(wt);
        return;
      case 2:
        if (wt === 2) g.name = r.readString();
        else r.skipField(wt);
        return;
      case 5:
        if (wt === 2) g.initializerTensors.push(parseTensorFields(r.readBytes()));
        else r.skipField(wt);
        return;
      case 11:
        if (wt === 2) g.inputs.push(parseValueInfoProto(r.readBytes()));
        else r.skipField(wt);
        return;
      case 12:
        if (wt === 2) g.outputs.push(parseValueInfoProto(r.readBytes()));
        else r.skipField(wt);
        return;
      case 13:
        if (wt === 2) g.valueInfos.push(parseValueInfoProto(r.readBytes()));
        else r.skipField(wt);
        return;
      case 15:
        if (wt === 2) { r.readBytes(); g.hasSparseInitializer = true; }
        else r.skipField(wt);
        return;
      default:
        r.skipField(wt);
    }
  });
  return g;
}

/**
 * 解析 ONNX ModelProto 字节 -> { irVersion, opsetImports, graph }。
 * 字段号：ir_version=1, producer_name=2, producer_version=3, domain=4, model_version=5,
 * doc_string=6, graph=7, opset_import=8, metadata_props=14, training_info=20,
 * functions=25, configuration=26（其余字段跳过）。
 *
 * 解析失败（不是合法 protobuf / 缺 graph / 缺 sparse 等结构性问题）抛 OnnxConversionError：
 * wire 层读不下去 -> 'not-onnx'；读得下去但内容缺关键件 -> 'bad-proto' / 'unsupported-feature'。
 */
export function parseOnnxModel(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.length === 0) {
    throw new OnnxConversionError('not-onnx', { bytes: bytes ? bytes.length : null }, '输入不是非空 Uint8Array，无法按 ONNX protobuf 解析');
  }
  let irVersion = null;
  const opsetImports = [];
  let graphBytes = null;
  try {
    forEachField(bytes, (fn, wt, r) => {
      if (fn === 1 && wt === 0) irVersion = int64ToNumber(r.readVarint(), 'ir_version');
      else if (fn === 8 && wt === 2) opsetImports.push(parseOpsetId(r.readBytes()));
      else if (fn === 7 && wt === 2) graphBytes = r.readBytes();
      else r.skipField(wt);
    });
  } catch (e) {
    if (e instanceof OnnxConversionError) {
      throw new OnnxConversionError('not-onnx', { reason: e.message }, `输入不是可解析的 ONNX 模型：${e.message}`);
    }
    throw e;
  }
  if (graphBytes === null) {
    throw new OnnxConversionError('bad-proto', {}, 'ModelProto 里没有 graph 字段（字段号 7）');
  }
  const rawGraph = parseGraphProto(graphBytes);
  if (rawGraph.hasSparseInitializer) {
    throw new OnnxConversionError('unsupported-feature', { feature: 'sparse_initializer' }, '模型使用 sparse_initializer 存权重，不支持');
  }
  // initializer 就地解码（external data / 不支持的 dtype 在这一步即报）
  const initializers = {};
  for (const tf of rawGraph.initializerTensors) {
    const tensor = decodeTensor(tf);
    if (!tensor.name) {
      throw new OnnxConversionError('bad-proto', {}, 'initializer 缺少 name（ONNX 规定 initializer 必须有名）');
    }
    initializers[tensor.name] = tensor;
  }
  const valueInfos = {};
  for (const vi of rawGraph.valueInfos) {
    if (vi.name) valueInfos[vi.name] = { elemType: vi.elemType, shape: vi.shape };
  }
  const nodes = [];
  for (const n of rawGraph.nodes) {
    if (!n.opType) {
      throw new OnnxConversionError('bad-proto', { node: n.name || '(unnamed)' }, `节点 '${n.name || '(unnamed)'}' 缺少 op_type`);
    }
    nodes.push(n);
  }
  return {
    irVersion,
    opsetImports,
    graph: {
      name: rawGraph.name,
      nodes,
      initializers,
      inputs: rawGraph.inputs,
      outputs: rawGraph.outputs,
      valueInfos,
    },
  };
}
