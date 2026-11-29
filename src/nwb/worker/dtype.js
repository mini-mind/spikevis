/**
 * h5wasm metadata -> 模块内 dtype 判定与字符串解码（纯函数，不 import h5wasm）。
 *
 * h5wasm 的 Dataset.metadata 形如 { type, size, signed, vlen, cset }：
 *   type 是 HDF5 类型类别编号（H5T_class），size/signed 判整数宽度，
 *   vlen 为 true 且 type 为 STRING 时是变长字符串（h5wasm 直接返回 string[]）。
 * 实测（private/g1/b1-verify/probe-h5wasm*.mjs）：
 *   float64 列 type=1；int64 列 type=0/size=8/signed=true；bool(enum) 列 type=8
 *   但 value 仍返回 Int8Array；vlen 字符串 type=3 + vlen=true。
 */

/** H5T 类型类别编号（HDF5 规范 H5T_class_t） */
export const H5T_CLASS = Object.freeze({
  INTEGER: 0,
  FLOAT: 1,
  TIME: 2,
  STRING: 3,
  BITFIELD: 4,
  OPAQUE: 5,
  COMPOUND: 6,
  REFERENCE: 7,
  ENUM: 8,
  VLEN: 9,
});

/** 整数/浮点 metadata -> 模块 dtype 名（'i8'…'u64'/'f32'/'f64'），非数值返回 null */
export function numericDtype(meta) {
  const t = meta?.type;
  const size = Number(meta?.size ?? 0);
  if (t === H5T_CLASS.FLOAT) {
    if (size === 8) return 'f64';
    if (size === 4) return 'f32';
    return null;
  }
  if (t === H5T_CLASS.INTEGER) {
    const key = `${meta.signed ? 'i' : 'u'}${size * 8}`;
    return ['i8', 'i16', 'i32', 'i64', 'u8', 'u16', 'u32', 'u64'].includes(key) ? key : null;
  }
  return null;
}

/** 模块 dtype 名 -> TypedArray 构造器 */
export function typedArrayCtor(dtypeName) {
  const map = {
    i8: Int8Array, i16: Int16Array, i32: Int32Array, i64: BigInt64Array,
    u8: Uint8Array, u16: Uint16Array, u32: Uint32Array, u64: BigUint64Array,
    f32: Float32Array, f64: Float64Array,
  };
  return map[dtypeName] ?? null;
}

/** BigInt/number -> Number（出模块边界的统一换法；>2^53 会有精度损失，由调用方记 warning） */
export function toNumber(v) {
  return typeof v === 'bigint' ? Number(v) : Number(v);
}

/**
 * 定长字符串解码。h5wasm 对定长字符串数据集可能返回字符串数组（已解码）或
 * 扁平字节 TypedArray（按 charLength 定长切块）两种形态，这里都兜住：
 * 按 meta.size 定长切块，UTF-8 解码并去掉尾部 NUL 填充。
 */
export function decodeFixedStrings(raw, meta) {
  if (Array.isArray(raw)) {
    return raw.map((s) => (typeof s === 'string' ? s.replace(/\0+$/g, '') : String(s)));
  }
  if (!ArrayBuffer.isView(raw)) {
    return [String(raw).replace(/\0+$/g, '')];
  }
  const charLength = Number(meta?.size ?? 1) || 1;
  const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  const out = [];
  const textDecoder = new TextDecoder('utf-8');
  for (let off = 0; off < bytes.length; off += charLength) {
    const chunk = bytes.subarray(off, Math.min(off + charLength, bytes.length));
    out.push(textDecoder.decode(chunk).replace(/\0+$/g, ''));
  }
  return out;
}
