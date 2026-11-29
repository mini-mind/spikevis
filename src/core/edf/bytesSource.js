/**
 * 字节供给接口（核心层唯一的读字节通道）。
 *
 * 约定：source = { byteLength: number, readBytes(offset, length) -> Promise<Uint8Array> }。
 * 返回的 Uint8Array 归调用方所有（实现必须给副本，不得把内部缓冲泄漏出去）。
 * 大文件不整读入内存：只在头与请求窗口处 slice（blob.slice 是零拷贝视图，
 * 真正的网络/磁盘读发生在这一个小窗口上）。
 */

import { ERROR_CODES, EdfError } from './errors.js';

function assertRange(source, offset, length) {
  if (!Number.isInteger(offset) || !Number.isInteger(length) || offset < 0 || length < 0) {
    throw new EdfError(ERROR_CODES.OUT_OF_RANGE, `readBytes 参数必须是非负整数：offset=${offset} length=${length}`);
  }
  if (offset + length > source.byteLength) {
    throw new EdfError(
      ERROR_CODES.OUT_OF_RANGE,
      `读取越界：[${offset}, ${offset + length}) 超出文件长度 ${source.byteLength}`,
    );
  }
}

/**
 * 浏览器/内存 Blob 供给（File 是 Blob 子类，<input type="file"> 直接可用）。
 * 结构兼容 edfcore 的 BlobLike，worker 侧与对拍测试共用。
 */
export function createBlobSource(blob) {
  if (!blob || typeof blob.slice !== 'function' || typeof blob.arrayBuffer !== 'function') {
    throw new EdfError(ERROR_CODES.BAD_INPUT, 'createBlobSource 需要 Blob/File 对象（有 slice 与 arrayBuffer 方法）');
  }
  const source = {
    byteLength: blob.size,
    async readBytes(offset, length) {
      assertRange(source, offset, length);
      if (length === 0) return new Uint8Array(0);
      const buf = await blob.slice(offset, offset + length).arrayBuffer();
      return new Uint8Array(buf);
    },
  };
  return source;
}

/**
 * 内存字节供给（node 测试/小文件）。为满足"返回副本"的所有权约定，readBytes
 * 返回 slice 副本——调用方改动不影响源；byteLength 可显式覆盖（构造超大文件
 * 的上限守卫测试时不必真分配内存）。
 */
export function createMemorySource(bytes, opts = {}) {
  if (!(bytes instanceof Uint8Array)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, 'createMemorySource 需要 Uint8Array');
  }
  const byteLength = opts.byteLength !== undefined ? opts.byteLength : bytes.length;
  if (!(Number.isInteger(byteLength) && byteLength >= bytes.length)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, `byteLength 覆盖值必须是不小于实际字节数的整数：${opts.byteLength}`);
  }
  const source = {
    byteLength,
    async readBytes(offset, length) {
      assertRange(source, offset, length);
      return bytes.slice(offset, offset + length);
    },
  };
  return source;
}

/** 判定一个对象是不是本模块约定的字节供给（鸭子判定，供 session.open 分派） */
export function isBytesSource(obj) {
  return obj !== null
    && typeof obj === 'object'
    && typeof obj.byteLength === 'number'
    && typeof obj.readBytes === 'function';
}
