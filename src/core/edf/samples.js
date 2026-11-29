/**
 * 采样解码纯函数：EDF Int16 小端有符号 / BDF Int24 小端有符号（3 字节手工符号
 * 扩展，不能当 Uint32 读），以及按缩放公式到物理值的换算。
 *
 * physical = (digital − dmin) × (pmax − pmin) / (dmax − dmin) + pmin
 *          = digital × gain + offset（gain/offset 在头解析处一次算好）
 *
 * 坑防御（头解析收口，本文件按 scale 是否为 null 分派）：
 *   - scale == null（pmax==pmin 增益 0，或数字区间退化）：物理值恒为 pmin；
 *   - 负增益（pmax<pmin 极性反转）：照常乘加，不额外翻转。
 */

import { ERROR_CODES, EdfError } from './errors.js';

/**
 * 解交织 + Int16 解码：recordBytes 是若干条完整数据记录的连续字节（须从记录
 * 边界起），布局为记录内"信号主序"——[sig0 块][sig1 块]...[sigN 块]逐记录重复。
 * 只解出 signalIndex 对应信号的样本，按时间顺序拼成 Int32Array（16 位值无符号
 * 扩展位，Int32Array 容器足够；BDF 24 位值也进 Int32Array，两格式同容器）。
 */
export function decodeSignalRecordsInt16(recordBytes, header, signalIndex, recordCount) {
  const sig = header.signals[signalIndex];
  if (!sig) throw new EdfError(ERROR_CODES.OUT_OF_RANGE, `signalIndex=${signalIndex} 不存在`);
  if (sig.recordByteLength !== sig.samplesPerRecord * 2) {
    throw new EdfError(ERROR_CODES.OUT_OF_RANGE, `signal ${signalIndex} 不是 2 字节 EDF 信号`);
  }
  const stride = header.recordByteLength;
  const blockOffset = computeSignalBlockOffset(header, signalIndex);
  const out = new Int32Array(sig.samplesPerRecord * recordCount);
  for (let r = 0; r < recordCount; r += 1) {
    let p = r * stride + blockOffset;
    const end = p + sig.samplesPerRecord * 2;
    let o = r * sig.samplesPerRecord;
    while (p < end) {
      let v = recordBytes[p] | (recordBytes[p + 1] << 8);
      if (v >= 0x8000) v -= 0x10000; // 小端有符号：高位为 1 则按 16 位补码收缩
      out[o] = v;
      p += 2;
      o += 1;
    }
  }
  return out;
}

/**
 * 同上布局的 BDF Int24 解码：每样本 3 字节小端，第 3 字节最高位为 1 时按 24 位
 * 补码扩展成负数（手工符号扩展——直接按 Uint32 读会得到 0x80xxxx 以上的大正值）。
 */
export function decodeSignalRecordsInt24(recordBytes, header, signalIndex, recordCount) {
  const sig = header.signals[signalIndex];
  if (!sig) throw new EdfError(ERROR_CODES.OUT_OF_RANGE, `signalIndex=${signalIndex} 不存在`);
  if (sig.recordByteLength !== sig.samplesPerRecord * 3) {
    throw new EdfError(ERROR_CODES.OUT_OF_RANGE, `signal ${signalIndex} 不是 3 字节 BDF 信号`);
  }
  const stride = header.recordByteLength;
  const blockOffset = computeSignalBlockOffset(header, signalIndex);
  const out = new Int32Array(sig.samplesPerRecord * recordCount);
  for (let r = 0; r < recordCount; r += 1) {
    let p = r * stride + blockOffset;
    const end = p + sig.samplesPerRecord * 3;
    let o = r * sig.samplesPerRecord;
    while (p < end) {
      let v = recordBytes[p] | (recordBytes[p + 1] << 8) | (recordBytes[p + 2] << 16);
      if (v >= 0x800000) v -= 0x1000000; // 24 位补码符号扩展
      out[o] = v;
      p += 3;
      o += 1;
    }
  }
  return out;
}

/** 按格式自动分派的数字解码（reader 层唯一入口；samples 侧不重复 if 链） */
export function decodeSignalRecords(recordBytes, header, signalIndex, recordCount) {
  return header.bytesPerSample === 3
    ? decodeSignalRecordsInt24(recordBytes, header, signalIndex, recordCount)
    : decodeSignalRecordsInt16(recordBytes, header, signalIndex, recordCount);
}

/**
 * 数字值 -> 物理值（Float64；f64 精度供对拍与导出，UI 展示再收 Float32）。
 * scale == null 时输出常数 physicalMin（增益 0 退化，不得除零）。
 */
export function scaleSamples(digital, sig) {
  const out = new Float64Array(digital.length);
  if (sig.scale === null) {
    out.fill(sig.physicalMin);
    return out;
  }
  const { gain, offset } = sig.scale;
  for (let i = 0; i < digital.length; i += 1) {
    out[i] = digital[i] * gain + offset;
  }
  return out;
}

/** 某信号的数据块在一条记录内的字节偏移（排在前面的信号块长之和） */
export function computeSignalBlockOffset(header, signalIndex) {
  let offset = 0;
  for (let s = 0; s < signalIndex; s += 1) {
    offset += header.signals[s].recordByteLength;
  }
  return offset;
}
