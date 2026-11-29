/**
 * 读取组合层：字节供给 + 头解析 + 采样/注释解码 -> 完整读路径。
 *
 * 随机访问模型：记录 n 的字节偏移 = headerBytes + n × recordByteLength，
 * source.readBytes 对该窗口 slice 一次（浏览器 Blob.slice 天然支持）。
 * 大文件纪律：只在头与请求窗口处读；注释全扫描只取每条记录里注释通道所在
 * 的字节块，按块合并成 ≤8MB 的读请求，内存有界（PSG 数百 MB 不整读）。
 *
 * 时间轴约定（与 pyedflib/EDFlib/edfcore 一致）：t = 0 在第一条数据记录的真实
 * 起点——EDF+ 头里 '+0.X' 的次秒偏移被重定基到 0；EDF+D 的记录起点取各自记录
 * 开头的空文本时间保持注释；EDF/EDF+C 按记录序号 × 记录时长推算。
 */

import { ERROR_CODES, LIMITS, EdfError, deepFreeze } from './errors.js';
import { MAIN_HEADER_BYTES, parseMainHeader, parseSignalSubheaders, assembleHeader, resolveRecordCount } from './header.js';
import { decodeSignalRecords, scaleSamples, computeSignalBlockOffset } from './samples.js';
import { parseTalBlock, recordStartOnset, exactSubSeconds } from './annotations.js';

/**
 * 打开：读头（主头 256 + 子头 ns*184）、解析校验、解析记录数。
 * 返回深冻结 { header, recordCount, recordCountSource, diagnostics }。
 */
export async function openEdfSource(source) {
  if (!source || typeof source.readBytes !== 'function' || !Number.isFinite(source.byteLength)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, 'openEdfSource 需要 { byteLength, readBytes } 字节供给');
  }
  if (source.byteLength > LIMITS.MAX_FILE_BYTES) {
    throw new EdfError(ERROR_CODES.TOO_LARGE, `文件 ${source.byteLength} 字节超过上限 ${LIMITS.MAX_FILE_BYTES}（1 GiB）`);
  }
  const mainBytes = await source.readBytes(0, Math.min(MAIN_HEADER_BYTES, source.byteLength));
  const main = parseMainHeader(mainBytes, source.byteLength);
  const subBytes = await source.readBytes(MAIN_HEADER_BYTES, main.headerBytes - MAIN_HEADER_BYTES);
  const signals = parseSignalSubheaders(subBytes, main.ns, main.variant);
  const header = assembleHeader(main, signals);
  const resolved = resolveRecordCount(header, source.byteLength);
  return deepFreeze({
    header,
    recordCount: resolved.recordCount,
    recordCountSource: resolved.source,
    diagnostics: [...header.diagnostics, ...resolved.diagnostics],
  });
}

/** 数据信号（跳过注释通道后的列表） */
export function dataSignals(doc) {
  return doc.header.signals.filter((sig) => !sig.isAnnotation);
}

/** 信号名义采样率：每记录采样数 / 记录时长；记录时长为 0 的纯注释文件无意义，给 null */
export function signalSampleRate(header, sig) {
  return header.recordDurationS > 0 ? sig.samplesPerRecord / header.recordDurationS : null;
}

/** EDF/EDF+C 的连续时间轴：记录 i 起点 = i × 记录时长 */
export function contiguousRecordStarts(header, recordCount) {
  const starts = new Float64Array(recordCount);
  for (let i = 0; i < recordCount; i += 1) {
    starts[i] = i * header.recordDurationS;
  }
  return starts;
}

/**
 * 注释全扫描。返回深冻结：
 *   { annotations: [{onsetS, durationS, text, recordIndex}],   // onsetS 重定基到首记录起点
 *     recordStartsS: Float64Array,                              // 重定基后的每记录起点
 *     timelineSource: 'timekeeping' | 'contiguous',             // EDF+D 用前者，EDF/EDF+C 用后者
 *     malformedTalCount, diagnostics }
 * durationS 为 null 表示 TAL 未带时长（规范允许）。
 */
export async function scanAnnotations(source, doc) {
  const { header, recordCount } = doc;
  const annoSignals = header.signals
    .map((sig, index) => ({ sig, index }))
    .filter(({ sig }) => sig.isAnnotation)
    .map(({ sig, index }) => ({ ...sig, blockOffset: computeSignalBlockOffset(header, index) }));
  if (annoSignals.length === 0) {
    const starts = contiguousRecordStarts(header, recordCount);
    return deepFreeze({ annotations: [], recordStartsS: starts, timelineSource: 'contiguous', malformedTalCount: 0, diagnostics: [] });
  }

  const stride = header.recordByteLength;
  const recordsPerChunk = Math.max(1, Math.floor(LIMITS.ANNOTATION_CHUNK_BYTES / stride));
  const annotations = [];
  // 每记录的时间保持 onset 存精确有理数（null = 该记录没有空文本时间戳）
  const rawStartsExact = new Array(recordCount).fill(null);
  const diagnostics = [];
  let malformedTalCount = 0;

  for (let chunkStart = 0; chunkStart < recordCount; chunkStart += recordsPerChunk) {
    const records = Math.min(recordsPerChunk, recordCount - chunkStart);
    const buf = await source.readBytes(header.headerBytes + chunkStart * stride, records * stride);
    for (let r = 0; r < records; r += 1) {
      const recordIndex = chunkStart + r;
      for (const sig of annoSignals) {
        const block = buf.subarray(
          r * stride + sig.blockOffset,
          r * stride + sig.blockOffset + sig.recordByteLength,
        );
        const tal = parseTalBlock(block);
        malformedTalCount += tal.malformed;
        if (tal.malformed > 0) {
          diagnostics.push({ code: 'malformed-tal', message: `记录 ${recordIndex} 注释块有 ${tal.malformed} 处结构破坏，已按能解析的部分收下` });
        }
        if (rawStartsExact[recordIndex] === null) {
          const onset = recordStartOnset(tal);
          if (onset !== null) rawStartsExact[recordIndex] = onset;
        }
        for (const ev of tal.events) {
          annotations.push({
            onset: ev.onset,
            durationS: ev.duration ? ev.duration.seconds : null,
            text: ev.text,
            recordIndex,
          });
        }
      }
    }
  }

  // 重定基：t=0 挪到首记录起点（首条记录的时间保持注释；EDFlib/pyedflib/edfcore 同约定）。
  // 相减在精确有理数域完成，最后只取一次 f64（避免 1 ulp 级浮点累计）。
  const t0 = rawStartsExact[0] ?? { numerator: 0n, denominator: 1n };
  const recordStartsS = new Float64Array(recordCount);
  let timelineSource;
  if (header.plus === 'D') {
    timelineSource = 'timekeeping';
    let carry = 0;
    for (let i = 0; i < recordCount; i += 1) {
      if (rawStartsExact[i] !== null) {
        recordStartsS[i] = exactSubSeconds(rawStartsExact[i], t0).seconds;
        carry = recordStartsS[i];
      } else {
        // 该记录没写时间保持注释：按前一条 + 记录时长顺延，并如实记账
        diagnostics.push({ code: 'missing-timekeeping', message: `记录 ${i} 缺时间保持注释，按前一记录起点 + 记录时长顺延` });
        carry += header.recordDurationS;
        recordStartsS[i] = carry;
      }
    }
  } else {
    timelineSource = 'contiguous';
    for (let i = 0; i < recordCount; i += 1) {
      recordStartsS[i] = i * header.recordDurationS;
    }
  }
  const rebased = annotations.map((ev) => ({
    onsetS: exactSubSeconds(ev.onset, t0).seconds,
    durationS: ev.durationS,
    text: ev.text,
    recordIndex: ev.recordIndex,
  }));
  return deepFreeze({
    annotations: rebased,
    recordStartsS,
    timelineSource,
    malformedTalCount,
    diagnostics,
  });
}

/** 惰性时间轴：EDF+D 需要扫描注释通道才知各记录起点；EDF/EDF+C 直接连续推算 */
export async function ensureRecordStarts(source, doc, cache) {
  if (cache.recordStartsS) return cache;
  if (doc.header.plus === 'D') {
    const scan = await scanAnnotations(source, doc);
    cache.recordStartsS = scan.recordStartsS;
    cache.annotationScan = scan;
    cache.durationS = recordCountToDurationS(doc, scan.recordStartsS);
  } else {
    cache.recordStartsS = contiguousRecordStarts(doc.header, doc.recordCount);
    cache.durationS = doc.recordCount * doc.header.recordDurationS;
  }
  return cache;
}

function recordCountToDurationS(doc, starts) {
  const n = starts.length;
  if (n === 0) return 0;
  const last = starts[n - 1];
  const dur = doc.header.recordDurationS;
  return last + (dur > 0 ? dur : 0);
}

/**
 * 读窗口：[startS, startS+durationS) 与各记录时间区间相交的记录，一次性读出
 * 这些记录的连续字节，解交织 + 缩放成每信号 Float32Array（注释通道跳过）。
 * 返回 { startS, endS, recordIndices, recordStartsS, signals }：
 *   signals = [{ index, label, unit, sampleRate, sampleStartS, data }]
 *   data 覆盖选中记录按时间顺序拼接的采样；recordIndices 供调用方对回时间轴
 *   （EDF+D 有空洞时，data 跨洞拼接，不能按 sampleRate 均匀铺时间）。
 */
export async function readSignalWindow(source, doc, recordStartsS, startS, durationS) {
  const { header, recordCount } = doc;
  if (!(Number.isFinite(startS) && startS >= 0)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, `startS 必须是 >= 0 的有限数，实际 ${startS}`);
  }
  if (!(Number.isFinite(durationS) && durationS > 0)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, `durationS 必须是 > 0 的有限数，实际 ${durationS}`);
  }
  const endS = startS + durationS;
  const n = recordCount;
  const dur = header.recordDurationS;

  const recordIndices = [];
  for (let i = 0; i < n; i += 1) {
    const s = recordStartsS[i];
    // 每条记录覆盖 [起点, 起点+记录时长)——与下一条记录的起点无关（EDF+D 有空洞），
    // 记录时长为 0（纯注释文件）时按时间点命中判定
    const e = s + (dur > 0 ? dur : 0);
    if (dur > 0 ? s < endS && e > startS : s >= startS && s < endS) {
      recordIndices.push(i);
    }
  }
  if (recordIndices.length === 0) {
    return deepFreeze({ startS, endS, recordIndices: [], recordStartsS: [], signals: [] });
  }

  const firstRec = recordIndices[0];
  const spanRecords = recordIndices[recordIndices.length - 1] - firstRec + 1;
  // 空洞窗口：记录不连续时仍读整段（字节连续），只解选中记录——切片次数保持 1 次
  const byteStart = header.headerBytes + firstRec * header.recordByteLength;
  const byteLen = spanRecords * header.recordByteLength;
  if (byteLen > LIMITS.MAX_WINDOW_BYTES) {
    throw new EdfError(
      ERROR_CODES.WINDOW_TOO_LARGE,
      `窗口覆盖 ${byteLen} 字节超过单窗上限 ${LIMITS.MAX_WINDOW_BYTES}，请缩小 durationS`,
    );
  }
  const buf = await source.readBytes(byteStart, byteLen);

  const signals = dataSignals(doc).map((sig) => {
    const digital = decodeSignalRecords(buf, header, sig.index, spanRecords);
    const physical = scaleSamples(digital, sig);
    // 选中记录之外（空洞）的数据清零不产——只保留时间上真实选中的记录段
    const perRec = sig.samplesPerRecord;
    const data = new Float32Array(perRec * recordIndices.length);
    for (let k = 0; k < recordIndices.length; k += 1) {
      const r = recordIndices[k] - firstRec;
      data.set(physical.subarray(r * perRec, (r + 1) * perRec), k * perRec);
    }
    return {
      index: sig.index,
      label: sig.label,
      unit: sig.unit,
      sampleRate: signalSampleRate(header, sig),
      sampleStartS: recordStartsS[firstRec],
      data,
    };
  });

  return deepFreeze({
    startS,
    endS,
    recordIndices,
    recordStartsS: recordIndices.map((i) => recordStartsS[i]),
    signals,
  });
}
