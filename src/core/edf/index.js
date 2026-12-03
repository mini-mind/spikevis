/**
 * src/core/edf/ 模块唯一公共出口（对齐 src/core/nwb/index.js：UI 层只准 import 这里）。
 *
 * 本模块零 Vue / Element Plus / src/core 其他域依赖，只依赖 JS 标准库
 * （EDF/EDF+/BDF 解析是纯 JS，不依赖 h5wasm）；整目录可搬迁。
 * worker 只在 worker/ 三件套（protocol/client/edfWorker）内引入，引法同 nwb。
 *
 * 文件划分：
 * - errors.js       错误码、EdfError、上限守卫常量、深冻结
 * - bytesSource.js  字节供给接口（Blob / 内存两种实现，大文件只在请求窗口处读）
 * - header.js       主头/信号子头解析纯函数（含三坑防御：增益 0 / 极性反转 / 记录数 -1）
 * - samples.js      Int16/Int24 解交织解码 + 缩放公式
 * - annotations.js  EDF+/BDF+ TAL 解析（onset/duration 十进制定点精确解析）
 * - reader.js       组合层：打开、随机访问窗口、注释全扫描、EDF+D 时间轴
 * - session.js      EdfSession 门面（worker 模式 / source 注入 inline 模式）
 * - eventStore.js   用户标注事件状态 + 自含快照撤销栈（模式对齐 nwb/labelStore）
 * - eventsIo.js     事件标注 TSV 的精确十进制序列化、解析、合并/替换与范围检查
 * - filter.js       零相位 FIR 滤波器设计、应用与带上下文缓冲的窗口滤波
 * - worker/         worker 三件套（protocol/client/edfWorker，引法对齐 nwb）
 */

export { EdfSession, EdfOpenError } from './session.js';
export { EdfError, ERROR_CODES, LIMITS, deepFreeze } from './errors.js';
export { createEventStore, EVENT_LABELS, DEFAULT_REMOVE_TOLERANCE_S } from './eventStore.js';
export {
  ZERO_DECIMAL,
  EVENTS_PARSE_ERROR_CODES,
  EventsParseError,
  decimalEqual,
  decimalCompare,
  formatDecimalExact,
  numberToDecimalExact,
  exactOnsetOf,
  exactDurationOf,
  eventsAreEqual,
  serializeEventsTsv,
  parseEventsTsv,
  countOutOfRangeEvents,
  mergeEvents,
  replaceEvents,
} from './eventsIo.js';
export { createBlobSource, createMemorySource, isBytesSource } from './bytesSource.js';
export {
  parseHeader,
  parseMainHeader,
  parseSignalSubheaders,
  assembleHeader,
  detectVariant,
  computeScale,
  resolveRecordCount,
  parseStartDateTime,
  expandYear,
  MAIN_HEADER_BYTES,
  SIGNAL_SUBHEADER_BYTES,
} from './header.js';
export {
  decodeSignalRecords,
  decodeSignalRecordsInt16,
  decodeSignalRecordsInt24,
  scaleSamples,
  computeSignalBlockOffset,
} from './samples.js';
export { parseTalBlock, parseDecimalExact, recordStartOnset, exactSubSeconds } from './annotations.js';
export {
  openEdfSource,
  readSignalWindow,
  scanAnnotations,
  contiguousRecordStarts,
  ensureRecordStarts,
  dataSignals,
  signalSampleRate,
} from './reader.js';
export { EdfWorkerError, OPS, isRequest, isResponse, normalizeError, toOpenErrorCode } from './worker/protocol.js';
export {
  FILTER_DEFAULTS,
  NOTCH_OPTIONS,
  validateFilterConfig,
  normalizeFilterConfig,
  computeHalfLength,
  designLowpassFir,
  designHighpassFir,
  designBandpassFir,
  designNotchFir,
  designEegFilter,
  applyZeroPhaseFir,
  applyCausalFir,
  readFilteredSignalWindow,
} from './filter.js';
