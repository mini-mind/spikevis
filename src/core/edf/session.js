/**
 * EdfSession：EDF/EDF+/BDF 线的门面对象（对齐 NwbSession 风格）。
 *
 * 打开 -> 元数据 -> 按时间窗读信号（Float32Array）-> 注释列表（缓存）-> 关闭。
 *
 * 两种打开方式（design 决策见 worker/edfWorker.js 头注释）：
 * - 浏览器：EdfSession.open(fileOrBlob) —— File 经 structured clone（引用克隆，
 *   零拷贝零复制）交给 worker，字节读取与解码全部在 worker 内完成，主线程不卡；
 * - node/注入：EdfSession.open(source, ...) —— 直接传字节供给
 *   （createMemorySource(...) 或任何 { byteLength, readBytes }），纯逻辑在本线程跑，
 *   供 node --test 与对拍脚本使用。
 *
 * UI 层只准 import 本模块的 index.js。
 */

import { ERROR_CODES, EdfError, deepFreeze } from './errors.js';
import { isBytesSource } from './bytesSource.js';
import { openEdfSource, ensureRecordStarts, readSignalWindow, scanAnnotations, signalSampleRate } from './reader.js';
import { readFilteredSignalWindow } from './filter.js';
import { EdfWorkerClient } from './worker/client.js';
import { OPS, EdfWorkerError, toOpenErrorCode } from './worker/protocol.js';

/** 打开失败错误：code ∈ { too-short, bad-header, bad-signal-count, unsupported-format,
 *  too-large, too-many-signals, bad-input, workerFailed }（文案 key 与 UI 一一对应） */
export class EdfOpenError extends Error {
  constructor(code, detail, message) {
    super(message);
    this.name = 'EdfOpenError';
    this.code = code;
    this.detail = detail;
  }
}

export class EdfSession {
  constructor(opts = {}) {
    this._opts = opts;
    this._client = null;      // worker 模式的 RPC 客户端；inline 模式为 null
    this._source = null;      // inline 模式的字节供给
    this._doc = null;         // inline 模式的打开结果 { header, recordCount, ... }
    this._metaRaw = null;     // worker 模式从 worker 取回的规范头 + 记录数
    this._cache = {};         // 时间轴与注释缓存（惰性）
    this._annotations = null; // 注释扫描缓存
    this._closed = false;
  }

  /**
   * 打开（判据跑前写死：任何失败抛 EdfOpenError{code}；失败时资源已回收，可直接丢弃）。
   * @param {Blob|File|{byteLength,readBytes}} input Blob/File（worker 模式）或字节供给（inline 模式）
   * @param {object} opts { onProgress?: (stage)=>void }
   */
  static async open(input, opts = {}) {
    const session = new EdfSession(opts);
    try {
      await session._open(input);
      return session;
    } catch (e) {
      try { await session.close(); } catch (closeErr) { /* 关闭失败不掩盖原错误 */ }
      throw session._toOpenError(e);
    }
  }

  async _open(input) {
    const progress = this._opts.onProgress ?? (() => {});
    const isBlobLike = input
      && typeof input === 'object'
      && typeof input.slice === 'function'
      && typeof input.arrayBuffer === 'function';
    if (isBlobLike) {
      // worker 模式：File/Blob 克隆引用给 worker，读与解码都在 worker 侧
      progress('worker');
      this._client = new EdfWorkerClient();
      await this._client.init();
      progress('open');
      this._metaRaw = deepFreeze((await this._client.openBlob(input)).meta);
      return;
    }
    if (isBytesSource(input)) {
      // inline 模式（node 测试 / source 注入）：纯逻辑直接在本线程跑
      progress('open');
      this._source = input;
      this._doc = await openEdfSource(input);
      return;
    }
    throw new EdfError(ERROR_CODES.BAD_INPUT, 'EdfSession.open 需要 Blob/File 对象或 { byteLength, readBytes } 字节供给');
  }

  _ensureOpen() {
    if (this._closed) {
      throw new EdfError(ERROR_CODES.CLOSED, '会话已关闭，禁止继续使用');
    }
    if (!this._doc && !this._client) {
      throw new EdfError(ERROR_CODES.BAD_INPUT, '会话尚未打开');
    }
  }

  /** 元数据快照（深冻结）：patient/recording id、开始时间、时长、记录数、信号列表 */
  get meta() {
    this._ensureOpen();
    const raw = this._doc ? this._frozenInlineMeta() : this._metaRaw;
    return raw;
  }

  _frozenInlineMeta() {
    if (this._metaRaw) return this._metaRaw;
    const { header, recordCount } = this._doc;
    const meta = {
      format: header.variant,
      plus: header.plus,
      patientId: header.patient,
      recordingId: header.recording,
      startDate: header.startDate,
      startTime: header.startTime,
      startDateTimeIso: header.startDateTimeIso,
      durationS: recordCount * header.recordDurationS,
      recordCount,
      recordCountSource: this._doc.recordCountSource,
      recordDurationS: header.recordDurationS,
      headerBytes: header.headerBytes,
      fileSize: this._source.byteLength,
      diagnostics: this._doc.diagnostics,
      signals: header.signals.map((sig) => ({
        index: sig.index,
        label: sig.label,
        unit: sig.unit,
        sampleRate: signalSampleRate(header, sig),
        physicalMin: sig.physicalMin,
        physicalMax: sig.physicalMax,
        digitalMin: sig.digitalMin,
        digitalMax: sig.digitalMax,
        samplesPerRecord: sig.samplesPerRecord,
        isAnnotation: sig.isAnnotation,
      })),
    };
    this._metaRaw = deepFreeze(meta);
    return this._metaRaw;
  }

  /**
   * 按时间窗读信号：[startS, startS + durationS) 与之相交的记录，每信号缩放后的
   * Float32Array（注释通道跳过）。EDF+D 文件首窗前会先惰性扫一次注释通道拿时间轴。
   * filter 可选：未传或关闭时直走未滤波原路径；启用时按核半长扩展读上下文并做零相位滤波。
   * 返回 { startS, endS, recordIndices, recordStartsS, signals }。
   */
  async readWindow(startS, durationS, filter = null) {
    this._ensureOpen();
    if (this._client) {
      const res = await this._client.readWindow(startS, durationS, filter);
      return {
        startS: res.startS,
        endS: res.endS,
        recordIndices: res.recordIndices,
        recordStartsS: res.recordStartsS,
        signals: res.signals,
      };
    }
    await ensureRecordStarts(this._source, this._doc, this._cache);
    if (!filter) {
      return readSignalWindow(this._source, this._doc, this._cache.recordStartsS, startS, durationS);
    }
    if (!this._cache.filterKernels) this._cache.filterKernels = new Map();
    return readFilteredSignalWindow(
      this._source,
      this._doc,
      this._cache.recordStartsS,
      startS,
      durationS,
      filter,
      this._cache.filterKernels,
    );
  }

  /**
   * 全量注释（缓存）：[{onsetS, durationS, text, recordIndex}]，onsetS 重定基到首
   * 记录起点。EDF+D 文件的首次调用同时确定时间轴（与 readWindow 共用缓存）。
   */
  async annotations() {
    this._ensureOpen();
    if (this._client) {
      if (this._annotations) return this._annotations;
      const res = await this._client.readAnnotations();
      this._annotations = deepFreeze(res.annotations);
      return this._annotations;
    }
    if (!this._annotations) {
      const scan = this._cache.annotationScan ?? await scanAnnotations(this._source, this._doc);
      this._cache.annotationScan = scan;
      this._cache.recordStartsS = scan.recordStartsS;
      this._annotations = scan.annotations;
    }
    return this._annotations;
  }

  /**
   * 关闭（幂等）：worker 模式 terminate worker；inline 模式清引用。换文件前必须调。
   */
  async close() {
    if (this._closed) return;
    this._closed = true;
    if (this._client) {
      try { await this._client.closeFile(); } catch (e) { /* 关闭失败不阻断 terminate */ }
      this._client.terminate();
      this._client = null;
    }
    this._source = null;
    this._doc = null;
    this._metaRaw = null;
    this._cache = {};
    this._annotations = null;
  }

  /** 任意异常 -> EdfOpenError（已知码映射，未知/失败一律 workerFailed） */
  _toOpenError(e) {
    if (e instanceof EdfOpenError) return e;
    const code = toOpenErrorCode(e);
    if (code) {
      const detail = e?.code ?? 'unknown';
      return new EdfOpenError(code, detail, e?.message ?? String(e));
    }
    return new EdfOpenError('workerFailed', 'unknown', e?.message ?? String(e));
  }
}

export { OPS, ERROR_CODES, EdfWorkerError };
