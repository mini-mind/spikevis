/**
 * EDF 读取 worker 入口（对齐 nwb worker/nwbWorker.js 的骨架）。
 *
 * File 跨线程方案：主线程 postMessage 把 File/Blob 克隆引用过来（structured clone
 * 对 Blob 是引用克隆，零复制），worker 内用 createBlobSource 建供给、openEdfSource
 * 打开；此后所有窗口读取的 slice 与解码都在本 worker 内完成——大文件分窗、主线程
 * 不卡。数据回传（每信号 Float32Array buffer）走 transferable 零拷贝。
 *
 * 纪律：同一 worker 串行处理（doc/source 状态非线程安全）；未知 op 直接报错。
 */

import { ERROR_CODES } from '../errors.js';
import { createBlobSource } from '../bytesSource.js';
import { openEdfSource, ensureRecordStarts, readSignalWindow, scanAnnotations, signalSampleRate } from '../reader.js';
import { readFilteredSignalWindow } from '../filter.js';
import { OPS, normalizeError, isRequest, EdfWorkerError } from './protocol.js';

/** 当前打开的文件状态（同一时刻只挂一个文件） */
const state = { source: null, doc: null, cache: {} };

function closeCurrentFile() {
  state.source = null;
  state.doc = null;
  state.cache = {};
}

/** worker 模式的 meta 快照（与 EdfSession inline 模式同形） */
function buildMeta(source, doc) {
  const { header, recordCount } = doc;
  return {
    format: header.variant,
    plus: header.plus,
    patientId: header.patient,
    recordingId: header.recording,
    startDate: header.startDate,
    startTime: header.startTime,
    startDateTimeIso: header.startDateTimeIso,
    /** 名义时长 = 记录数 × 记录时长（header 口径）；EDF+D 真实时间轴见 recordStartsS */
    durationS: recordCount * header.recordDurationS,
    recordCount,
    recordCountSource: doc.recordCountSource,
    recordDurationS: header.recordDurationS,
    headerBytes: header.headerBytes,
    fileSize: source.byteLength,
    diagnostics: doc.diagnostics,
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
}

const handlers = {
  /** EDF 解析是纯 JS（无 wasm 加载），init 即回 */
  [OPS.INIT]: async () => ({ ready: true }),

  /** payload.blob: File/Blob（structured clone 引用）。换文件先补一次 close（防泄漏） */
  [OPS.OPEN_BLOB]: async (payload) => {
    if (!payload.blob || typeof payload.blob.slice !== 'function') {
      throw new EdfWorkerError(ERROR_CODES.BAD_INPUT, 'openBlob 需要 Blob/File 对象');
    }
    closeCurrentFile();
    const source = createBlobSource(payload.blob);
    const doc = await openEdfSource(source);
    state.source = source;
    state.doc = doc;
    state.cache = {};
    return { meta: buildMeta(source, doc) };
  },

  [OPS.CLOSE_FILE]: async () => {
    closeCurrentFile();
    return {};
  },

  /** { startS, durationS, filter? } -> 窗口；滤波关闭走原路径，开启时在 worker 内带上下文缓冲零相位滤波 */
  [OPS.READ_WINDOW]: async (payload) => {
    if (!state.doc) throw new EdfWorkerError(ERROR_CODES.BAD_INPUT, '尚未打开文件');
    await ensureRecordStarts(state.source, state.doc, state.cache);
    if (!payload.filter) {
      return readSignalWindow(state.source, state.doc, state.cache.recordStartsS, payload.startS, payload.durationS);
    }
    if (!state.cache.filterKernels) state.cache.filterKernels = new Map();
    return readFilteredSignalWindow(
      state.source,
      state.doc,
      state.cache.recordStartsS,
      payload.startS,
      payload.durationS,
      payload.filter,
      state.cache.filterKernels,
    );
  },

  /** 全量注释（worker 内缓存一次；同时确定 EDF+D 时间轴） */
  [OPS.READ_ANNOTATIONS]: async () => {
    if (!state.doc) throw new EdfWorkerError(ERROR_CODES.BAD_INPUT, '尚未打开文件');
    if (!state.cache.annotationScan) {
      state.cache.annotationScan = await scanAnnotations(state.source, state.doc);
    }
    return { annotations: state.cache.annotationScan.annotations };
  },

  [OPS.PING]: async (payload) => ({ t: payload.t }),
};

/** op -> 是否需要 transferable 回传（窗口读回传每信号 Float32Array 的 buffer） */
function transferablesFor(op, result) {
  if (op === OPS.READ_WINDOW && result && Array.isArray(result.signals)) {
    return result.signals.map((s) => s.data.buffer).filter((b) => b instanceof ArrayBuffer);
  }
  return [];
}

// 注意：不要声明 `const self = globalThis` 这类模块级遮蔽——worker chunk 打包成单文件
// IIFE 时可能被 emscripten/工具胶水读全局 self（nwbWorker 实测踩过，P54 同类坑）。
const workerScope = /** @type {WorkerGlobalScope} */ (globalThis);

/** 串行处理队列：消息按到达顺序逐条处理完再取下一条 */
let queue = Promise.resolve();

workerScope.onmessage = (ev) => {
  const msg = ev.data;
  if (!isRequest(msg)) {
    // 非协议形状的包：没有 id 可回，直接丢弃并打错（不猜）
    workerScope.postMessage({ ok: false, error: normalizeError(new EdfWorkerError(ERROR_CODES.WORKER_INTERNAL, `非法请求包：${JSON.stringify(msg)?.slice(0, 120)}`)) });
    return;
  }
  queue = queue.then(async () => {
    const handler = handlers[msg.op];
    if (!handler) {
      workerScope.postMessage({ id: msg.id, ok: false, error: { code: ERROR_CODES.WORKER_INTERNAL, message: `未知 op：${msg.op}` } });
      return;
    }
    try {
      const result = await handler(msg);
      workerScope.postMessage({ id: msg.id, ok: true, ...result }, transferablesFor(msg.op, result));
    } catch (e) {
      workerScope.postMessage({ id: msg.id, ok: false, error: normalizeError(e) });
    }
  });
};
