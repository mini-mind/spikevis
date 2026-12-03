/**
 * 主线程侧 Promise RPC（对齐 nwb worker/client.js）。
 *
 * 职责：建 worker（Vite new URL 引法，唯一允许的引法）、id 配对、transferable
 * 传递、超时与错误归一。主线程其他文件不直接碰 worker 全局。
 */

import { OPS, ERROR_CODES, EdfWorkerError, isResponse } from './protocol.js';

const INIT_TIMEOUT_MS = 10000;
const OPEN_TIMEOUT_MS = 10000;
const ANNOTATION_TIMEOUT_MS = 60000; // 全文件注释扫描可能跨数百 MB，超时放宽
const DEFAULT_TIMEOUT_MS = 10000;

export class EdfWorkerClient {
  constructor() {
    // Vite: worker-import-meta-url 插件原生支持；构建时成为自包含 worker chunk
    this.worker = new Worker(new URL('./edfWorker.js', import.meta.url), { type: 'module' });
    this.seq = 0;
    this.pending = new Map();
    this.terminated = false;

    this.worker.onmessage = (ev) => this._onMessage(ev.data);
    this.worker.onerror = (ev) => {
      this._failAll(new EdfWorkerError(ERROR_CODES.WORKER_INTERNAL, `worker 内部错误：${ev?.message ?? 'unknown'}`));
    };
    this.worker.onmessageerror = () => {
      this._failAll(new EdfWorkerError(ERROR_CODES.WORKER_INTERNAL, 'worker 消息反序列化失败'));
    };
  }

  /**
   * 发一个请求并等配对响应。payload 里如果要 transfer，用 opts.transfer 传
   * transferable 列表（postMessage 第二参）。
   */
  call(op, payload = {}, opts = {}) {
    if (this.terminated) {
      return Promise.reject(new EdfWorkerError(ERROR_CODES.WORKER_INTERNAL, 'worker 已终止'));
    }
    const id = (this.seq += 1);
    const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new EdfWorkerError(ERROR_CODES.WORKER_INTERNAL, `op=${op} 超时（${timeoutMs}ms）`));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (v) => { clearTimeout(timer); resolve(v); },
        reject: (e) => { clearTimeout(timer); reject(e); },
        op,
      });
      try {
        this.worker.postMessage({ id, op, ...payload }, opts.transfer ?? []);
      } catch (e) {
        this.pending.delete(id);
        clearTimeout(timer);
        reject(new EdfWorkerError(ERROR_CODES.WORKER_INTERNAL, `postMessage 失败：${e?.message ?? e}`));
      }
    });
  }

  /** 初始化（EDF 纯 JS 无外部 wasm，回包即时），超时归 workerFailed */
  init() {
    return this.call(OPS.INIT, {}, { timeoutMs: INIT_TIMEOUT_MS });
  }

  /**
   * 打开文件：File/Blob 结构化克隆引用给 worker（不占 transferable 名额，见
   * protocol.js 头注释的设计决策）。返回 { header 摘要, recordCount, meta 快照 }。
   */
  openBlob(blob) {
    return this.call(OPS.OPEN_BLOB, { blob }, { timeoutMs: OPEN_TIMEOUT_MS });
  }

  closeFile() {
    return this.call(OPS.CLOSE_FILE, {});
  }

  /**
   * 按时间窗读信号：返回 { startS, endS, recordIndices, recordStartsS, signals }，
   * signals[].data 的 buffer 由 worker transfer 过来（零拷贝）。
   * filter 为 null/未传时 worker 直走未滤波路径；传入启用的滤波配置时在 worker 内
   * 按上下文缓冲零相位滤波后裁回目标窗口。
   */
  readWindow(startS, durationS, filter = null) {
    const payload = filter ? { startS, durationS, filter } : { startS, durationS };
    return this.call(OPS.READ_WINDOW, payload);
  }

  /** 全量注释（worker 内已缓存），注释是小对象数组，JSON 克隆回传 */
  readAnnotations() {
    return this.call(OPS.READ_ANNOTATIONS, {}, { timeoutMs: ANNOTATION_TIMEOUT_MS });
  }

  ping(t) {
    return this.call(OPS.PING, { t });
  }

  /** 终止：拒绝全部 pending + terminate（幂等） */
  terminate() {
    if (this.terminated) return;
    this.terminated = true;
    this._failAll(new EdfWorkerError(ERROR_CODES.WORKER_INTERNAL, 'worker 已被终止'));
    try { this.worker.terminate(); } catch (e) { /* 已终止则忽略 */ }
  }

  _onMessage(msg) {
    if (!isResponse(msg)) return;
    const entry = this.pending.get(msg.id);
    if (!entry) return;
    this.pending.delete(msg.id);
    if (msg.ok) {
      entry.resolve(msg);
    } else {
      const code = typeof msg.error?.code === 'string' ? msg.error.code : ERROR_CODES.WORKER_INTERNAL;
      entry.reject(new EdfWorkerError(code, msg.error?.message ?? 'worker 错误'));
    }
  }

  _failAll(err) {
    for (const entry of this.pending.values()) {
      entry.reject(err);
    }
    this.pending.clear();
  }
}
