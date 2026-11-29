/**
 * 主线程侧 Promise RPC（design-tech §1.2 worker/client.js）。
 *
 * 职责：建 worker（Vite new URL 引法，唯一允许的引法 §2.4）、id 配对、
 * transferable 传递、超时与错误归一。主线程其他文件不直接碰 worker 全局。
 */

import { OPS, ERROR_CODES, NwbWorkerError, isResponse } from './protocol.js';

const INIT_TIMEOUT_MS = 30000;
const OPEN_TIMEOUT_MS = 30000;
const DEFAULT_TIMEOUT_MS = 10000;

export class NwbWorkerClient {
  constructor() {
    // Vite: worker-import-meta-url 插件原生支持；构建时成为自包含 worker chunk
    this.worker = new Worker(new URL('./nwbWorker.js', import.meta.url), { type: 'module' });
    this.seq = 0;
    this.pending = new Map();
    this.terminated = false;

    this.worker.onmessage = (ev) => this._onMessage(ev.data);
    this.worker.onerror = (ev) => {
      this._failAll(new NwbWorkerError(ERROR_CODES.WORKER_INTERNAL, `worker 内部错误：${ev?.message ?? 'unknown'}`));
    };
    this.worker.onmessageerror = () => {
      this._failAll(new NwbWorkerError(ERROR_CODES.WORKER_INTERNAL, 'worker 消息反序列化失败'));
    };
  }

  /**
   * 发一个请求并等配对响应。payload 里如果要 transfer，用 opts.transfer 传
   * transferable 列表（postMessage 第二参）。
   */
  call(op, payload = {}, opts = {}) {
    if (this.terminated) {
      return Promise.reject(new NwbWorkerError(ERROR_CODES.WORKER_INTERNAL, 'worker 已终止'));
    }
    const id = (this.seq += 1);
    const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new NwbWorkerError(ERROR_CODES.WORKER_INTERNAL, `op=${op} 超时（${timeoutMs}ms）`));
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
        reject(new NwbWorkerError(ERROR_CODES.WORKER_INTERNAL, `postMessage 失败：${e?.message ?? e}`));
      }
    });
  }

  /** 打开文件：读成 ArrayBuffer（transferable）交 worker MEMFS 整读（裁定二） */
  async openBytes(file) {
    const buf = await file.arrayBuffer();
    return this.call(OPS.OPEN_BYTES, { bytes: buf }, { transfer: [buf], timeoutMs: OPEN_TIMEOUT_MS });
  }

  /** 文件类型嗅探（自动识别轮）：不占当前文件状态，返回 { hdf5, isNwbLike, detail? } */
  async sniffBytes(file) {
    const buf = await file.arrayBuffer();
    return this.call(OPS.SNIFF_BYTES, { bytes: buf }, { transfer: [buf], timeoutMs: OPEN_TIMEOUT_MS });
  }

  /** 初始化（h5wasm ready），超时按 design-tech §2.1 归 workerFailed */
  init() {
    return this.call(OPS.INIT, {}, { timeoutMs: INIT_TIMEOUT_MS });
  }

  closeFile() {
    return this.call(OPS.CLOSE_FILE, {});
  }

  readMeta() {
    return this.call(OPS.READ_META);
  }

  readUnitsTable() {
    return this.call(OPS.READ_UNITS_TABLE);
  }

  /** 返回 { data: ArrayBuffer, offsets: ArrayBuffer, dtype, count }（buffer 由 worker transfer 过来） */
  readRaggedRows(col, rowStart, rowEnd) {
    return this.call(OPS.READ_RAGGED_ROWS, { col, rowStart, rowEnd });
  }

  readColumn(tablePath, col, rowRange = null) {
    return this.call(OPS.READ_COLUMN, { tablePath, col, rowRange });
  }

  readAttributes(path) {
    return this.call(OPS.READ_ATTRIBUTES, { path });
  }

  ping(t) {
    return this.call(OPS.PING, { t });
  }

  /** 终止：拒绝全部 pending + terminate（幂等） */
  terminate() {
    if (this.terminated) return;
    this.terminated = true;
    this._failAll(new NwbWorkerError(ERROR_CODES.WORKER_INTERNAL, 'worker 已被终止'));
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
      entry.reject(new NwbWorkerError(code, msg.error?.message ?? 'worker 错误'));
    }
  }

  _failAll(err) {
    for (const entry of this.pending.values()) {
      entry.reject(err);
    }
    this.pending.clear();
  }
}
