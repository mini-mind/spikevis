/**
 * EDF worker 消息协议常量与错误类型（主线程 / worker 双方共用）。
 *
 * 消息形态（对齐 nwb 三件套）：
 *   请求  { id, op, ...payload }
 *   响应  { id, ok: true, ...result } | { id, ok: false, error: { code, message } }
 * id 由 client 递增分配，worker 按 id 回包；同一 worker 串行处理。
 */

import { ERROR_CODES, EdfError, normalizeEdfError } from '../errors.js';

// 错误码集合的唯一源头在 ../errors.js；这里转发（client/外层从 protocol 引，对齐 nwb 结构）
export { ERROR_CODES };

/** op 名称常量 */
export const OPS = Object.freeze({
  INIT: 'init',
  /** 传 Blob/File（structured clone 引用克隆）给 worker，worker 内建 blob 供给并打开 */
  OPEN_BLOB: 'openBlob',
  CLOSE_FILE: 'closeFile',
  READ_WINDOW: 'readWindow',
  READ_ANNOTATIONS: 'readAnnotations',
  PING: 'ping',
});

/**
 * File 跨线程设计决策（为什么 blob 放 worker 侧、而不是主线程读字节 postMessage）：
 * 1. File/Blob 经 postMessage 结构化克隆的是"引用"（底层只读数据不复制，代价 O(1)），
 *   worker 拿到后 blob.slice(offset, end).arrayBuffer() 只把请求窗口的字节真正读进来，
 *   天然满足"大文件分窗、主线程不卡"；若反过来主线程读窗口再 transfer，解码调度
 *   仍要回主线程做切片编排，主线程照样参与每次 I/O。
 * 2. transfer 列表方式对 File 不可移植（File 不是 Transferable），依赖"引用克隆"
 *   这一 structured clone 保证行为，不占用 transferable 名额。
 * 3. 数据回传仍走 transferable：readWindow 的每信号 Float32Array buffer 以 transfer
 *   回主线程，零拷贝。
 */

/** worker 侧错误：code ∈ ERROR_CODES */
export class EdfWorkerError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'EdfWorkerError';
    this.code = code;
  }
}

/** open 失败错误码 -> EdfOpenError 文案码（未知码不映射，返回 null 由调用方兜 workerFailed） */
export function toOpenErrorCode(err) {
  if (err instanceof EdfError || err instanceof EdfWorkerError) {
    const known = new Set(Object.values(ERROR_CODES));
    if (known.has(err.code) && err.code !== ERROR_CODES.WORKER_INTERNAL && err.code !== ERROR_CODES.CLOSED) {
      return err.code;
    }
  }
  return null;
}

/** 任意异常归一成 { code, message }：EdfError/EdfWorkerError 原样透传，其余归 worker-internal */
export function normalizeError(err) {
  if (err instanceof EdfWorkerError) {
    return { code: err.code, message: err.message };
  }
  return normalizeEdfError(err);
}

/**
 * 请求包合法性：只验信封形状（id 为正整数、op 为字符串）。
 * op 是否认识交给 worker 的分派表 else 分支处理（P48）——未知 op 按 id 回
 * worker-internal 错误包，调用方不会干等超时。
 */
export function isRequest(msg) {
  return (
    msg !== null
    && typeof msg === 'object'
    && typeof msg.id === 'number'
    && Number.isInteger(msg.id)
    && msg.id > 0
    && typeof msg.op === 'string'
  );
}

/** 响应包判定：按 ok 字段区分成功/失败 */
export function isResponse(msg) {
  return msg !== null && typeof msg === 'object' && typeof msg.id === 'number' && typeof msg.ok === 'boolean';
}
