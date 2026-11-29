/**
 * worker 消息协议常量与错误类型（主线程 / worker 双方共用，零依赖）。
 *
 * 消息形态（design-tech §2.1）：
 *   请求  { id, op, ...payload }
 *   响应  { id, ok: true, ...result } | { id, ok: false, error: { code, message } }
 * id 由 client 递增分配，worker 按 id 回包；同一 worker 串行处理。
 */

/** op 名称常量 */
export const OPS = Object.freeze({
  INIT: 'init',
  OPEN_BYTES: 'openBytes',
  /** 文件类型嗅探（自动识别轮）：试开 HDF5，查根级 /units 或 /general 组，不占当前文件状态 */
  SNIFF_BYTES: 'sniffBytes',
  CLOSE_FILE: 'closeFile',
  READ_META: 'readMeta',
  READ_UNITS_TABLE: 'readUnitsTable',
  READ_RAGGED_ROWS: 'readRaggedRows',
  READ_COLUMN: 'readColumn',
  READ_ATTRIBUTES: 'readAttributes',
  PING: 'ping',
});

/** 错误码集合（worker 抛、client 归一、UI 按 i18n key 显示） */
export const ERROR_CODES = Object.freeze({
  NOT_HDF5: 'not-hdf5',
  OPEN_FAILED: 'open-failed',
  NO_UNITS: 'no-units',
  NO_INDEX: 'no-index',
  COLUMN_FAILED: 'column-failed',
  WORKER_INTERNAL: 'worker-internal',
});

/**
 * h5wasm 期望钉扎版本（design-tech §2.4：package.json 精确钉 0.10.3）。
 * h5wasm 运行时不暴露版本号（实测 0.10.3 无 VERSION/属性导出），init 回包用本常量
 * 标注「期望钉扎版本」；升级依赖时须同步改 package.json 与此处，并以 Node 对数脚本复核。
 */
export const H5WASM_VERSION_PINNED = '0.10.3';

/** worker 侧错误：code ∈ ERROR_CODES */
export class NwbWorkerError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'NwbWorkerError';
    this.code = code;
  }
}

/** 任意异常归一成 { code, message }：NwbWorkerError 原样透传，其余归 worker-internal */
export function normalizeError(err) {
  if (err instanceof NwbWorkerError) {
    return { code: err.code, message: err.message };
  }
  return { code: ERROR_CODES.WORKER_INTERNAL, message: err?.message ?? String(err) };
}

/**
 * 请求包合法性：只验信封形状（id 为正整数、op 为字符串）。
 * op 是否认识交给 worker 的分派表 else 分支处理（P48）——这样未知 op 能按 id
 * 回 worker-internal 错误包，调用方不会干等超时。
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
