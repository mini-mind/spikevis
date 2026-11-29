/**
 * NWB 读取 worker 入口（design-tech §2，G1 按 CONSOLIDATION 裁定二走 MEMFS 整读）。
 *
 * 职责：h5wasm 加载（await ready）、文件字节写入 Emscripten MEMFS 后以 'r' 打开、
 * 按 protocol.js 的 op 分派到 dynamicTable.js / nwbMeta.js 的纯函数、按 id 回包。
 * WORKERFS 挂载（openFile op）是 G2 预研项，G1 不实现（裁定二）。
 *
 * 纪律：同一 worker 串行处理（HDF5 句柄非线程安全）；未知 op 直接报错（P48）；
 * ragged 行区间的数据 buffer 走 transferable 回传（零拷贝）。
 */

import * as h5wasm from 'h5wasm';
import { OPS, ERROR_CODES, H5WASM_VERSION_PINNED, NwbWorkerError, normalizeError, isRequest } from './protocol.js';
import { readMeta, assertHdf5Bytes } from './nwbMeta.js';
import { readUnitsTable, readRaggedRowsSlice, readSingleColumn, readAttributesJson } from './dynamicTable.js';

/** 当前打开的文件状态（同一时刻只挂一个文件，§2.3 坑 6） */
const state = { file: null, name: null };
let fileSeq = 0;
/** 嗅探临时文件序号（与 state.file 相互独立，嗅探不占当前文件状态） */
let sniffSeq = 0;

/** 关闭当前文件（幂等）：先 close HDF5 句柄再 unlink MEMFS 文件 */
function closeCurrentFile() {
  if (state.file) {
    try { state.file.close(); } catch (e) { /* 句柄可能已失效，忽略 */ }
    state.file = null;
  }
  if (state.name) {
    try { h5wasm.FS.unlink(state.name); } catch (e) { /* 文件可能已清理，忽略 */ }
    state.name = null;
  }
}

const handlers = {
  /** h5wasm ready 完成即回（design-tech §2.1：超时归 workerFailed，由 client 侧计时） */
  [OPS.INIT]: async () => {
    await h5wasm.ready;
    return { h5wasmVersion: H5WASM_VERSION_PINNED };
  },

  /**
   * MEMFS 整读打开（裁定二：file.arrayBuffer() -> FS 写入 -> h5wasm 打开）。
   * bytes: ArrayBuffer（transferable，主线程侧已 detach）。
   */
  [OPS.OPEN_BYTES]: async (payload) => {
    if (!payload.bytes || !(payload.bytes instanceof ArrayBuffer)) {
      throw new NwbWorkerError(ERROR_CODES.OPEN_FAILED, 'openBytes 需要 bytes: ArrayBuffer');
    }
    // 换文件先补一次 close（§2.3 坑 3/6：防泄漏、防重复挂载问题）
    closeCurrentFile();
    const bytes = new Uint8Array(payload.bytes);
    assertHdf5Bytes(bytes);
    const name = `nwb_g1_${Date.now()}_${(fileSeq += 1)}.nwb`;
    try {
      h5wasm.FS.writeFile(name, bytes);
      state.name = name;
      state.file = new h5wasm.File(name, 'r');
    } catch (e) {
      closeCurrentFile();
      throw new NwbWorkerError(ERROR_CODES.OPEN_FAILED, `HDF5 打开失败：${e?.message ?? e}`);
    }
    return { fileSize: bytes.length };
  },

  [OPS.CLOSE_FILE]: async () => {
    closeCurrentFile();
    return {};
  },

  /**
   * 文件类型嗅探（自动识别轮）：把字节写进独立的 MEMFS 临时文件试开 HDF5，
   * 检查根级是否有 /units 或 /general 组（NWB 文件必备的两大顶层结构），随后
   * 关句柄并 unlink。不动 state（当前打开的文件不受影响），也永不抛"打不开"——
   * 打不开 HDF5 本身就是嗅探结论之一（hdf5:false，上层按 NIR 试读）。
   * 返回 { hdf5, isNwbLike, detail? }。
   */
  [OPS.SNIFF_BYTES]: async (payload) => {
    if (!payload.bytes || !(payload.bytes instanceof ArrayBuffer)) {
      throw new NwbWorkerError(ERROR_CODES.OPEN_FAILED, 'sniffBytes 需要 bytes: ArrayBuffer');
    }
    const bytes = new Uint8Array(payload.bytes);
    const name = `sniff_${Date.now()}_${(sniffSeq += 1)}.h5`;
    h5wasm.FS.writeFile(name, bytes);
    let file = null;
    try {
      file = new h5wasm.File(name, 'r');
    } catch (e) {
      // 不是合法 HDF5：这就是嗅探结论，不是错误
      try { h5wasm.FS.unlink(name); } catch (e2) { /* 已不存在则忽略 */ }
      return { hdf5: false, isNwbLike: false, detail: `HDF5 打开失败：${e?.message ?? e}` };
    }
    let isNwbLike = false;
    try {
      const keys = [...file.keys()];
      for (const key of ['units', 'general']) {
        if (!keys.includes(key)) continue;
        const entity = file.get(key);
        // 组判定与 readMeta 同款：Group 有 keys() 方法，数据集没有
        if (entity && typeof entity.keys === 'function') {
          isNwbLike = true;
          break;
        }
      }
    } finally {
      try { file.close(); } catch (e) { /* 句柄可能已失效，忽略 */ }
      try { h5wasm.FS.unlink(name); } catch (e) { /* 已不存在则忽略 */ }
    }
    return { hdf5: true, isNwbLike };
  },

  [OPS.READ_META]: async () => {
    if (!state.file) throw new NwbWorkerError(ERROR_CODES.OPEN_FAILED, '尚未打开文件');
    return readMeta(state.file);
  },

  [OPS.READ_UNITS_TABLE]: async () => {
    if (!state.file) throw new NwbWorkerError(ERROR_CODES.OPEN_FAILED, '尚未打开文件');
    return readUnitsTable(state.file, '/units');
  },

  /** { col, rowStart, rowEnd } -> { data, offsets, dtype }，两个 buffer transferable */
  [OPS.READ_RAGGED_ROWS]: async (payload) => {
    if (!state.file) throw new NwbWorkerError(ERROR_CODES.OPEN_FAILED, '尚未打开文件');
    const { col, rowStart, rowEnd } = payload;
    const result = readRaggedRowsSlice(state.file, '/units', col, rowStart, rowEnd);
    return {
      data: result.data.buffer,
      offsets: result.offsets.buffer,
      dtype: result.dtype,
      count: result.data.length,
    };
  },

  /** { tablePath, col, rowRange? } -> ColumnData */
  [OPS.READ_COLUMN]: async (payload) => {
    if (!state.file) throw new NwbWorkerError(ERROR_CODES.OPEN_FAILED, '尚未打开文件');
    const column = readSingleColumn(state.file, payload.tablePath, payload.col, payload.rowRange ?? null);
    return { column };
  },

  [OPS.READ_ATTRIBUTES]: async (payload) => {
    if (!state.file) throw new NwbWorkerError(ERROR_CODES.OPEN_FAILED, '尚未打开文件');
    return readAttributesJson(state.file, payload.path);
  },

  [OPS.PING]: async (payload) => ({ t: payload.t }),
};

/** op -> 是否需要 transferable 回传（读区间回传两个 buffer） */
function transferablesFor(op, result) {
  if (op === OPS.READ_RAGGED_ROWS && result && result.data instanceof ArrayBuffer) {
    return [result.data, result.offsets];
  }
  return [];
}

// 注意：不要声明 `const self = globalThis` 这类模块级遮蔽——worker chunk 打包成单文件
// IIFE 时，h5wasm 的 emscripten 胶水会在模块求值期读全局 `self.location`，
// 模块级 `self` 声明会让它落进 TDZ（浏览器冒烟实测踩过，P54 同类坑）。
const workerScope = /** @type {WorkerGlobalScope} */ (globalThis);

/** 串行处理队列：HDF5 句柄非线程安全，消息按到达顺序逐条处理完再取下一条 */
let queue = Promise.resolve();

workerScope.onmessage = (ev) => {
  const msg = ev.data;
  if (!isRequest(msg)) {
    // 非协议形状的包：没有 id 可回，直接丢弃并打错（P48：不猜）
    workerScope.postMessage({ ok: false, error: normalizeError(new NwbWorkerError(ERROR_CODES.WORKER_INTERNAL, `非法请求包：${JSON.stringify(msg)?.slice(0, 120)}`)) });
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
