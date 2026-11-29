/**
 * src/core/nwb/ 模块唯一公共出口（design-tech §1.1：UI 层只准 import 这里）。
 *
 * 本模块零 Vue / Element Plus / src/core 依赖，只依赖 h5wasm 与 JS 标准库；
 * 整目录可搬迁（机制五）。h5wasm 只在 worker 侧（worker/nwbWorker.js）引入。
 */

export { NwbSession, NwbOpenError } from './session.js';
export { createLabelStore, LABEL_VALUES } from './labelStore.js';
export { crc32, createZip } from './zipStore.js';
export { buildPhyExport, writeNpy, roundHalfEven, DEFAULT_SAMPLE_RATE, EXPORT_FILE_NAMES } from './exportPhy.js';
export { NwbWorkerError, OPS, ERROR_CODES, H5WASM_VERSION_PINNED } from './worker/protocol.js';
