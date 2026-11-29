/**
 * 文件级元数据读取（design-tech §1.2 nwbMeta.js，worker 内执行的纯函数）。
 *
 * NWB 规范里 identifier / session_description / session_start_time 是根级属性，
 * 但语料实测（testdata-manifest §5）这批文件把它们存成根级标量数据集——
 * 两种存法都兼容：先查根属性，再查同名数据集。
 */

import { ERROR_CODES, NwbWorkerError } from './protocol.js';

function isDataset(entity) {
  return entity !== null && entity !== undefined && typeof entity.keys !== 'function';
}

/** 根级字符串字段：属性优先、数据集兜底；两处都没有返回 null */
function readRootString(file, name) {
  // 1) 根属性（标量字符串属性实测直接是 string；引用型属性是单元素数组）
  const attr = file.attrs ? file.attrs[name] : undefined;
  if (attr) {
    let v = attr.value;
    if (Array.isArray(v) && v.length === 1) v = v[0];
    if (typeof v === 'string') return v;
    if (typeof v === 'number' || typeof v === 'bigint') return String(v);
  }
  // 2) 根级标量数据集（falcon 语料的存法）
  const ds = file.get(name);
  if (ds && isDataset(ds)) {
    const v = ds.value;
    if (typeof v === 'string') return v;
    if (typeof v === 'number' || typeof v === 'bigint') return String(v);
  }
  return null;
}

/**
 * readMeta op 的实现：identifier / session_description / session_start_time /
 * 根 keys / /units 存在性（§2.1：hasUnits 在这里判）。
 */
export function readMeta(file) {
  const rootKeys = [...file.keys()];
  let hasUnits = false;
  const unitsEntity = file.get('units');
  if (unitsEntity && typeof unitsEntity.keys === 'function') {
    const keys = [...unitsEntity.keys()];
    hasUnits = keys.includes('spike_times') && keys.includes('spike_times_index');
  }
  return {
    identifier: readRootString(file, 'identifier'),
    sessionDescription: readRootString(file, 'session_description'),
    sessionStartTime: readRootString(file, 'session_start_time'),
    rootKeys,
    hasUnits,
  };
}

/** openBytes 后的 HDF5 魔数校验：\\x89HDF\\r\\n\\x1a\\n */
export function checkHdf5Magic(bytes) {
  const sig = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];
  if (!bytes || bytes.length < sig.length) return false;
  for (let i = 0; i < sig.length; i += 1) {
    if (bytes[i] !== sig[i]) return false;
  }
  return true;
}

/** 供 worker openBytes 用的校验包装（坏魔数 -> not-hdf5） */
export function assertHdf5Bytes(bytes) {
  if (!checkHdf5Magic(bytes)) {
    throw new NwbWorkerError(ERROR_CODES.NOT_HDF5, '文件头不是 HDF5 魔数（\\x89HDF），不是合法 NWB/HDF5 文件');
  }
}
