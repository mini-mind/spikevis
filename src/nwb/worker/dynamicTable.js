/**
 * NWB DynamicTable 逐列解析（design-tech §3，worker 内执行的纯函数）。
 *
 * 只依赖传入的 h5wasm File/Group/Dataset 实体对象（duck typing），不 import h5wasm——
 * 这样同一份代码可以在 Node 里配 h5wasm/node 跑验证脚本（private/g1/b1-verify/）。
 *
 * 关键约定（探针实测，见 private/nwb-probe/REPORT.md 与 b1-verify/probe-*.mjs）：
 * - ragged 列 = 数据本体 `<col>` + 同名 `_index`（累积「行末偏移」），行 r 数据 =
 *   col[idx[r-1] : idx[r]]，首行从 0 起。语料的 spike_times 是「扁平数组+索引」式，
 *   不是 HDF5 vlen。
 * - DynamicTableRegion 列本体是目标表的整数行索引，列数据集的 `table` 属性
 *   （object reference）指向目标表；属性值实测是 [Reference] 单元素数组，需解包后
 *   file.dereference()。
 * - 引用 dtype（object/region reference）列不读值（h5wasm 返回 Reference 实例）。
 * - 出模块边界一律不漏 BigInt：id 等转 Number（P02）。
 */

import { ERROR_CODES, NwbWorkerError } from './protocol.js';
import { H5T_CLASS, numericDtype, typedArrayCtor, decodeFixedStrings, toNumber } from './dtype.js';

/** 二维及以上数值列在快照里保留的预览元素数（与编辑器 valueToPreview 口径一致） */
const MD_PREVIEW_LIMIT = 16;

function isDataset(entity) {
  return entity !== null && entity !== undefined && typeof entity.keys !== 'function';
}

/** 单列解析结果里的 issue 追加器（收集进快照 issues[]） */
function makeIssueSink(issues) {
  return (name, kind, message) => {
    issues.push({ name, kind, message: message ?? '' });
  };
}

/**
 * 解析单个数据集列，返回 ColumnData：
 *   { name, kind, dtype, data, shape, message? }，ragged 列另有 totalLength/perRow/offsets，
 *   dtr 列另有 targetPath，number-md 列只有 preview。
 * 单列失败由调用方 try/catch 兜住（kind:'error'，不致命，§3.4）。
 */
function parseColumn(file, tablePath, keys, col, issues, addIssue) {
  const indexPath = `${tablePath}/${col}_index`;
  const dataPath = `${tablePath}/${col}`;
  const hasIndex = keys.includes(`${col}_index`);

  const ds = file.get(dataPath);
  if (!ds) {
    return { name: col, kind: 'missing', dtype: null, data: null, shape: [], message: 'colnames 列出但数据集不存在' };
  }
  if (!isDataset(ds)) {
    return { name: col, kind: 'unsupported', dtype: null, data: null, shape: [], message: '组型列（如 waveform），G1 不解析' };
  }

  const meta = ds.metadata;
  const shape = (ds.shape ?? []).map(Number);

  // ---- ragged 列：有 <col>_index ----
  if (hasIndex) {
    const idxDs = file.get(indexPath);
    const idxRaw = isDataset(idxDs) ? idxDs.value : null;
    if (!ArrayBuffer.isView(idxRaw)) {
      throw new Error(`ragged 列的 ${col}_index 不是数值数据集`);
    }
    const idxVals = Array.from(idxRaw, toNumber);
    const n = idxVals.length;
    // 累积「行末偏移」-> offsets[n+1]（首行从 0 起）与每行元素数
    const offsets = new Int32Array(n + 1);
    for (let i = 0; i < n; i += 1) offsets[i + 1] = idxVals[i];
    const perRow = new Int32Array(n);
    for (let r = 0; r < n; r += 1) perRow[r] = offsets[r + 1] - offsets[r];

    const dtype = numericDtype(meta);
    const isNumeric1d = dtype !== null && shape.length === 1;
    // ragged 列同时带 `table` 属性 = ragged 形态的 DynamicTableRegion（实测：Indy 语料的
    // units/electrodes 就是这种——本体 int64 行索引 + electrodes_index + table 引用）。
    // design-tech §3.2 第 6 步要求解引用它的 table 属性找电极表，所以不能只当普通
    // ragged-number 漏掉目标表路径；数据本体同样按需读（readRaggedRows 同款路）。
    const raggedTableAttr = ds.attrs ? ds.attrs.table : undefined;
    if (raggedTableAttr) {
      const targetPath = resolveDtrTarget(file, raggedTableAttr);
      addIssue(col, 'dtr', 'ragged 形态的 DynamicTableRegion 列（本体为目标表行索引）');
      return {
        name: col, kind: 'dtr', dtype: isNumeric1d ? dtype : null, data: null, shape,
        totalLength: isNumeric1d ? shape[0] : undefined,
        perRow, offsets, targetPath, ragged: true,
        message: 'ragged DTR：数据按需读，目标表路径见 targetPath',
      };
    }
    if (isNumeric1d) {
      // ragged 数值列（spike_times 是唯一刚需）：数据本体不进表快照，按需读
      return {
        name: col, kind: 'ragged-number', dtype, data: null, shape,
        totalLength: shape[0], perRow, offsets,
      };
    }
    // ragged 字符串/多维列：数据跳过，列标 ragged-unsupported（§3.3）
    addIssue(col, 'ragged-unsupported', 'ragged 列本体非一维数值，数据不读');
    return {
      name: col, kind: 'ragged-unsupported', dtype: null, data: null, shape,
      totalLength: perRow.length > 0 ? offsets[perRow.length] : 0, perRow, offsets,
      message: 'ragged 列本体非一维数值（字符串/多维），G1 不读数据本体',
    };
  }

  // ---- DynamicTableRegion 列：看数据集的 `table` 属性，不看 dtype（§3.3）----
  const tableAttr = ds.attrs ? ds.attrs.table : undefined;
  if (tableAttr) {
    const targetPath = resolveDtrTarget(file, tableAttr);
    const dtype = numericDtype(meta);
    if (dtype === null) {
      addIssue(col, 'unsupported', 'table 属性存在但数据本体不是数值索引');
      return { name: col, kind: 'unsupported', dtype: null, data: null, shape, message: 'DTR 本体非数值', targetPath };
    }
    const raw = ds.value;
    const Ctor = typedArrayCtor(dtype);
    const data = ArrayBuffer.isView(raw) ? new Ctor(raw) : (() => { const a = new Ctor(1); a[0] = raw; return a; })();
    return { name: col, kind: 'dtr', dtype, data, shape, targetPath };
  }

  // ---- 引用 dtype 列：不读值（h5wasm 返回 Reference/RegionReference）----
  if (meta.type === H5T_CLASS.REFERENCE) {
    addIssue(col, 'reference', '引用 dtype 列，G1 不解引用');
    return { name: col, kind: 'reference', dtype: null, data: null, shape, message: '(引用列)' };
  }

  // ---- 字符串列 ----
  if (meta.type === H5T_CLASS.STRING) {
    const raw = ds.value;
    if (meta.vlen) {
      // 变长字符串：h5wasm 直接返回 string[]（0.7.6 起，实测 0.10.3 正常）
      const data = Array.isArray(raw) ? raw.map(String) : [String(raw)];
      return { name: col, kind: 'string', dtype: 'vlen-str', data, shape };
    }
    // 定长字符串：按 charLength 切块解码
    const data = decodeFixedStrings(raw, meta);
    return { name: col, kind: 'fixed-str', dtype: 'fixed-str', data, shape, charLength: Number(meta.size) };
  }

  // ---- 数值列 ----
  const dtype = numericDtype(meta);
  if (dtype !== null) {
    const raw = ds.value;
    const Ctor = typedArrayCtor(dtype);
    if (shape.length === 0) {
      // 标量数据集：包成长度 1 的 TypedArray
      const data = new Ctor(1);
      data[0] = raw;
      return { name: col, kind: 'number', dtype, data, shape };
    }
    if (shape.length === 1) {
      const data = ArrayBuffer.isView(raw) ? new Ctor(raw) : (() => { const a = new Ctor(1); a[0] = raw; return a; })();
      return { name: col, kind: 'number', dtype, data, shape };
    }
    // 二维及以上：读出但快照只留前 16 元素预览（§3.4）
    const flat = ArrayBuffer.isView(raw) ? Array.from(raw, toNumber) : [toNumber(raw)];
    const preview = Object.freeze(flat.slice(0, MD_PREVIEW_LIMIT));
    return { name: col, kind: 'number-md', dtype, data: null, shape, preview };
  }

  // ---- enum（bool 存成 enum，实测 value 是 0/1 的 Int8Array）：按整数读并披露 ----
  if (meta.type === H5T_CLASS.ENUM) {
    const raw = ds.value;
    if (ArrayBuffer.isView(raw)) {
      const width = Number(meta.size) || 1;
      const enumDtype = `${meta.signed ? 'i' : 'u'}${width * 8}`;
      const Ctor = typedArrayCtor(enumDtype) ?? Int8Array;
      const data = new Ctor(raw);
      addIssue(col, 'enum-as-int', 'enum 列按整数值读出（bool/enumeration 未映射为名称）');
      return { name: col, kind: 'enum-as-int', dtype: enumDtype, data, shape, message: 'enum 列按整数值读出' };
    }
    addIssue(col, 'unsupported', 'enum 列读不出数值形态');
    return { name: col, kind: 'unsupported', dtype: null, data: null, shape, message: 'enum 列值形态不受支持' };
  }

  // ---- 其余类别（compound/opaque/…）：占位（§3.3）----
  addIssue(col, 'unsupported', `HDF5 类型类别 ${meta.type} 不受支持`);
  return { name: col, kind: 'unsupported', dtype: null, data: null, shape, message: '(不支持预览)' };
}

/** DTR 列的 `table` 属性 -> 目标表路径；属性值实测是 [Reference] 数组，解包后 dereference */
function resolveDtrTarget(file, tableAttr) {
  let ref = tableAttr.value;
  if (Array.isArray(ref)) ref = ref[0];
  if (!ref || typeof ref.ref_data === 'undefined' || typeof file.dereference !== 'function') {
    return null;
  }
  try {
    const target = file.dereference(ref);
    return target && typeof target.path === 'string' ? target.path : null;
  } catch (e) {
    return null;
  }
}

/**
 * 通用 DynamicTable 解析：任意表（units/electrodes/trials…）逐列走一遍。
 * 表不存在或不是组时返回 null；单列失败不致命（进 issues）。
 */
export function readDynamicTable(file, tablePath) {
  const entity = file.get(tablePath);
  if (!entity || typeof entity.keys !== 'function') return null;

  const issues = [];
  const addIssue = makeIssueSink(issues);
  const keys = [...entity.keys()];

  // colnames 属性；缺失时回退：组 keys 过滤 id 与 *_index，列标 nonStandard（§3.2 第 2 步）
  let colnames;
  const colnamesAttr = entity.attrs ? entity.attrs.colnames : undefined;
  if (colnamesAttr) {
    const v = colnamesAttr.value;
    colnames = Array.isArray(v) ? v.map(String) : [String(v)];
  } else {
    colnames = keys.filter((k) => k !== 'id' && !k.endsWith('_index'));
    addIssue('colnames', 'nonStandard', 'colnames 属性缺失，列清单回退为组 keys');
  }

  // 逐列解析（每列独立 try/catch，单列失败不致命）
  const columns = {};
  for (const col of colnames) {
    try {
      columns[col] = parseColumn(file, tablePath, keys, col, issues, addIssue);
    } catch (e) {
      columns[col] = { name: col, kind: 'error', dtype: null, data: null, shape: [], message: e?.message ?? String(e) };
      addIssue(col, 'error', `列解析失败：${e?.message ?? e}`);
    }
  }

  // 行 id：读 <表>/id（int64 -> Number[]）；缺失回退 0..n-1（§3.2 第 3 步）
  const idDs = entity.get('id');
  const idRaw = idDs && isDataset(idDs) ? idDs.value : null;
  let ids = null;
  let idFallback = false;
  if (ArrayBuffer.isView(idRaw)) {
    ids = Array.from(idRaw, toNumber);
  } else if (Array.isArray(idRaw)) {
    ids = idRaw.map(toNumber);
  } else {
    idFallback = true;
    // n 的独立来源：任一 ragged 列的行数，否则任一数据集列的第一维
    let n = 0;
    for (const col of colnames) {
      const c = columns[col];
      if (c && (c.kind === 'ragged-number' || c.kind === 'ragged-unsupported')) { n = c.perRow.length; break; }
      if (c && (c.kind === 'number' || c.kind === 'string' || c.kind === 'fixed-str' || c.kind === 'dtr') && c.shape[0] > 0) { n = c.shape[0]; break; }
    }
    ids = Array.from({ length: n }, (_, i) => i);
    addIssue('id', 'missing', '行 id 数据集缺失，回退为 0..n-1');
  }

  // colnames 与组 keys 不一致（§3.4）：keys 多出的标 extra（colnames 指向不存在的已在 parseColumn 标 missing）
  const colSet = new Set(colnames);
  const indexNames = new Set(colnames.map((c) => `${c}_index`));
  for (const k of keys) {
    if (k === 'id' || colSet.has(k) || indexNames.has(k)) continue;
    addIssue(k, 'extra', '组内存在但 colnames 未列出');
  }

  return {
    n: ids.length,
    ids,
    idFallback,
    colnames,
    columns,
    issues,
  };
}

/**
 * units 表解析（§3.2）：G1 只认约定路径下同时存在 spike_times 与 spike_times_index，
 * 否则报 no-units / no-index（不猜）。返回快照带 spikeOffsets（Int32Array(n+1)）。
 */
export function readUnitsTable(file, tablePath = '/units') {
  const normPath = tablePath.startsWith('/') ? tablePath : `/${tablePath}`;
  const entity = file.get(normPath);
  if (!entity || typeof entity.keys !== 'function') {
    throw new NwbWorkerError(ERROR_CODES.NO_UNITS, `未找到 units 表（${normPath}）`);
  }
  const keys = [...entity.keys()];
  if (!keys.includes('spike_times')) {
    throw new NwbWorkerError(ERROR_CODES.NO_UNITS, `${normPath} 下没有 spike_times 列`);
  }
  if (!keys.includes('spike_times_index')) {
    throw new NwbWorkerError(ERROR_CODES.NO_INDEX, `${normPath}/spike_times_index 缺失（ragged 列无索引，不猜）`);
  }

  const table = readDynamicTable(file, normPath);
  if (!table) {
    throw new NwbWorkerError(ERROR_CODES.NO_UNITS, `units 表解析失败（${normPath}）`);
  }

  // spikeOffsets 从 spike_times 列的 ragged offsets 来；列解析异常（error/missing）视为结构坏
  const stCol = table.columns.spike_times;
  if (!stCol || stCol.kind !== 'ragged-number') {
    throw new NwbWorkerError(ERROR_CODES.NO_INDEX, `spike_times 列解析结果不是 ragged 数值列（kind=${stCol?.kind ?? 'null'}）`);
  }

  return {
    n: table.n,
    ids: table.ids,
    idFallback: table.idFallback,
    colnames: table.colnames,
    columns: table.columns,
    spikeOffsets: stCol.offsets,
    spikeCounts: stCol.perRow,
    issues: table.issues,
  };
}

/**
 * ragged 数值列按行区间读（§2.1 readRaggedRows）：闭开区间 [rowStart, rowEnd)。
 * 返回 { data: TypedArray, offsets: Int32Array(行数+1), dtype }；data.buffer/offsets.buffer
 * 由 worker 层 transferable 回传。
 */
export function readRaggedRowsSlice(file, tablePath, col, rowStart, rowEnd) {
  const normPath = tablePath.startsWith('/') ? tablePath : `/${tablePath}`;
  const idxDs = file.get(`${normPath}/${col}_index`);
  const ds = file.get(`${normPath}/${col}`);
  if (!idxDs || !isDataset(idxDs) || !ArrayBuffer.isView(idxDs.value)) {
    throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `${normPath}/${col}_index 不可读`);
  }
  if (!ds || !isDataset(ds)) {
    throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `${normPath}/${col} 不可读`);
  }
  const dtype = numericDtype(ds.metadata);
  const shape = (ds.shape ?? []).map(Number);
  if (dtype === null || shape.length !== 1) {
    throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `${normPath}/${col} 不是一维数值列，不能按行区间读`);
  }

  const idxVals = Array.from(idxDs.value, toNumber);
  const n = idxVals.length;
  const rs = Math.max(0, Math.floor(rowStart));
  const re = Math.min(n, Math.floor(rowEnd));
  if (!(rs < re)) {
    throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `行区间 [${rowStart},${rowEnd}) 无效（行数 ${n}）`);
  }

  const lo = rs === 0 ? 0 : idxVals[rs - 1];
  const hi = idxVals[re - 1];
  // h5wasm 的 slice 参数是「区间列表」，单区间写 [[lo, hi]]（探针实测）
  const raw = ds.slice([[lo, hi]]);
  const Ctor = typedArrayCtor(dtype);
  const data = ArrayBuffer.isView(raw) ? new Ctor(raw) : (() => { const a = new Ctor(1); a[0] = raw; return a; })();

  const offsets = new Int32Array(re - rs + 1);
  for (let r = rs; r < re; r += 1) {
    offsets[r - rs + 1] = idxVals[r] - lo;
  }
  return { data, offsets, dtype };
}

/**
 * 任意表任意列读（§2.1 readColumn）：普通列（electrodes/location 等）。
 * rowRange = [lo, hi) 可选；返回 ColumnData（含 dtype/kind/data）。
 */
export function readSingleColumn(file, tablePath, col, rowRange = null) {
  const normPath = tablePath.startsWith('/') ? tablePath : `/${tablePath}`;
  const entity = file.get(normPath);
  if (!entity || typeof entity.keys !== 'function') {
    throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `表不存在：${normPath}`);
  }
  const keys = [...entity.keys()];
  const issues = [];
  let column;
  try {
    column = parseColumn(file, normPath, keys, col, issues, () => {});
  } catch (e) {
    throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `列 ${normPath}/${col} 解析失败：${e?.message ?? e}`);
  }
  if (rowRange && column.data) {
    const [lo, hi] = rowRange;
    if (Array.isArray(column.data)) {
      column.data = column.data.slice(lo, hi);
    } else if (ArrayBuffer.isView(column.data)) {
      column.data = column.data.slice(lo, hi);
    }
    column.shape = [hi - lo];
  }
  return column;
}

/**
 * 任意路径的属性读取（§2.1 readAttributes），值转成 JSON 安全形态：
 * Reference/RegionReference 用 '[reference]' 占位（引用的解引用在 dynamicTable 里做）。
 */
export function readAttributesJson(file, path) {
  const normPath = path === '' ? '/' : path;
  const entity = file.get(normPath);
  if (!entity) {
    throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `路径不存在：${normPath}`);
  }
  const attrsOut = {};
  const attrRecord = entity.attrs ?? {};
  for (const name of Object.keys(attrRecord)) {
    let v;
    try {
      v = attrRecord[name].value;
    } catch (e) {
      attrsOut[name] = '[unreadable]';
      continue;
    }
    attrsOut[name] = jsonSafeValue(v);
  }
  return { path: normPath, attrs: attrsOut };
}

function jsonSafeValue(v) {
  if (v === null || v === undefined) return null;
  const t = typeof v;
  if (t === 'string' || t === 'boolean') return v;
  if (t === 'number') return v;
  if (t === 'bigint') return toNumber(v);
  if (ArrayBuffer.isView(v)) return Array.from(v, toNumber);
  if (Array.isArray(v)) return v.map(jsonSafeValue);
  if (typeof v.ref_data !== 'undefined') return '[reference]';
  try {
    return JSON.parse(JSON.stringify(v));
  } catch (e) {
    return String(v);
  }
}
