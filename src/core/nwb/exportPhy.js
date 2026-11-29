/**
 * phy 兼容会话包导出（design-export §2 映射表定版；纯函数，node --test 直接可测）。
 *
 * 产物 = 9 个内容文件 + 1 个 export_meta.json（共 10 个 zip 条目）：
 *   params.py / spike_times.npy / spike_templates.npy / spike_clusters.npy /
 *   channel_map.npy / channel_positions.npy / templates.npy（全零占位）/
 *   cluster_group.tsv / cluster_si_unit_ids.tsv / export_meta.json
 *
 * 关键约定（全部出处 design-export.md）：
 *  - spike_times 单位是样本索引不是秒：值 = roundHalfEven((秒 + offset) × sample_rate)；
 *    offset = max(0, −min(全文件所有秒))，falcon 尖峰有负值（最小 −0.020s），样本索引必须非负；
 *    roundHalfEven（银行家舍入）与 python round / numpy rint 一致，保证独立校验逐位可比；
 *  - 全部 unit 拼接后按样本值全局排序（phylib 断言 diff >= 0，允许并列；并列按 unit 行序稳定）；
 *  - cluster_id = units 表行序 0..K-1 重编号；原始 id 经 cluster_si_unit_ids.tsv 保留；
 *  - 未打标行写 unlabeled（预注册 §1.2 S7 冻结判据用词，覆盖 design-export §4 的 unsorted 说法）；
 *  - channel_map/positions = 单一伪通道占位（NWB 无根级 /electrodes）；
 *  - templates.npy 全零 (K,1,1) float64 占位（design-export §2 推荐导出）。
 *
 * 采样率：NWB units 表不携带采样率（design-export §5）；调用方按"文件内读到就用读到的，
 * 读不到用名义 30000 并在 meta 声明"传入 rateSource（'read' | 'nominal'）。
 * 纯 JS 零依赖（不 import vue / h5wasm / src/core），node --test 直接可测。
 */

/** 名义采样率（工程选择，生态常用值；design-export §5） */
export const DEFAULT_SAMPLE_RATE = 30000;
/** 导出文件清单（zip 条目名；顺序即生成顺序） */
export const EXPORT_FILE_NAMES = Object.freeze([
  'params.py',
  'spike_times.npy',
  'spike_templates.npy',
  'spike_clusters.npy',
  'channel_map.npy',
  'channel_positions.npy',
  'templates.npy',
  'cluster_group.tsv',
  'cluster_si_unit_ids.tsv',
  'export_meta.json',
]);

/**
 * 银行家舍入（round half to even）：与 python round() / numpy rint 逐位一致。
 * Math.round 是"半进位"（2.5 -> 3），python 是"半取偶"（2.5 -> 2），导出判据按后者对账。
 * @param {number} x 非负浮点（样本域已由 offset 平移到 ≥ 0）
 * @returns {number} 整数
 */
export function roundHalfEven(x) {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff > 0.5) return f + 1;
  if (diff < 0.5) return f;
  return f % 2 === 0 ? f : f + 1; // 恰在 .5：取偶
}

/**
 * 自写 .npy 写入器（numpy v1.0 格式）。
 * 头部 = \x93NUMPY + 版本 0x01 0x00 + u16 头长 + dict 字符串（空格补齐到 64 字节总对齐 + \n 收尾）。
 * @param {object} o
 * @param {'<i8'|'<i4'|'<f4'|'<f8'} o.dtype 小端 dtype 串（与 numpy descr 一致）
 * @param {number[]} o.shape 形状
 * @param {TypedArray|number[]|bigint[]} o.data 按行优先铺平的数据
 * @returns {Uint8Array}
 */
export function writeNpy({ dtype, shape, data }) {
  if (!['<i8', '<i4', '<f4', '<f8'].includes(dtype)) {
    throw new Error(`writeNpy：dtype ${dtype} 不受支持`);
  }
  if (!Array.isArray(shape) || shape.some((s) => !Number.isInteger(s) || s < 0)) {
    throw new Error(`writeNpy：shape 非法 ${JSON.stringify(shape)}`);
  }
  const nExpected = shape.reduce((a, b) => a * b, 1);
  if (data.length !== nExpected) {
    throw new Error(`writeNpy：数据量 ${data.length} 与 shape ${JSON.stringify(shape)}（=${nExpected}）不符`);
  }
  // shape 的 python 元组 repr：一维带尾逗号（176,)，多维不带（1234, 1)
  const shapeRepr = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
  const dict = `{'descr': '${dtype}', 'fortran_order': False, 'shape': ${shapeRepr}, }`;
  // 总头长（6 魔数 + 2 版本 + 2 头长 + dict + pad + 1 \n）为 64 的倍数
  const base = 10 + dict.length;
  const padLen = (64 - ((base + 1) % 64)) % 64;
  const headerLen = dict.length + padLen + 1;
  if (headerLen > 0xffff) throw new Error('writeNpy：头超 u16 上限');

  const itemSize = { '<i8': 8, '<f8': 8, '<i4': 4, '<f4': 4 }[dtype];
  const out = new Uint8Array(10 + headerLen + nExpected * itemSize);
  const view = new DataView(out.buffer);
  // 魔数 \x93NUMPY + 版本 1.0
  out[0] = 0x93;
  out.set([0x4e, 0x55, 0x4d, 0x50, 0x59], 1); // NUMPY
  out[6] = 0x01;
  out[7] = 0x00;
  view.setUint16(8, headerLen, true);
  const enc = new TextEncoder();
  out.set(enc.encode(dict), 10);
  out.fill(0x20, 10 + dict.length, 10 + dict.length + padLen); // 空格补齐
  out[10 + headerLen - 1] = 0x0a; // \n 收尾

  // 数据按小端写（DataView 显式 little-endian，不依赖平台字节序）
  let off = 10 + headerLen;
  if (dtype === '<f4') {
    for (let i = 0; i < nExpected; i += 1) { view.setFloat32(off, data[i], true); off += 4; }
  } else if (dtype === '<f8') {
    for (let i = 0; i < nExpected; i += 1) { view.setFloat64(off, data[i], true); off += 8; }
  } else if (dtype === '<i4') {
    for (let i = 0; i < nExpected; i += 1) { view.setInt32(off, data[i], true); off += 4; }
  } else {
    for (let i = 0; i < nExpected; i += 1) { view.setBigInt64(off, BigInt(data[i]), true); off += 8; }
  }
  return out;
}

/**
 * 组装 phy 会话包（纯函数）。
 * @param {object} payload
 * @param {number[]|bigint[]} payload.unitIds NWB /units/id 原值（与行序对齐）
 * @param {Array<ArrayLike<number>>} payload.spikeTimes 每 unit 的放电秒数组（行序对齐）
 * @param {Record<number, string>} payload.labels {行号: 'good'|'mua'|'noise'}（未打标 = 无键）
 * @param {string} payload.sourceFile 源 NWB 文件名（进 meta）
 * @param {number} [payload.sampleRate] 采样率（默认 30000）
 * @param {'read'|'nominal'} [payload.rateSource] 采样率来源声明（默认 nominal）
 * @param {Date|string} [payload.exportedAt] 导出时间（默认现在；测试可注入固定值）
 * @returns {{files: Array<{name: string, data: Uint8Array}>, meta: object, counts: object}}
 */
export function buildPhyExport(payload) {
  const {
    unitIds,
    spikeTimes,
    labels = {},
    sourceFile,
    sampleRate = DEFAULT_SAMPLE_RATE,
    rateSource = 'nominal',
    exportedAt = new Date(),
  } = payload || {};
  const n = unitIds ? unitIds.length : 0;
  if (!Array.isArray(unitIds) || n === 0) {
    throw new Error('buildPhyExport：units 表为空，拒绝导出（SI 对空表同样抛错）');
  }
  if (!Array.isArray(spikeTimes) || spikeTimes.length !== n) {
    throw new Error(`buildPhyExport：spikeTimes 行数 ${spikeTimes?.length} 与 unitIds ${n} 不一致`);
  }
  if (!(sampleRate > 0)) throw new Error(`buildPhyExport：sampleRate 非法 ${sampleRate}`);

  // ---- offset：全文件最小秒（含所有 unit），平移到样本索引非负 ----
  let minT = Infinity;
  for (let r = 0; r < n; r += 1) {
    const arr = spikeTimes[r];
    for (let i = 0; i < arr.length; i += 1) {
      if (arr[i] < minT) minT = arr[i];
    }
  }
  const offsetS = minT === Infinity ? 0 : Math.max(0, -minT);

  // ---- 量化 + 全局排序：样本值 ×K + 行号 合成单一整数键，typed sort 一次搞定 ----
  // （量化映射单调，先量化再排序 == 排序后量化；并列样本按 unit 行序稳定排列）
  let nSpikes = 0;
  for (let r = 0; r < n; r += 1) nSpikes += spikeTimes[r].length;
  const K = n;
  const keys = new Float64Array(nSpikes);
  let w = 0;
  for (let r = 0; r < n; r += 1) {
    const arr = spikeTimes[r];
    for (let i = 0; i < arr.length; i += 1) {
      const sample = roundHalfEven((arr[i] + offsetS) * sampleRate);
      keys[w] = sample * K + r;
      w += 1;
    }
  }
  keys.sort(); // Float64Array.sort 数值升序；整数键 < 2^53 无精度问题
  const samples = new Float64Array(nSpikes);
  const clusters = new Float64Array(nSpikes);
  for (let i = 0; i < nSpikes; i += 1) {
    const s = Math.floor(keys[i] / K);
    samples[i] = s;
    clusters[i] = keys[i] - s * K;
  }

  // ---- 9 个内容文件 + meta ----
  const files = [];
  const add = (name, data) => files.push({ name, data });

  // 1. params.py（phylib 必选入口；dat_path=None = 无连续原始波形声明）
  const paramsText = [
    "dat_path = None",
    'n_channels_dat = 1',
    "dtype = 'int16'",
    'offset = 0',
    `sample_rate = ${Number(sampleRate)}.0`,
    'hp_filtered = False',
    '',
  ].join('\n');
  add('params.py', new TextEncoder().encode(paramsText));

  // 2-4. spike_times / spike_templates / spike_clusters（(n_spikes, 1) int64 列向量）
  const colI64 = (arr) => writeNpy({ dtype: '<i8', shape: [arr.length, 1], data: Array.from(arr) });
  add('spike_times.npy', colI64(samples));
  add('spike_templates.npy', colI64(clusters));
  add('spike_clusters.npy', colI64(clusters)); // 导出时与 templates 相同（design-export §2 #4）

  // 5-6. 单一伪通道
  add('channel_map.npy', writeNpy({ dtype: '<i4', shape: [1], data: [0] }));
  add('channel_positions.npy', writeNpy({ dtype: '<f4', shape: [1, 2], data: [0.0, 0.0] }));

  // 7. templates.npy 全零占位 (K, 1, 1) float64
  add('templates.npy', writeNpy({ dtype: '<f8', shape: [K, 1, 1], data: new Float64Array(K) }));

  // 8. cluster_group.tsv：全量出每行（design-export §4：不留隐式缺行）；未打标 = unlabeled
  const groupLines = ['cluster_id\tgroup'];
  const counts = { good: 0, mua: 0, noise: 0, unlabeled: 0 };
  for (let r = 0; r < n; r += 1) {
    const lab = labels[r];
    const g = lab === 'good' || lab === 'mua' || lab === 'noise' ? lab : 'unlabeled';
    counts[g] += 1;
    groupLines.push(`${r}\t${g}`);
  }
  add('cluster_group.tsv', new TextEncoder().encode(`${groupLines.join('\n')}\n`));

  // 9. cluster_si_unit_ids.tsv：原始 unit id（read_phy 靠它还原）
  const siLines = ['cluster_id\tsi_unit_id'];
  for (let r = 0; r < n; r += 1) {
    siLines.push(`${r}\t${Number(unitIds[r])}`);
  }
  add('cluster_si_unit_ids.tsv', new TextEncoder().encode(`${siLines.join('\n')}\n`));

  // 10. export_meta.json（溯源；json 不含 cluster_id 列，phy/SI 都不会误读）
  const exportedAtIso =
    exportedAt instanceof Date ? exportedAt.toISOString() : new Date(exportedAt).toISOString();
  const meta = {
    source_file: sourceFile,
    nwb_units_path: '/units',
    time_offset_s: offsetS,
    sample_rate: Number(sampleRate),
    sample_rate_source: rateSource === 'read' ? 'read_from_file' : 'nominal',
    nominal_sample_rate: DEFAULT_SAMPLE_RATE,
    exported_at: exportedAtIso,
    tool: 'spikevis-g1',
  };
  add('export_meta.json', new TextEncoder().encode(`${JSON.stringify(meta, null, 2)}\n`));

  const names = files.map((f) => f.name);
  for (const expected of EXPORT_FILE_NAMES) {
    if (!names.includes(expected)) throw new Error(`buildPhyExport：缺文件 ${expected}`);
  }
  return { files, meta, counts };
}
