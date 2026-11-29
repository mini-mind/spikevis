/**
 * NwbSession：数据打标视图主线程侧的门面对象（design-tech §1.4）。
 *
 * 打开 -> 元数据 -> units 表 -> 全量 spike_times 缓存 -> 读某 unit 放电 -> 关闭。
 * 内部全部通过 worker/client.js 的 RPC 完成；UI 层只 import 本模块的 index.js。
 *
 * B3 说明：labels 已接 labelStore.js（自含撤销历史，随会话建、close 即清）；
 * B4 说明：exportLabelsPhy 已接 exportPhy.js（纯函数组装 phy 会话包）。
 */

import { NwbWorkerClient } from './worker/client.js';
import { OPS, ERROR_CODES, NwbWorkerError } from './worker/protocol.js';
import { typedArrayCtor } from './worker/dtype.js';
import { createLabelStore } from './labelStore.js';
import { buildPhyExport, DEFAULT_SAMPLE_RATE } from './exportPhy.js';

/** 打开失败错误：code ∈ { invalidHdf5, noUnits, workerFailed }（design-UX 文案 key 一一对应） */
export class NwbOpenError extends Error {
  constructor(code, detail, message) {
    super(message);
    this.name = 'NwbOpenError';
    this.code = code;
    this.detail = detail;
  }
}

/** worker 错误码 -> 打开错误文案码（no-index 并入 noUnits 文案，detail 保留原始码） */
const OPEN_CODE_MAP = Object.freeze({
  [ERROR_CODES.NOT_HDF5]: 'invalidHdf5',
  [ERROR_CODES.OPEN_FAILED]: 'invalidHdf5',
  [ERROR_CODES.NO_UNITS]: 'noUnits',
  [ERROR_CODES.NO_INDEX]: 'noUnits',
});

export class NwbSession {
  constructor(opts = {}) {
    this._opts = opts;
    this._client = null;
    this._metaRaw = null;
    this._fileSize = 0;
    this._units = null;
    this._spikes = null; // { flat: Float64Array, offsets: Int32Array, dtype }
    this._labelStore = null; // B3：标签状态（自含撤销历史，labelStore.js）
    this._durationS = null;
    this._closed = false;
  }

  /**
   * 打开文件（file: 浏览器 File/Blob）。步骤：建 worker -> init -> openBytes ->
   * readMeta（units 存在性）-> readUnitsTable -> 全量读 spike_times 缓存。
   * 任一步失败抛 NwbOpenError{code}；session 自身资源已回收（可直接丢弃）。
   */
  static async open(file, opts = {}) {
    const session = new NwbSession(opts);
    try {
      await session._open(file);
      return session;
    } catch (e) {
      try { await session.close(); } catch (closeErr) { /* 关闭失败不掩盖原错误 */ }
      throw session._toOpenError(e);
    }
  }

  async _open(file) {
    const progress = this._opts.onProgress ?? (() => {});
    progress('worker');
    this._client = new NwbWorkerClient();
    await this._client.init();

    progress('open');
    if (typeof file?.arrayBuffer !== 'function') {
      throw new NwbWorkerError(ERROR_CODES.OPEN_FAILED, 'open() 需要浏览器 File/Blob 对象');
    }
    const openRes = await this._client.openBytes(file);
    this._fileSize = Number(openRes.fileSize);

    progress('meta');
    this._metaRaw = await this._client.readMeta();
    if (!this._metaRaw.hasUnits) {
      throw new NwbWorkerError(ERROR_CODES.NO_UNITS, '文件里没有 /units + spike_times + spike_times_index 约定结构');
    }

    progress('units');
    this._units = await this._client.readUnitsTable();

    // 全量 spike_times 一次进主线程（§4.1：G1 规模假设内整缓存）
    progress('spikes');
    const n = this._units.n;
    const ragged = await this._client.readRaggedRows('spike_times', 0, n);
    const Ctor = typedArrayCtor(ragged.dtype);
    if (!Ctor) {
      throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `spike_times dtype 不受支持：${ragged.dtype}`);
    }
    const flat = new Ctor(ragged.data);
    const offsets = ragged.offsets instanceof Int32Array ? ragged.offsets : new Int32Array(ragged.offsets);
    this._spikes = { flat, offsets, dtype: ragged.dtype };

    // 标签仓库随会话建（换文件 = 新会话 = 标签与历史一并清空，design-UX §2.6）
    this._labelStore = createLabelStore({}, { n });

    // 单调性抽检（§4.2：抽 3 行；不满足先按行排序再缓存并在 issues 披露）
    this._checkAndFixMonotonic(n);

    // durationS = ceil(max spike time)，负全程兜 0（§1.4）
    let maxT = -Infinity;
    for (let i = 0; i < flat.length; i += 1) {
      if (flat[i] > maxT) maxT = flat[i];
    }
    this._durationS = flat.length > 0 ? Math.max(0, Math.ceil(maxT)) : 0;
  }

  /** §4.2：抽第 1/中间/最后三行验证行内升序；不满足则全量按行排序 + issue 披露 */
  _checkAndFixMonotonic(n) {
    const { flat, offsets } = this._spikes;
    const rowsToCheck = [0, Math.floor(n / 2), n - 1].filter((r, i, a) => r >= 0 && r < n && a.indexOf(r) === i);
    let sorted = true;
    for (const r of rowsToCheck) {
      for (let j = offsets[r] + 1; j < offsets[r + 1]; j += 1) {
        if (flat[j] < flat[j - 1]) { sorted = false; break; }
      }
      if (!sorted) break;
    }
    if (sorted) return;
    for (let r = 0; r < n; r += 1) {
      const seg = flat.subarray(offsets[r], offsets[r + 1]);
      const sortedSeg = Array.from(seg).sort((a, b) => a - b);
      seg.set(sortedSeg);
    }
    this._units.issues.push({ name: 'spike_times', kind: 'unsorted-sorted', message: '存在行内乱序，已按行排序后缓存（存储语义被改变，披露）' });
  }

  /** worker 错误 -> NwbOpenError（已知码映射，未知/失败一律 workerFailed） */
  _toOpenError(e) {
    if (e instanceof NwbOpenError) return e;
    if (e instanceof NwbWorkerError) {
      const code = OPEN_CODE_MAP[e.code] ?? 'workerFailed';
      return new NwbOpenError(code, e.code, e.message);
    }
    return new NwbOpenError('workerFailed', 'unknown', e?.message ?? String(e));
  }

  _ensureOpen() {
    if (this._closed || !this._client) {
      throw new NwbWorkerError(ERROR_CODES.WORKER_INTERNAL, '会话已关闭，禁止继续使用');
    }
  }

  /** 元数据（§1.4）：{ identifier, sessionDescription, sessionStartTime, durationS, fileSize, unitsCount, spikeTotal } */
  get meta() {
    this._ensureOpen();
    return {
      identifier: this._metaRaw.identifier,
      sessionDescription: this._metaRaw.sessionDescription,
      sessionStartTime: this._metaRaw.sessionStartTime,
      durationS: this._durationS,
      fileSize: this._fileSize,
      unitsCount: this._units.n,
      spikeTotal: this._spikes.flat.length,
    };
  }

  /** units 表快照：{ n, ids, colnames, columns, spikeOffsets, issues }（§1.4） */
  get units() {
    this._ensureOpen();
    return {
      n: this._units.n,
      ids: this._units.ids,
      colnames: this._units.colnames,
      columns: this._units.columns,
      spikeOffsets: this._units.spikeOffsets,
      issues: this._units.issues,
    };
  }

  /** 某 unit 的放电时刻：全量缓存上的 subarray 视图（零拷贝），unitRow 为行序号 */
  readSpikeTimes(unitRow) {
    this._ensureOpen();
    const n = this._units.n;
    const r = Math.floor(unitRow);
    if (!(r >= 0 && r < n)) {
      throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `unitRow=${unitRow} 越界（n=${n}）`);
    }
    const { flat, offsets } = this._spikes;
    return flat.subarray(offsets[r], offsets[r + 1]);
  }

  /** 行区间批量 [rowStart, rowEnd)：优先走缓存切片；无缓存时走 worker（§1.4） */
  async readSpikeTimesRange(rowStart, rowEnd) {
    this._ensureOpen();
    const n = this._units.n;
    const rs = Math.max(0, Math.floor(rowStart));
    const re = Math.min(n, Math.floor(rowEnd));
    if (!(rs < re)) {
      throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `行区间 [${rowStart},${rowEnd}) 无效（n=${n}）`);
    }
    let data;
    let offsets;
    if (this._spikes) {
      const { flat, offsets: off } = this._spikes;
      data = flat.slice(off[rs], off[re]);
      offsets = new Int32Array(re - rs + 1);
      for (let r = rs; r < re; r += 1) offsets[r - rs + 1] = off[r + 1] - off[rs];
    } else {
      const ragged = await this._client.readRaggedRows('spike_times', rs, re);
      const Ctor = typedArrayCtor(ragged.dtype);
      if (!Ctor) throw new NwbWorkerError(ERROR_CODES.COLUMN_FAILED, `spike_times dtype 不受支持：${ragged.dtype}`);
      data = new Ctor(ragged.data);
      offsets = new Int32Array(ragged.offsets);
    }
    return { data, offsets };
  }

  /** 任意表任意列（electrodes 等）：走 worker 的 readColumn（§1.4） */
  async readColumn(tablePath, col, rowRange = null) {
    this._ensureOpen();
    const res = await this._client.readColumn(tablePath, col, rowRange);
    return res.column;
  }

  /** 属性读取（G2 铺路，design-tech §2.1） */
  async readAttributes(path) {
    this._ensureOpen();
    const res = await this._client.readAttributes(path);
    return res.attrs;
  }

  /** 标签读写（会话内存；持久化唯一出口是导出，design-UX §2.6）：
      get/apply/clearMany/counts/undo/redo/subscribe，见 labelStore.js */
  get labels() {
    this._ensureOpen();
    return this._labelStore;
  }

  /**
   * 导出 phy 兼容会话包（design-export §2；B4）。
   * 组装会话内数据交给纯函数 buildPhyExport，返回 10 个文件字节 + meta + 计数；
   * 打 zip 在调用方（DataView 用 zipStore.createZip），本方法保持纯组装。
   * 采样率探测：/units 属性里若有 rate 类元数据就用读到的（rateSource='read'），
   * 否则名义 30000（rateSource='nominal'，meta 里如实声明；design-export §5：
   * NWB units 表不携带采样率，本语料实测亦无）。
   * @param {object} opts { sourceFile, exportedAt? }
   * @returns {Promise<{files: Array<{name, data}>, meta: object, counts: object}>}
   */
  async exportLabelsPhy(opts = {}) {
    this._ensureOpen();
    // 采样率探测：一次 worker RPC 读 /units 属性（rate/sampling_rate 类键）
    let rate = DEFAULT_SAMPLE_RATE;
    let rateSource = 'nominal';
    try {
      const attrs = await this.readAttributes('/units');
      for (const key of Object.keys(attrs)) {
        const v = Number(attrs[key]);
        const k = key.toLowerCase();
        if (Number.isFinite(v) && v > 0 && (k === 'rate' || k === 'sampling_rate' || k === 'sample_rate')) {
          rate = v;
          rateSource = 'read';
          break;
        }
      }
    } catch (e) {
      // 属性读不到就按名义率走，不打断导出（meta 声明 nominal）
    }
    const n = this._units.n;
    const spikeTimes = [];
    for (let r = 0; r < n; r += 1) spikeTimes.push(this.readSpikeTimes(r));
    return buildPhyExport({
      unitIds: Array.from(this._units.ids, (x) => Number(x)),
      spikeTimes,
      labels: this._labelStore ? this._labelStore.snapshot() : {},
      sourceFile: opts.sourceFile ?? '',
      sampleRate: rate,
      rateSource,
      exportedAt: opts.exportedAt,
    });
  }

  /** 关闭：关 HDF5 句柄与 MEMFS 文件、terminate worker（幂等，换文件前必须调） */
  async close() {
    if (this._closed) return;
    this._closed = true;
    if (this._client) {
      try {
        await this._client.closeFile();
      } catch (e) {
        // 关闭失败不阻断 terminate（进程都要终止了）
      }
      this._client.terminate();
      this._client = null;
    }
    this._spikes = null;
    this._units = null;
    this._labelStore = null;
    this._metaRaw = null;
  }
}

export { OPS, ERROR_CODES };
