/**
 * NWB 线测试（Q1 清理合并）：phy 导出 + 打标存储 + zip 容器。
 * 来源（按节顺序）：exportPhy.test.mjs + labelStore.test.mjs + zipStore.test.mjs
 * 无改名、无去重。
 * 用例与断言自旧文件逐字保留（含输出产物路径）；import 按模块并集去重。
 */



import test, { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { writeNpy, buildPhyExport, roundHalfEven, DEFAULT_SAMPLE_RATE, EXPORT_FILE_NAMES } from '../src/core/nwb/exportPhy.js';
import { createLabelStore, LABEL_VALUES } from '../src/core/nwb/labelStore.js';
import { crc32, createZip, SIG_LOCAL, SIG_CENTRAL, SIG_EOCD } from '../src/core/nwb/zipStore.js';


// ═══════════ 来源：exportPhy.test.mjs ═══════════

/**
 * exportPhy 单元测试（node --test）。
 * 覆盖：roundHalfEven 与 python round 逐位一致（含 .5 边界）、writeNpy 头字节校验
 * （\x93NUMPY 魔数、版本 1.0、u16 头长、64 字节对齐、\\n 收尾、dtype 串）、
 * 三种 dtype 数据读回、buildPhyExport 十文件组装全字段断言（含负时间 offset、
 * 零尖峰 unit、非连续 unit id、并列样本稳定性）、空表拒绝、非法入参抛错。
 */


/** 迷你 npy 解析器：按 numpy v1.0 规则读回（descr/shape/头对齐/数据） */
function parseNpy(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(bytes[0], 0x93, '魔数首字节 \\x93');
  assert.equal(new TextDecoder().decode(bytes.subarray(1, 6)), 'NUMPY', '魔数 NUMPY');
  assert.equal(bytes[6], 1, '版本主号 1');
  assert.equal(bytes[7], 0, '版本次号 0');
  const headerLen = view.getUint16(8, true);
  const headerBytes = bytes.subarray(10, 10 + headerLen);
  assert.equal((10 + headerLen) % 64, 0, '总头长 64 字节对齐');
  assert.equal(headerBytes[headerBytes.length - 1], 0x0a, '头以 \\n 收尾');
  const header = new TextDecoder().decode(headerBytes);
  const descr = header.match(/'descr': '([^']+)'/)[1];
  const shapeStr = header.match(/'shape': \(([^)]*)\)/)[1].trim();
  const shape = shapeStr === '' ? [] : shapeStr.replace(/,$/, '').split(',').map((s) => Number(s.trim()));
  const dataOff = 10 + headerLen;
  return { header, descr, shape, dataOff, view, bytes };
}

/** 读回 int64 列向量 */
function readI64Col(bytes) {
  const { dataOff, view } = parseNpy(bytes);
  const n = (bytes.length - dataOff) / 8;
  const out = [];
  for (let i = 0; i < n; i += 1) out.push(Number(view.getBigInt64(dataOff + i * 8, true)));
  return out;
}

test('roundHalfEven 与 python round() 一致（含 .5 边界）', () => {
  // python: round(0.5)=0, round(1.5)=2, round(2.5)=2, round(3.5)=4, round(-0.5)=0
  assert.equal(roundHalfEven(0.5), 0);
  assert.equal(roundHalfEven(1.5), 2);
  assert.equal(roundHalfEven(2.5), 2);
  assert.equal(roundHalfEven(3.5), 4);
  assert.equal(roundHalfEven(4.5), 4);
  assert.equal(roundHalfEven(2.4999999), 2);
  assert.equal(roundHalfEven(2.5000001), 3);
  assert.equal(roundHalfEven(0), 0);
  assert.equal(roundHalfEven(123456), 123456);
  // 与 Math.round（半进位）必须不同的点：恰在 .5 且下方为偶数——这正是选它的原因
  // （python round / numpy rint 是半取偶，Math.round 是半进位；判据对账走前者）
  assert.notEqual(roundHalfEven(2.5), Math.round(2.5));
});

test('writeNpy 头字节：魔数/版本/dtype 串/对齐/收尾', () => {
  const bytes = writeNpy({ dtype: '<i8', shape: [3, 1], data: [1, 2, 3] });
  assert.deepEqual(Array.from(bytes.subarray(0, 6)), [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]); // \x93NUMPY
  assert.deepEqual([bytes[6], bytes[7]], [1, 0]);
  const view = new DataView(bytes.buffer);
  const headerLen = view.getUint16(8, true);
  const header = new TextDecoder().decode(bytes.subarray(10, 10 + headerLen));
  assert.ok(header.includes("'descr': '<i8'"), `dtype 串在头里: ${header}`);
  assert.ok(header.includes("'fortran_order': False"));
  assert.ok(header.includes("'shape': (3, 1)"), `shape repr: ${header}`);
  assert.equal((10 + headerLen) % 64, 0, '64 字节对齐');
  assert.equal(bytes[10 + headerLen - 1], 0x0a);
  // numpy 写法：dict 尾带 ", }"，中间 ", " 分隔
  assert.ok(header.startsWith("{'descr': '<i8', 'fortran_order': False, 'shape': (3, 1), }"));
});

test('writeNpy 一维 shape 的元组 repr 带尾逗号', () => {
  const bytes = writeNpy({ dtype: '<i4', shape: [1], data: [0] });
  const view = new DataView(bytes.buffer);
  const headerLen = view.getUint16(8, true);
  const header = new TextDecoder().decode(bytes.subarray(10, 10 + headerLen));
  assert.ok(header.includes("'shape': (1,)"), `一维 repr: ${header}`);
});

test('writeNpy 三维 shape（templates 占位形态）', () => {
  const bytes = writeNpy({ dtype: '<f8', shape: [4, 1, 1], data: new Float64Array(4) });
  const p = parseNpy(bytes);
  assert.equal(p.descr, '<f8');
  assert.deepEqual(p.shape, [4, 1, 1]);
});

test('writeNpy 数据小端读回（三种 dtype）', () => {
  const f4 = writeNpy({ dtype: '<f4', shape: [3], data: [1.5, -2.25, 0.0] });
  let p = parseNpy(f4);
  assert.equal(p.descr, '<f4');
  assert.equal(p.view.getFloat32(p.dataOff, true), 1.5);
  assert.equal(p.view.getFloat32(p.dataOff + 4, true), -2.25);

  const i8 = writeNpy({ dtype: '<i8', shape: [2], data: [0, 45600] });
  p = parseNpy(i8);
  assert.equal(p.view.getBigInt64(p.dataOff, true), 0n);
  assert.equal(p.view.getBigInt64(p.dataOff + 8, true), 45600n);

  const i4 = writeNpy({ dtype: '<i4', shape: [2], data: [7, -1] });
  p = parseNpy(i4);
  assert.equal(p.view.getInt32(p.dataOff, true), 7);
  assert.equal(p.view.getInt32(p.dataOff + 4, true), -1);
});

test('writeNpy 非法入参抛错', () => {
  assert.throws(() => writeNpy({ dtype: '<u2', shape: [1], data: [1] }), /dtype/);
  assert.throws(() => writeNpy({ dtype: '<i8', shape: [3], data: [1, 2] }), /shape/);
  assert.throws(() => writeNpy({ dtype: '<i8', shape: [-1], data: [] }), /shape/);
});

/** 固定输入的导出夹具：负时间 + 零尖峰 unit + 非连续 id + 并列样本 */
function fixture() {
  return buildPhyExport({
    unitIds: [301, 401, 701],
    spikeTimes: [
      [0.5, 1.5], // unit 行 0
      [-0.02, 0.0, 0.01], // unit 行 1（含全文件最小值 -0.02）
      [], // unit 行 2：零尖峰
    ],
    labels: { 0: 'good', 1: 'mua' },
    sourceFile: 'sub-X_ses-1.nwb',
    exportedAt: new Date('2026-11-28T08:00:00.000Z'),
  });
}

test('buildPhyExport：10 个文件名齐且顺序符合清单', () => {
  const { files } = fixture();
  assert.deepEqual(files.map((f) => f.name), Array.from(EXPORT_FILE_NAMES));
  for (const f of files) assert.ok(f.data instanceof Uint8Array, `${f.name} 是 Uint8Array`);
});

test('buildPhyExport：offset = max(0, -min(t))，样本索引逐个对账', () => {
  const { files, meta } = fixture();
  assert.equal(meta.time_offset_s, 0.02);
  // 手算期望（与实现同公式、独立列式）：offset 0.02, rate 30000
  // unit0: (0.5+0.02)*30000=15600, (1.5+0.02)*30000=45600
  // unit1: (-0.02+0.02)*30000=0, (0+0.02)*30000=600, (0.01+0.02)*30000=900
  // unit2: 无
  const samples = readI64Col(files.find((f) => f.name === 'spike_times.npy').data);
  assert.deepEqual(samples, [0, 600, 900, 15600, 45600]); // 全局升序
  const clusters = readI64Col(files.find((f) => f.name === 'spike_templates.npy').data);
  assert.deepEqual(clusters, [1, 1, 1, 0, 0]); // 并列/排序后按 unit 行归属
  const clusters2 = readI64Col(files.find((f) => f.name === 'spike_clusters.npy').data);
  assert.deepEqual(clusters2, clusters); // 导出时两文件相同
});

test('buildPhyExport：无负值时 offset = 0', () => {
  const { meta } = buildPhyExport({
    unitIds: [5],
    spikeTimes: [[0.1, 2.0]],
    sourceFile: 'x.nwb',
    exportedAt: new Date('2026-11-28T08:00:00.000Z'),
  });
  assert.equal(meta.time_offset_s, 0);
});

test('buildPhyExport：.5 边界样本用银行家舍入（与 python round 对齐）', () => {
  // (t+offset)*30000 = 1.5 -> 2；= 2.5 -> 2；= 3.5 -> 4（offset=0, t = 1.5/30000 等）
  const { files } = buildPhyExport({
    unitIds: [0],
    spikeTimes: [[1.5 / 30000, 2.5 / 30000, 3.5 / 30000]],
    sourceFile: 'x.nwb',
  });
  assert.deepEqual(readI64Col(files.find((f) => f.name === 'spike_times.npy').data), [2, 2, 4]);
});

test('buildPhyExport：并列样本按 unit 行序稳定', () => {
  const { files } = buildPhyExport({
    unitIds: [10, 20],
    spikeTimes: [[0.1], [0.1]],
    sourceFile: 'x.nwb',
  });
  const clusters = readI64Col(files.find((f) => f.name === 'spike_templates.npy').data);
  assert.deepEqual(clusters, [0, 1]);
  const times = readI64Col(files.find((f) => f.name === 'spike_times.npy').data);
  assert.deepEqual(times, [3000, 3000]);
});

test('buildPhyExport：cluster_group.tsv 全量行 + 未打标写 unlabeled', () => {
  const { files } = fixture();
  const text = new TextDecoder().decode(files.find((f) => f.name === 'cluster_group.tsv').data);
  assert.equal(text, 'cluster_id\tgroup\n0\tgood\n1\tmua\n2\tunlabeled\n');
});

test('buildPhyExport：cluster_si_unit_ids.tsv 保留原始 id（非连续映射）', () => {
  const { files } = fixture();
  const text = new TextDecoder().decode(files.find((f) => f.name === 'cluster_si_unit_ids.tsv').data);
  assert.equal(text, 'cluster_id\tsi_unit_id\n0\t301\n1\t401\n2\t701\n');
});

test('buildPhyExport：params.py 各 key 按 design-export §2', () => {
  const { files } = fixture();
  const text = new TextDecoder().decode(files.find((f) => f.name === 'params.py').data);
  assert.ok(text.includes('dat_path = None'));
  assert.ok(text.includes('n_channels_dat = 1'));
  assert.ok(text.includes("dtype = 'int16'"));
  assert.ok(text.includes('offset = 0'));
  assert.ok(text.includes(`sample_rate = ${DEFAULT_SAMPLE_RATE}.0`));
  assert.ok(text.includes('hp_filtered = False'));
});

test('buildPhyExport：templates 全零 (K,1,1) float64；伪通道两文件', () => {
  const { files } = fixture();
  const tpl = files.find((f) => f.name === 'templates.npy').data;
  const p = parseNpy(tpl);
  assert.equal(p.descr, '<f8');
  assert.deepEqual(p.shape, [3, 1, 1]);
  for (let i = 0; i < 3; i += 1) assert.equal(p.view.getFloat64(p.dataOff + i * 8, true), 0);

  const cm = parseNpy(files.find((f) => f.name === 'channel_map.npy').data);
  assert.equal(cm.descr, '<i4');
  assert.deepEqual(cm.shape, [1]);
  assert.equal(cm.view.getInt32(cm.dataOff, true), 0);

  const cp = parseNpy(files.find((f) => f.name === 'channel_positions.npy').data);
  assert.equal(cp.descr, '<f4');
  assert.deepEqual(cp.shape, [1, 2]);
  assert.equal(cp.view.getFloat32(cp.dataOff, true), 0);
  assert.equal(cp.view.getFloat32(cp.dataOff + 4, true), 0);
});

test('buildPhyExport：export_meta.json 字段齐全且如实', () => {
  const { meta } = fixture();
  assert.equal(meta.source_file, 'sub-X_ses-1.nwb');
  assert.equal(meta.nwb_units_path, '/units');
  assert.equal(meta.time_offset_s, 0.02);
  assert.equal(meta.sample_rate, 30000);
  assert.equal(meta.sample_rate_source, 'nominal');
  assert.equal(meta.nominal_sample_rate, 30000);
  assert.equal(meta.tool, 'spikevis-g1');
  assert.ok(!Number.isNaN(Date.parse(meta.exported_at)), 'exported_at 是 ISO8601');
  assert.equal(meta.exported_at, '2026-11-28T08:00:00.000Z');
});

test('buildPhyExport：rateSource=read 时 meta 如实声明', () => {
  const { meta } = buildPhyExport({
    unitIds: [1],
    spikeTimes: [[0.001]],
    sourceFile: 'x.nwb',
    sampleRate: 25000,
    rateSource: 'read',
    exportedAt: new Date('2026-11-28T08:00:00.000Z'),
  });
  assert.equal(meta.sample_rate, 25000);
  assert.equal(meta.sample_rate_source, 'read_from_file');
  assert.equal(meta.nominal_sample_rate, 30000); // 名义率常量仍声明
});

test('buildPhyExport：计数与全未打标', () => {
  const { counts } = fixture();
  assert.deepEqual(counts, { good: 1, mua: 1, noise: 0, unlabeled: 1 });
  const { counts: c2 } = buildPhyExport({
    unitIds: [1, 2],
    spikeTimes: [[0], [1]],
    sourceFile: 'x.nwb',
  });
  assert.deepEqual(c2, { good: 0, mua: 0, noise: 0, unlabeled: 2 });
});

test('buildPhyExport：空表拒绝导出（design-export §3 边界）', () => {
  assert.throws(() => buildPhyExport({ unitIds: [], spikeTimes: [], sourceFile: 'x' }), /空/);
  assert.throws(() => buildPhyExport({ unitIds: [1], spikeTimes: [], sourceFile: 'x' }), /不一致/);
  assert.throws(() => buildPhyExport({ unitIds: [1], spikeTimes: [[0]], sourceFile: 'x', sampleRate: -1 }), /sampleRate/);
});

test('buildPhyExport：大规模输入冒烟（68.7 万尖峰量级，E1 预演）', () => {
  const K = 176;
  const spikeTimes = [];
  let total = 0;
  for (let r = 0; r < K; r += 1) {
    const n = 3900;
    const arr = new Float64Array(n);
    for (let i = 0; i < n; i += 1) arr[i] = -0.02 + (i * 0.25) / n;
    spikeTimes.push(arr);
    total += n;
  }
  const t0 = performance.now();
  const { files } = buildPhyExport({
    unitIds: Array.from({ length: K }, (_, i) => i),
    spikeTimes,
    labels: { 0: 'good', 1: 'mua' },
    sourceFile: 'big.nwb',
  });
  const ms = performance.now() - t0;
  const times = readI64Col(files.find((f) => f.name === 'spike_times.npy').data);
  assert.equal(times.length, total);
  // 全局单调不减
  for (let i = 1; i < times.length; i += 1) assert.ok(times[i] >= times[i - 1], `排序单调 @${i}`);
  assert.ok(ms < 2000, `组装耗时 ${ms.toFixed(0)}ms 应远低于 E1 的 2s 预算（纯组装）`);
});

// ═══════════ 来源：labelStore.test.mjs ═══════════

/**
 * labelStore 单元测试（B3）：src/nwb/labelStore.js 是零依赖纯 JS，直接裸 import
 * （design-tech §1.1：模块不装 Vue 环境也要能 import）。
 * 覆盖任务书六类：打标 / 清除 / 撤销 / 重做 / 上限 200 / 越界 id，
 * 外加不可变快照、no-op 不产生版本、reset 清历史（换文件）、订阅退订。
 */


describe('labelStore 打标', () => {
  it('apply 写入标签，get/snapshot/labeledCount 一致', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([2], 'good');
    assert.equal(s.get(2), 'good');
    assert.equal(s.get(3), undefined); // 未打标的行没有键
    assert.equal(s.labeledCount(), 1);
    assert.deepEqual(s.snapshot(), { 2: 'good' });
  });

  it('apply 批量与重复行号去重', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([1, 2, 2, 3], 'mua');
    assert.deepEqual(s.snapshot(), { 1: 'mua', 2: 'mua', 3: 'mua' });
    assert.equal(s.labeledCount(), 3);
  });

  it('再次 apply 同一行覆盖旧标签', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([4], 'good');
    s.apply([4], 'noise');
    assert.equal(s.get(4), 'noise');
    assert.equal(s.labeledCount(), 1);
  });

  it('未知标签值拒绝（不产生历史）', () => {
    const s = createLabelStore({}, { n: 10 });
    assert.throws(() => s.apply([0], 'bad'), /未知标签/);
    assert.equal(s.canUndo(), false);
    assert.deepEqual(LABEL_VALUES, ['good', 'mua', 'noise']);
  });

  it('no-op（标签没变）不产生历史版本', () => {
    const s = createLabelStore({}, { n: 10 });
    const snap = s.snapshot();
    const again = s.apply([1], 'good'); // 同值重打：当前没这个标签？没有——快照为空，这是真提交
    assert.notEqual(again, snap);
    const snap2 = s.snapshot();
    const noop = s.apply([1], 'good'); // 同值重打：无变化
    assert.equal(noop, snap2); // 引用不变
    s.undo();
    assert.equal(s.canUndo(), false); // 历史里只有那一次真提交
  });

  it('counts 统计 good/mua/noise/unlabeled', () => {
    const s = createLabelStore({}, { n: 6 });
    s.apply([0, 1], 'good');
    s.apply([2], 'mua');
    s.apply([3], 'noise');
    assert.deepEqual(s.counts(), { good: 2, mua: 1, noise: 1, unlabeled: 2 });
  });
});

describe('labelStore 清除', () => {
  it('clearMany 移除标签，counts 归零', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([1, 2], 'good');
    s.clearMany([1, 2]);
    assert.equal(s.labeledCount(), 0);
    assert.deepEqual(s.counts(), { good: 0, mua: 0, noise: 0, unlabeled: 5 });
  });

  it('clearMany 只清除点名的行', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([1, 2], 'mua');
    s.clearMany([1]);
    assert.equal(s.get(1), undefined);
    assert.equal(s.get(2), 'mua');
  });

  it('清除没标签的行 = no-op，不产生历史', () => {
    const s = createLabelStore({}, { n: 5 });
    const snap = s.snapshot();
    assert.equal(s.clearMany([0, 1]), snap);
    assert.equal(s.canUndo(), false);
  });
});

describe('labelStore 撤销/重做', () => {
  it('undo/redo 逐步回退与前进', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([0], 'good'); // S1
    s.apply([1], 'mua'); // S2
    assert.deepEqual(s.snapshot(), { 0: 'good', 1: 'mua' });
    const s1 = s.undo(); // 退一步，返回的快照 = 只打了 good 的版本
    assert.equal(s1, s.snapshot());
    assert.deepEqual(s1, { 0: 'good' }); // 退到只打了 good
    assert.equal(s.canUndo(), true);
    assert.equal(s.canRedo(), true);
    const s2 = s.undo();
    assert.deepEqual(s2, {}); // 退到初始
    assert.equal(s.canUndo(), false);
    assert.equal(s.canRedo(), true);
    assert.deepEqual(s.redo(), s1 && { 0: 'good' });
    assert.deepEqual(s.snapshot(), { 0: 'good' });
    assert.deepEqual(s.redo(), { 0: 'good', 1: 'mua' });
    assert.equal(s.canRedo(), false);
  });

  it('undo/redo 返回的快照与 snapshot() 一致', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([0], 'good');
    const back = s.undo();
    assert.equal(back, s.snapshot());
    const fwd = s.redo();
    assert.equal(fwd, s.snapshot());
  });

  it('undo 到头返回 null，redo 到头返回 null', () => {
    const s = createLabelStore({}, { n: 5 });
    assert.equal(s.undo(), null); // 空历史：undo 到头
    s.apply([0], 'noise');
    assert.deepEqual(s.undo(), {}); // 正常退一步
    assert.equal(s.undo(), null); // 再退：到头
    assert.deepEqual(s.redo(), { 0: 'noise' }); // 先 redo 回来
    assert.equal(s.redo(), null); // 再 redo：到头
  });

  it('新提交清空 redo 分支（对齐 createHistory）', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([0], 'good');
    s.apply([1], 'good');
    s.undo(); // 回到 S1，redo 可用
    s.apply([2], 'noise'); // 前进：redo 分支作废
    assert.equal(s.canRedo(), false);
    assert.deepEqual(s.snapshot(), { 0: 'good', 2: 'noise' });
  });

  it('历史标注是结构化 data.act.* 文案（菜单显示用）', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([0, 1], 'good');
    s.apply([2], 'mua');
    s.clearMany([2]);
    assert.deepEqual(s.lastLabel(), { code: 'data.act.clear', params: { n: 1 } });
    s.undo(); // 撤销清除
    assert.deepEqual(s.nextRedoLabel(), { code: 'data.act.clear', params: { n: 1 } });
    assert.deepEqual(s.lastLabel(), { code: 'data.act.label', params: { n: 1, label: 'mua' } });
    s.undo();
    assert.deepEqual(s.nextRedoLabel(), { code: 'data.act.label', params: { n: 1, label: 'mua' } });
  });
});

describe('labelStore 上限 200（超限丢最旧）', () => {
  it('超过 200 条后最早的状态被丢弃', () => {
    const s = createLabelStore({}, { n: 1000 });
    for (let r = 0; r < 205; r += 1) {
      s.apply([r], 'good'); // 205 次提交，S_k = 行 0..k-1 有标签
    }
    assert.deepEqual(s.snapshot(), Object.fromEntries(Array.from({ length: 205 }, (_, i) => [i, 'good'])));
    // 退 200 步到达 S5：行 0..4 有标签——S0..S4 已被丢弃
    for (let i = 0; i < 200; i += 1) s.undo();
    assert.equal(s.canUndo(), false);
    assert.deepEqual(s.snapshot(), Object.fromEntries(Array.from({ length: 5 }, (_, i) => [i, 'good'])));
    // redo 200 步回到 S205
    for (let i = 0; i < 200; i += 1) s.redo();
    assert.equal(s.canRedo(), false);
    assert.equal(s.labeledCount(), 205);
  });

  it('上限恰好 200 条时不丢历史', () => {
    const s = createLabelStore({}, { n: 300 });
    for (let r = 0; r < 200; r += 1) s.apply([r], 'mua');
    for (let i = 0; i < 200; i += 1) s.undo();
    assert.deepEqual(s.snapshot(), {}); // 能一直退到初始空状态
  });

  it('自定义 limit 生效', () => {
    const s = createLabelStore({}, { n: 100, limit: 3 });
    for (let r = 0; r < 5; r += 1) s.apply([r], 'good');
    for (let i = 0; i < 3; i += 1) s.undo();
    assert.equal(s.canUndo(), false);
    assert.deepEqual(s.snapshot(), { 0: 'good', 1: 'good' }); // 只剩 3 条历史
  });
});

describe('labelStore 越界 id', () => {
  it('n 设定时：越界 apply/clearMany/get 都抛 RangeError', () => {
    const s = createLabelStore({}, { n: 3 });
    assert.throws(() => s.apply([3], 'good'), RangeError);
    assert.throws(() => s.apply([-1], 'good'), RangeError);
    assert.throws(() => s.clearMany([10]), RangeError);
    assert.throws(() => s.get(99), RangeError);
  });

  it('批量里混入越界 id：整批拒绝，不产生半提交（原子性）', () => {
    const s = createLabelStore({}, { n: 3 });
    assert.throws(() => s.apply([1, 5], 'good'), RangeError);
    assert.deepEqual(s.snapshot(), {});
    assert.equal(s.canUndo(), false);
  });

  it('n 未设（null）：只拒负数与非法值', () => {
    const s = createLabelStore({}, { n: null });
    s.apply([1000], 'good'); // 大行号合法（上界未知）
    assert.equal(s.get(1000), 'good');
    assert.throws(() => s.apply([-2], 'good'), RangeError);
    assert.throws(() => s.apply(['x'], 'good'), RangeError);
    assert.equal(s.counts().unlabeled, null);
  });

  it('非整数行号拒绝', () => {
    const s = createLabelStore({}, { n: 3 });
    assert.throws(() => s.apply([1.5], 'good'), RangeError);
  });
});

describe('labelStore reset / subscribe / 不可变', () => {
  it('reset 清空历史与标签（换文件场景）', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([0], 'good');
    s.apply([1], 'mua');
    s.reset();
    assert.deepEqual(s.snapshot(), {});
    assert.equal(s.canUndo(), false);
    assert.equal(s.canRedo(), false);
    s.apply([2], 'noise');
    assert.equal(s.get(2), 'noise');
  });

  it('subscribe 收到每次变化的新快照，退订后不再收', () => {
    const s = createLabelStore({}, { n: 5 });
    const seen = [];
    const off = s.subscribe((snap) => seen.push(snap));
    s.apply([0], 'good');
    s.undo();
    off();
    s.apply([1], 'mua'); // 已退订，不应记录
    assert.equal(seen.length, 2);
    assert.deepEqual(seen[0], { 0: 'good' });
    assert.deepEqual(seen[1], {});
  });

  it('快照冻结：外部改不动历史（P60 独立定义断言）', () => {
    const s = createLabelStore({}, { n: 5 });
    const snap = s.apply([0], 'good');
    assert.equal(Object.isFrozen(snap), true);
    assert.throws(() => {
      'use strict';
      snap[9] = 'mua'; // 严格模式下写入冻结对象抛 TypeError
    }, TypeError);
    assert.deepEqual(s.snapshot(), { 0: 'good' });
  });

  it('undo/redo 也通知订阅者', () => {
    const s = createLabelStore({}, { n: 5 });
    let calls = 0;
    s.subscribe(() => {
      calls += 1;
    });
    s.apply([0], 'good');
    s.undo();
    s.redo();
    s.reset();
    assert.equal(calls, 4);
  });
});

// ═══════════ 来源：zipStore.test.mjs ═══════════

/**
 * zipStore 单元测试（node --test）。
 * 覆盖：CRC32 已知向量、本地/中央/EOCD 三段签名字节、头字段逐项、
 * 多文件布局偏移自洽（EOCD -> 中央目录 -> 本地头 -> 数据 全链走一遍）、
 * 重复名与空 entries 抛错、手写迷你解析器逐字节读回对账（与 python zipfile 的
 * 独立解包交叉校验在冒烟做，这里用自写解码路径对账）。
 */


const enc = (s) => new TextEncoder().encode(s);

/** 迷你 zip 解析器（只认我们写出的布局：store、无 extra/comment） */
function parseZip(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u16 = (o) => view.getUint16(o, true);
  const u32 = (o) => view.getUint32(o, true);
  // EOCD 在尾部 22 字节
  const eocdOff = bytes.length - 22;
  assert.equal(u32(eocdOff), SIG_EOCD, 'EOCD 签名');
  const eocd = {
    disk: u16(eocdOff + 4),
    cdDisk: u16(eocdOff + 6),
    nDisk: u16(eocdOff + 8),
    nTotal: u16(eocdOff + 10),
    cdSize: u32(eocdOff + 12),
    cdOffset: u32(eocdOff + 16),
    commentLen: u16(eocdOff + 20),
  };
  // 走中央目录
  const entries = [];
  let off = eocd.cdOffset;
  for (let i = 0; i < eocd.nTotal; i += 1) {
    assert.equal(u32(off), SIG_CENTRAL, `中央目录项 ${i} 签名`);
    const nameLen = u16(off + 28);
    const extraLen = u16(off + 30);
    const commentLen = u16(off + 32);
    const entry = {
      flags: u16(off + 8),
      method: u16(off + 10),
      crc: u32(off + 16),
      size: u32(off + 20),
      localOffset: u32(off + 42),
      name: new TextDecoder().decode(bytes.subarray(off + 46, off + 46 + nameLen)),
    };
    // 回跳本地头自洽
    assert.equal(u32(entry.localOffset), SIG_LOCAL, `entry ${entry.name} 本地头签名`);
    const localNameLen = u16(entry.localOffset + 26);
    const localExtraLen = u16(entry.localOffset + 28);
    assert.equal(u16(entry.localOffset + 4), 20, '本地头 version needed');
    assert.equal(u16(entry.localOffset + 6), 0x0800, '本地头 UTF-8 标志位');
    assert.equal(u16(entry.localOffset + 8), 0, 'method = store');
    assert.equal(u32(entry.localOffset + 14), entry.crc, '本地头 crc 与中央目录一致');
    assert.equal(u32(entry.localOffset + 18), entry.size, '本地头压缩大小');
    assert.equal(u32(entry.localOffset + 22), entry.size, '本地头原始大小');
    assert.equal(localNameLen, nameLen);
    const dataStart = entry.localOffset + 30 + localNameLen + localExtraLen;
    entries.push({ ...entry, data: bytes.slice(dataStart, dataStart + entry.size) });
    off += 46 + nameLen + extraLen + commentLen;
  }
  assert.equal(off, eocd.cdOffset + eocd.cdSize, '中央目录走完应恰达 EOCD');
  assert.equal(eocd.commentLen, 0);
  return { eocd, entries };
}

test('crc32 已知向量', () => {
  assert.equal(crc32(enc('123456789')), 0xcbf43926);
  assert.equal(crc32(new Uint8Array(0)), 0);
  assert.equal(crc32(enc('The quick brown fox jumps over the lazy dog')), 0x414fa339);
});

test('crc32 返回无符号 32 位', () => {
  const v = crc32(enc('a'));
  assert.ok(v >= 0 && v <= 0xffffffff);
  assert.ok(Number.isInteger(v));
});

test('单文件 zip：三段签名与头字段', () => {
  const data = enc('hello phy');
  const zip = createZip([{ name: 'params.py', data, date: new Date(2026, 0, 15, 10, 30, 20) }]);
  const { eocd, entries } = parseZip(zip);
  assert.equal(eocd.nTotal, 1);
  assert.equal(entries.length, 1);
  const e = entries[0];
  assert.equal(e.name, 'params.py');
  assert.equal(e.method, 0);
  assert.equal(e.crc, crc32(data));
  assert.equal(e.size, data.length);
  assert.deepEqual(Array.from(e.data), Array.from(data));
  // 签名字节直接断言（PK\x03\x04 / PK\x01\x02 / PK\x05\x06）
  const view = new DataView(zip.buffer);
  assert.equal(view.getUint32(0, true), SIG_LOCAL);
  assert.equal(view.getUint32(e.localOffset, true), SIG_LOCAL);
  assert.equal(view.getUint32(eocd.cdOffset, true), SIG_CENTRAL);
  assert.equal(view.getUint32(zip.length - 22, true), SIG_EOCD);
});

test('UTF-8 文件名落字节', () => {
  const zip = createZip([{ name: 'spike_times.npy', data: enc('x') }]);
  const { entries } = parseZip(zip);
  assert.equal(entries[0].name, 'spike_times.npy');
  // 非 ASCII 名也按 UTF-8 编码（bit11 置位声明）
  const zip2 = createZip([{ name: '导出说明.txt', data: enc('x') }]);
  const { entries: e2 } = parseZip(zip2);
  assert.equal(e2[0].name, '导出说明.txt');
});

test('多文件布局偏移自洽 + 内容读回', () => {
  const items = [
    { name: 'a/params.py', data: enc('sample_rate = 30000.0\n') },
    { name: 'spike_times.npy', data: new Uint8Array([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, 0, 0]) },
    { name: '空文件.npy', data: new Uint8Array(0) },
  ];
  const zip = createZip(items, new Date(2026, 10, 28, 8, 0, 0));
  const { eocd, entries } = parseZip(zip);
  assert.equal(eocd.nDisk, 3); // 本盘条目数（单盘 zip = 总数）
  assert.equal(eocd.cdDisk, 0);
  assert.equal(eocd.nDisk, eocd.nTotal);
  assert.equal(entries.length, items.length);
  for (let i = 0; i < items.length; i += 1) {
    assert.equal(entries[i].name, items[i].name);
    assert.deepEqual(Array.from(entries[i].data), Array.from(items[i].data));
  }
  // 总长恰好 = 各段之和（无冗余字节）：EOCD 后不再有内容
  assert.equal(eocd.commentLen, 0);
});

test('文件名重复抛错', () => {
  assert.throws(() => createZip([{ name: 'x', data: enc('1') }, { name: 'x', data: enc('2') }]), /重复/);
});

test('空 entries / 非法 entry 抛错', () => {
  assert.throws(() => createZip([]), /为空/);
  assert.throws(() => createZip([{ name: '', data: enc('1') }]), /缺 name/);
  assert.throws(() => createZip([{ name: 'x', data: 'not bytes' }]), /Uint8Array/);
});

test('CRC 一致性：改一个字节 crc 必变（阴性对照，P60）', () => {
  const a = crc32(enc('spike_times.npy'));
  const b = crc32(enc('spike_times.npz'));
  assert.notEqual(a, b);
});
