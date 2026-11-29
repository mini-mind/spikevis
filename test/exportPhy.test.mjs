/**
 * exportPhy 单元测试（node --test）。
 * 覆盖：roundHalfEven 与 python round 逐位一致（含 .5 边界）、writeNpy 头字节校验
 * （\x93NUMPY 魔数、版本 1.0、u16 头长、64 字节对齐、\\n 收尾、dtype 串）、
 * 三种 dtype 数据读回、buildPhyExport 十文件组装全字段断言（含负时间 offset、
 * 零尖峰 unit、非连续 unit id、并列样本稳定性）、空表拒绝、非法入参抛错。
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  writeNpy,
  buildPhyExport,
  roundHalfEven,
  DEFAULT_SAMPLE_RATE,
  EXPORT_FILE_NAMES,
} from '../src/nwb/exportPhy.js';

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
