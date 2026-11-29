/**
 * EDF/EEG 线测试（Q1 清理合并）：头解析 + 采样 + 注释 + 会话 + 标注事件栈。
 * 来源（按节顺序）：edfHeader.test.mjs + edfSamples.test.mjs + edfAnnotations.test.mjs + edfSession.test.mjs + eventStore.test.mjs
 * 无改名；去重（四来源完全相同的 loadFixture，保留 edfHeader 节首份）：edfSamples/edfAnnotations/edfSession 各删 3 行重复定义。
 * 用例与断言自旧文件逐字保留（含输出产物路径）；import 按模块并集去重。
 */



import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { openEdfSource, parseMainHeader, parseSignalSubheaders, parseHeader, detectVariant, computeScale, resolveRecordCount, expandYear, parseStartDateTime, createMemorySource, EdfError, ERROR_CODES, MAIN_HEADER_BYTES, SIGNAL_SUBHEADER_BYTES, decodeSignalRecords, decodeSignalRecordsInt16, decodeSignalRecordsInt24, scaleSamples, computeSignalBlockOffset, parseDecimalExact, parseTalBlock, recordStartOnset, scanAnnotations, EdfSession, EdfOpenError, readSignalWindow, isRequest, isResponse, normalizeError, EdfWorkerError, toOpenErrorCode, OPS } from '../src/core/edf/index.js';
import { createEventStore, EVENT_LABELS, DEFAULT_REMOVE_TOLERANCE_S } from '../src/core/edf/eventStore.js';


// ═══════════ 来源：edfHeader.test.mjs ═══════════


function loadFixture(name) {
  return new Uint8Array(readFileSync(new URL(`./fixtures/edf/${name}`, import.meta.url)));
}

describe('变体识别 detectVariant', () => {
  it('EDF：version 字段 "0"（官方 edffile.rec）', () => {
    const bytes = loadFixture('edffile.rec');
    const { variant, versionRaw } = detectVariant(bytes);
    assert.equal(variant, 'edf');
    assert.equal(versionRaw, '0');
  });

  it('BDF：首字节 0xFF + BIOSEMI（合成 bdf_plus_24bit.bdf）', () => {
    const bytes = loadFixture('bdf_plus_24bit.bdf');
    const { variant } = detectVariant(bytes);
    assert.equal(variant, 'bdf');
  });

  it('首字节 0xFF 但不是 BIOSEMI -> unsupported-format', () => {
    const bytes = new Uint8Array(256);
    bytes[0] = 0xff;
    assert.throws(() => detectVariant(bytes), (e) => e instanceof EdfError && e.code === ERROR_CODES.UNSUPPORTED_FORMAT);
  });

  it('版本不是 "0" -> unsupported-format', () => {
    const bytes = new Uint8Array(256).fill(32);
    bytes[0] = 0x31; // '1'
    assert.throws(() => detectVariant(bytes), (e) => e.code === ERROR_CODES.UNSUPPORTED_FORMAT);
  });
});

describe('主头字段（官方 edffile.rec 逐项）', () => {
  let doc;
  it('打开成功且记录数/时长来自头字段', async () => {
    doc = await openEdfSource(createMemorySource(loadFixture('edffile.rec')));
    assert.equal(doc.header.variant, 'edf');
    assert.equal(doc.header.plus, null);
    assert.equal(doc.recordCount, 11);
    assert.equal(doc.recordCountSource, 'header-field');
    assert.equal(doc.header.recordDurationS, 10);
  });

  it('头长 = 256*(ns+1) = 768，与声明一致', () => {
    assert.equal(doc.header.headerBytes, 768);
    assert.equal(doc.header.declaredHeaderBytes, 768);
    assert.equal(doc.header.headerBytes, MAIN_HEADER_BYTES + 2 * SIGNAL_SUBHEADER_BYTES);
    assert.deepEqual(doc.diagnostics, []);
  });

  it('patient/recording/开始时间字段', () => {
    // edffile.rec 的 patient 字段是描述文本（老教学样本，非 EDF+ 规范子字段写法）
    assert.ok(doc.header.patient.includes('3Hz sinewave'));
    assert.ok(doc.header.recording.startsWith('110 seconds'));
    assert.equal(doc.header.startDate, '13.07.00');
    assert.equal(doc.header.startTime, '12.05.48');
    assert.equal(doc.header.startDateTimeIso, '2000-07-13T12:05:48');
  });

  it('信号表：label/unit/数值字段/采样率', () => {
    const [a, b] = doc.header.signals;
    assert.equal(a.label, '3Hz +5/-5 V');
    assert.equal(a.unit, 'V');
    assert.equal(a.physicalMin, -10);
    assert.equal(a.physicalMax, 10);
    assert.equal(a.digitalMin, -2048);
    assert.equal(a.digitalMax, 2048);
    assert.equal(a.samplesPerRecord, 1000);
    assert.equal(a.isAnnotation, false);
    assert.equal(b.samplesPerRecord, 128);
    assert.equal(b.physicalMin, 0);
    assert.equal(b.physicalMax, 1);
  });
});

describe('坑防御（合成样本）', () => {
  it('physical_min == physical_max：scale 退化，物理值恒 pmin', async () => {
    const doc = await openEdfSource(createMemorySource(loadFixture('edf_degenerate_range.edf')));
    const sig = doc.header.signals[0];
    assert.equal(sig.physicalMin, 7.5);
    assert.equal(sig.physicalMax, 7.5);
    assert.equal(sig.scale, null);
  });

  it('physical_min > physical_max：负增益照常算（gain == -1）', async () => {
    const doc = await openEdfSource(createMemorySource(loadFixture('edf_inverted_range.edf')));
    const sig = doc.header.signals[0];
    assert.equal(sig.physicalMin, 500);
    assert.equal(sig.physicalMax, -500);
    assert.equal(sig.scale.gain, -1);
    assert.equal(sig.scale.offset, 0);
  });

  it('数据记录数 = -1：按文件大小与头长反推', async () => {
    const doc = await openEdfSource(createMemorySource(loadFixture('edf_records_minus1.edf')));
    assert.equal(doc.header.declaredRecordCount, -1);
    assert.equal(doc.recordCount, 4);
    assert.equal(doc.recordCountSource, 'computed-from-file-size');
  });
});

describe('resolveRecordCount', () => {
  const header = (declared, headerBytes, recordByteLength) => ({
    declaredRecordCount: declared,
    headerBytes,
    recordByteLength,
  });

  it('记录数 -1 -> 容量反推', () => {
    const r = resolveRecordCount(header(-1, 768, 30), 768 + 30 * 5);
    assert.equal(r.recordCount, 5);
    assert.equal(r.source, 'computed-from-file-size');
  });

  it('声明数超出容量（截断文件）-> 收缩并记 diagnostic', () => {
    const r = resolveRecordCount(header(10, 768, 30), 768 + 30 * 3);
    assert.equal(r.recordCount, 3);
    assert.equal(r.source, 'clamped-to-file-size');
    assert.equal(r.diagnostics[0].code, 'truncated-data');
  });

  it('正常声明 -> 原样采信', () => {
    const r = resolveRecordCount(header(10, 768, 30), 768 + 30 * 10);
    assert.equal(r.recordCount, 10);
    assert.equal(r.source, 'header-field');
    assert.deepEqual(r.diagnostics, []);
  });
});

describe('上限守卫', () => {
  it('文件 >1GiB -> too-large（不触发任何真实读取）', async () => {
    let reads = 0;
    const fakeSource = {
      byteLength: 1073741824 + 1,
      async readBytes() { reads += 1; return new Uint8Array(0); },
    };
    await assert.rejects(
      () => openEdfSource(fakeSource),
      (e) => e.code === ERROR_CODES.TOO_LARGE,
    );
    assert.equal(reads, 0);
  });

  it('信号数 >512 -> too-many-signals', async () => {
    const bytes = new Uint8Array(256).fill(32);
    bytes[0] = 0x30; // '0'
    const nsField = Buffer.from('513');
    bytes.set(nsField, 252);
    await assert.rejects(
      () => openEdfSource(createMemorySource(bytes)),
      (e) => e.code === ERROR_CODES.TOO_MANY_SIGNALS,
    );
  });

  it('信号数 <=0 -> bad-signal-count', async () => {
    const bytes = new Uint8Array(256).fill(32);
    bytes[0] = 0x30;
    bytes.set(Buffer.from('0'), 252);
    await assert.rejects(
      () => openEdfSource(createMemorySource(bytes)),
      (e) => e.code === ERROR_CODES.BAD_SIGNAL_COUNT,
    );
  });

  it('头字段非数字 -> bad-header', async () => {
    const bytes = new Uint8Array(256).fill(32);
    bytes[0] = 0x30;
    bytes.set(Buffer.from('abc'), 252);
    await assert.rejects(
      () => openEdfSource(createMemorySource(bytes)),
      (e) => e.code === ERROR_CODES.BAD_HEADER,
    );
  });
});

describe('过短文件', () => {
  it('不足 256 字节 -> too-short', async () => {
    await assert.rejects(
      () => openEdfSource(createMemorySource(new Uint8Array(10))),
      (e) => e.code === ERROR_CODES.TOO_SHORT,
    );
  });

  it('子头区域超出文件 -> too-short', async () => {
    // 主头写 ns=3（需要 3*256 子头字节），实际只有 256+10 字节
    const bytes = new Uint8Array(256 + 10).fill(32);
    bytes[0] = 0x30;
    bytes.set(Buffer.from('1024'), 184); // 头字节数字段先给合法数字，让校验走到区域检查
    bytes.set(Buffer.from('3'), 252);
    await assert.rejects(
      () => openEdfSource(createMemorySource(bytes)),
      (e) => e.code === ERROR_CODES.TOO_SHORT,
    );
  });
});

describe('缩放参数 computeScale', () => {
  it('正常增益', () => {
    const s = computeScale(-500, 500, -500, 500);
    assert.equal(s.gain, 1);
    assert.equal(s.offset, 0);
  });

  it('负增益（极性反转）', () => {
    const s = computeScale(500, -500, -500, 500);
    assert.equal(s.gain, -1);
    assert.equal(s.offset, 0);
  });

  it('pmax == pmin -> null（退化，不得除零）', () => {
    assert.equal(computeScale(7.5, 7.5, -2048, 2047), null);
  });

  it('dmax <= dmin -> null（规范禁止，防御退化）', () => {
    assert.equal(computeScale(-100, 100, 5, 5), null);
    assert.equal(computeScale(-100, 100, 10, 5), null);
  });
});

describe('日期解析', () => {
  it('裁剪日规则：yy 00..84 -> 20yy，85..99 -> 19yy', () => {
    assert.equal(expandYear(0), 2000);
    assert.equal(expandYear(84), 2084);
    assert.equal(expandYear(85), 1985);
    assert.equal(expandYear(99), 1999);
    assert.equal(expandYear(100), null);
    assert.equal(expandYear(-1), null);
  });

  it('正常时间 -> ISO 本地墙上钟字符串', () => {
    const t = parseStartDateTime('13.07.00', '12.05.48');
    assert.equal(t.startDateTimeIso, '2000-07-13T12:05:48');
    assert.deepEqual(t.diagnostics, []);
  });

  it('脏日期 -> 记 diagnostic 不抛', () => {
    const t = parseStartDateTime('85.85.85', '99.99.99');
    assert.equal(t.startDateTimeIso, null);
    assert.equal(t.diagnostics[0].code, 'bad-start-datetime');
  });
});

describe('子头字段主序布局', () => {
  it('parseHeader 两段入口与 parseMainHeader+parseSignalSubheaders 等价', () => {
    const bytes = loadFixture('edffile.rec');
    const main = parseMainHeader(bytes, bytes.length);
    const subs = bytes.subarray(MAIN_HEADER_BYTES, main.headerBytes);
    const assembled = assembleFrom(main, subs);
    const direct = parseHeader(bytes.subarray(0, MAIN_HEADER_BYTES), subs, bytes.length);
    assert.deepEqual(direct.signals.map((s) => s.label), assembled.signals.map((s) => s.label));
    assert.equal(direct.headerBytes, assembled.headerBytes);
  });

  function assembleFrom(main, subs) {
    const signals = parseSignalSubheaders(subs, main.ns, main.variant);
    const recordByteLength = signals.reduce((sum, s) => sum + s.recordByteLength, 0);
    return { signals, headerBytes: main.headerBytes, recordByteLength };
  }
});

// ═══════════ 来源：edfSamples.test.mjs ═══════════



async function openDoc(name) {
  return openEdfSource(createMemorySource(loadFixture(name)));
}

describe('Int16 解交织（edf_basic_two_signals.edf，数字值逐位已知）', () => {
  let doc;
  let bytes;
  it('信号 0：3 记录各 10 样本，模式 r*100+i*10-450', async () => {
    bytes = loadFixture('edf_basic_two_signals.edf');
    doc = await openDoc('edf_basic_two_signals.edf');
    const digital = decodeSignalRecordsInt16(bytes.subarray(doc.header.headerBytes), doc.header, 0, 3);
    assert.equal(digital.length, 30);
    const expected = [];
    for (let r = 0; r < 3; r += 1) {
      for (let i = 0; i < 10; i += 1) expected.push(r * 100 + i * 10 - 450);
    }
    assert.deepEqual(Array.from(digital), expected);
  });

  it('信号 1：解交织后仍是完整时间序列（不是记录连续排布）', async () => {
    const digital = decodeSignalRecords(bytes.subarray(doc.header.headerBytes), doc.header, 1, 3);
    const expected = [];
    for (let r = 0; r < 3; r += 1) {
      for (let i = 0; i < 5; i += 1) expected.push(-500 + i * 200);
    }
    assert.deepEqual(Array.from(digital), expected);
  });

  it('负值样本（如 -450）符号扩展正确', () => {
    const digital = decodeSignalRecordsInt16(bytes.subarray(doc.header.headerBytes), doc.header, 0, 3);
    assert.ok(digital.every((v) => v >= -500 && v <= 500), `全部落在 16 位符号范围内: ${digital[0]}`);
    assert.equal(digital[0], -450);
  });
});

describe('Int24 符号扩展（bdf_plus_24bit.bdf，全域值）', () => {
  it('逐位等于生成器的数字序列', async () => {
    const doc = await openDoc('bdf_plus_24bit.bdf');
    const bytes = loadFixture('bdf_plus_24bit.bdf');
    const digital = decodeSignalRecordsInt24(bytes.subarray(doc.header.headerBytes), doc.header, 0, 3);
    const expected = [
      -8388608, -1, 0, 8388607,
      -8388607, 1, 8388606, 123456,
      -123456, -32768, 32767, 4096,
    ];
    assert.deepEqual(Array.from(digital), expected);
  });

  it('Int24 解码器拒绝用在 2 字节信号上（防呆）', async () => {
    const doc = await openDoc('edf_basic_two_signals.edf');
    const bytes = loadFixture('edf_basic_two_signals.edf');
    assert.throws(() => decodeSignalRecordsInt24(bytes.subarray(doc.header.headerBytes), doc.header, 0, 3));
  });
});

describe('缩放行为', () => {
  it('增益 1：物理值 == 数字值（edf_basic 信号 0）', async () => {
    const doc = await openDoc('edf_basic_two_signals.edf');
    const bytes = loadFixture('edf_basic_two_signals.edf');
    const digital = decodeSignalRecords(bytes.subarray(doc.header.headerBytes), doc.header, 0, 3);
    const physical = scaleSamples(digital, doc.header.signals[0]);
    assert.deepEqual(Array.from(physical), Array.from(digital)); // 逐位相等（gain=1, offset=0）
  });

  it('增益 0.1：物理值 == (数字值+500)/10（edf_basic 信号 1，pmin=0 带 50 偏移）', async () => {
    const doc = await openDoc('edf_basic_two_signals.edf');
    const bytes = loadFixture('edf_basic_two_signals.edf');
    const digital = decodeSignalRecords(bytes.subarray(doc.header.headerBytes), doc.header, 1, 3);
    const physical = scaleSamples(digital, doc.header.signals[1]);
    for (let i = 0; i < digital.length; i += 1) {
      assert.equal(physical[i], (digital[i] + 500) / 10); // gain 恰 0.1、offset 50：解析等式逐位一致
    }
  });

  it('增益 0 退化：物理值恒 pmin=7.5（不得除零）', async () => {
    const doc = await openDoc('edf_degenerate_range.edf');
    const bytes = loadFixture('edf_degenerate_range.edf');
    const digital = decodeSignalRecords(bytes.subarray(doc.header.headerBytes), doc.header, 0, 2);
    const physical = scaleSamples(digital, doc.header.signals[0]);
    assert.equal(physical.length, 8);
    assert.ok(Array.from(physical).every((v) => v === 7.5));
    // 数字值仍保留原样（解码与缩放分层）
    assert.deepEqual(Array.from(digital), [0, 1, 2, 3, 4, 5, 6, 7]);
  });

  it('负增益 -1：物理值 == -数字值（极性反转照常缩放，不额外翻转）', async () => {
    const doc = await openDoc('edf_inverted_range.edf');
    const bytes = loadFixture('edf_inverted_range.edf');
    const digital = decodeSignalRecords(bytes.subarray(doc.header.headerBytes), doc.header, 0, 2);
    const physical = scaleSamples(digital, doc.header.signals[0]);
    for (let i = 0; i < digital.length; i += 1) {
      assert.equal(physical[i], -digital[i]);
    }
  });
});

describe('记录内块偏移', () => {
  it('排在前面的信号块长之和（2 信号 EDF：信号 1 偏移 = 20 字节）', async () => {
    const doc = await openDoc('edf_basic_two_signals.edf');
    assert.equal(computeSignalBlockOffset(doc.header, 0), 0);
    assert.equal(computeSignalBlockOffset(doc.header, 1), 20);
  });

  it('含注释通道的 EDF+：注释块偏移 = 前面信号块长之和', async () => {
    const doc = await openDoc('edfplus_c_events.edf');
    // 信号 0（10×2=20）+ 信号 1（5×2=10）= 30；注释信号块长 120
    assert.equal(computeSignalBlockOffset(doc.header, 2), 30);
    assert.equal(doc.header.signals[2].recordByteLength, 120);
    assert.equal(doc.header.signals[2].isAnnotation, true);
  });
});

// ═══════════ 来源：edfAnnotations.test.mjs ═══════════



const CORPUS_OSAS = new URL('../data/corpus/edf/Osas2002plusQRS.edf', import.meta.url);

describe('十进制定点精确解析 parseDecimalExact', () => {
  it('整数与小数', () => {
    const a = parseDecimalExact('+12.345');
    assert.equal(a.seconds, 12.345);
    assert.equal(a.numerator, 12345n);
    assert.equal(a.denominator, 1000n);
    const b = parseDecimalExact('-0.5');
    assert.equal(b.seconds, -0.5);
    assert.equal(b.numerator, -5n);
    assert.equal(b.denominator, 10n);
    const c = parseDecimalExact('+567');
    assert.equal(c.seconds, 567);
    assert.equal(c.denominator, 1n);
  });

  it('8 位小数：精确有理数，不经浮点累计', () => {
    const a = parseDecimalExact('1.00000001');
    assert.equal(a.numerator, 100000001n);
    assert.equal(a.denominator, 100000000n);
    // f64 秒值与精确有理数一致（单次除法，误差 <= 1 ulp）
    assert.ok(Math.abs(a.seconds - 1.00000001) <= 1e-18);
  });

  it('畸形输入 -> null（不猜）', () => {
    assert.equal(parseDecimalExact(''), null);
    assert.equal(parseDecimalExact('abc'), null);
    assert.equal(parseDecimalExact('1.2.3'), null);
    assert.equal(parseDecimalExact('+'), null);
  });

  it('裸小数点前后缺数字仍可解析（-.5 = -0.5）', () => {
    const a = parseDecimalExact('-.5');
    assert.equal(a.seconds, -0.5);
    const b = parseDecimalExact('+5.');
    assert.equal(b.seconds, 5);
  });
});

describe('TAL 块解析 parseTalBlock', () => {
  it('单 TAL：+onset 0x15 dur 0x14 text 0x14 0x00', () => {
    const bytes = new TextEncoder().encode('+1.5');
    const block = new Uint8Array([...bytes, 0x15, ...new TextEncoder().encode('0.25'), 0x14, ...new TextEncoder().encode('Apnea'), 0x14, 0x00]);
    const tal = parseTalBlock(block);
    assert.equal(tal.malformed, 0);
    assert.equal(tal.events.length, 1);
    assert.equal(tal.events[0].onset.seconds, 1.5);
    assert.equal(tal.events[0].duration.seconds, 0.25);
    assert.equal(tal.events[0].text, 'Apnea');
  });

  it('无时长的 TAL：duration 为 null', () => {
    const enc = new TextEncoder();
    const block = new Uint8Array([...enc.encode('+2'), 0x14, ...enc.encode('X'), 0x14, 0x00]);
    const tal = parseTalBlock(block);
    assert.equal(tal.events[0].duration, null);
  });

  it('同一 onset/duration 挂多条注释（分隔 0x14 共享）', () => {
    const enc = new TextEncoder();
    const block = new Uint8Array([
      ...enc.encode('+3'), 0x14, ...enc.encode('First'), 0x14, ...enc.encode('Second'), 0x14, 0x00,
    ]);
    const tal = parseTalBlock(block);
    assert.equal(tal.malformed, 0);
    assert.equal(tal.events.length, 2);
    assert.equal(tal.events[0].text, 'First');
    assert.equal(tal.events[1].text, 'Second');
    assert.equal(tal.events[1].onset.seconds, 3);
  });

  it('多条 TAL + 尾部 0 填充', () => {
    const enc = new TextEncoder();
    const block = new Uint8Array([
      ...enc.encode('+0'), 0x14, 0x14, 0x00,
      ...enc.encode('+0.760'), 0x14, ...enc.encode('QRS'), 0x14, 0x00,
      0, 0, 0, 0,
    ]);
    const tal = parseTalBlock(block);
    assert.equal(tal.malformed, 0);
    assert.equal(tal.events.length, 2);
    assert.equal(tal.events[0].text, '');
    assert.equal(tal.events[1].text, 'QRS');
  });

  it('UTF-8 文本', () => {
    const enc = new TextEncoder();
    const block = new Uint8Array([...enc.encode('+1'), 0x14, ...enc.encode('事件A'), 0x14, 0x00]);
    const tal = parseTalBlock(block);
    assert.equal(tal.events[0].text, '事件A');
  });

  it('畸形：onset 不在块首 -> 记 malformed，已解析部分保留', () => {
    const enc = new TextEncoder();
    const block = new Uint8Array([0x14, ...enc.encode('junk'), 0x14, 0x00]);
    const tal = parseTalBlock(block);
    assert.equal(tal.malformed, 1);
    assert.equal(tal.events.length, 0);
  });

  it('畸形：onset 非数字 -> malformed', () => {
    const enc = new TextEncoder();
    const block = new Uint8Array([...enc.encode('+abc'), 0x14, ...enc.encode('x'), 0x14, 0x00]);
    assert.equal(parseTalBlock(block).malformed, 1);
  });

  it('时间保持注释：首条空文本的 onset 即记录起点', () => {
    const enc = new TextEncoder();
    const block = new Uint8Array([...enc.encode('+20.25'), 0x14, 0x14, 0x00]);
    const onset = recordStartOnset(parseTalBlock(block));
    assert.equal(onset.seconds, 20.25);
  });
});

describe('EDF+C 注释扫描与 rebase（合成 edfplus_c_events.edf）', () => {
  it('事件清单（时间保持 + 事件），rebase 到首记录起点', async () => {
    const bytes = loadFixture('edfplus_c_events.edf');
    const doc = await openEdfSource(createMemorySource(bytes));
    const scan = await scanAnnotations(createMemorySource(bytes), doc);
    assert.equal(scan.timelineSource, 'contiguous');
    assert.equal(scan.malformedTalCount, 0);
    // 记录起点（rebase）：t0 = 0.25，4 记录连续 -> 0/1/2/3
    assert.deepEqual(Array.from(scan.recordStartsS), [0, 1, 2, 3]);
    const evs = scan.annotations;
    assert.equal(evs.length, 10); // 4 时间保持 + 6 事件
    const byText = Object.fromEntries(evs.filter((e) => e.text).map((e) => [e.text, e]));
    assert.equal(byText['Event A'].onsetS, 0.25); // raw 0.5 - t0 0.25
    assert.equal(byText['Event A'].durationS, 1.5);
    assert.equal(byText['Fine onset'].onsetS, parseDecimalExact('0.7500001').seconds);
    assert.equal(byText['Multi'].onsetS, 1.75);
    assert.equal(byText['Same onset second text'].onsetS, 1.75);
    assert.equal(byText['Before record'].onsetS, -0.75); // 负 onset：raw -0.5 - 0.25
    assert.equal(byText['Tail'].onsetS, 3.35); // raw 3.6（相对文件起点）- t0 0.25
    assert.equal(byText['Tail'].durationS, 0.2);
    assert.equal(byText['Tail'].recordIndex, 3);
    assert.equal(byText['Before record'].recordIndex, 1);
  });
});

describe('EDF+D 时间轴重建（合成 edfplus_d_gaps.edf）', () => {
  it('记录起点来自各记录首条空文本时间戳（0 / 5.5 / 20.25）', async () => {
    const bytes = loadFixture('edfplus_d_gaps.edf');
    const doc = await openEdfSource(createMemorySource(bytes));
    assert.equal(doc.header.plus, 'D');
    const scan = await scanAnnotations(createMemorySource(bytes), doc);
    assert.equal(scan.timelineSource, 'timekeeping');
    const starts = Array.from(scan.recordStartsS);
    assert.ok(Math.abs(starts[0] - 0) < 1e-12);
    assert.ok(Math.abs(starts[1] - 5.5) < 1e-12);
    assert.ok(Math.abs(starts[2] - 20.25) < 1e-12);
    const evs = scan.annotations;
    assert.equal(evs.length, 5); // 3 时间保持 + 2 事件
    const byText = Object.fromEntries(evs.filter((e) => e.text).map((e) => [e.text, e]));
    assert.equal(byText['During gap window'].onsetS, 5.6);
    assert.equal(byText['During gap window'].durationS, 0.8);
    assert.equal(byText['In second segment'].onsetS, 19); // 负向相对记录起点，合法
  });
});

describe('官方 EDF+ 语料（data/corpus/edf/Osas2002plusQRS.edf，语料不在场则跳过）', () => {
  it('QRS 注释清单与官方逐字节 TAL 布局一致', async () => {
    if (!existsSync(CORPUS_OSAS)) {
      console.log('    (跳过：语料 data/corpus/edf/Osas2002plusQRS.edf 不在场)');
      return;
    }
    const bytes = new Uint8Array(readFileSync(CORPUS_OSAS));
    const source = createMemorySource(bytes);
    const doc = await openEdfSource(source);
    const scan = await scanAnnotations(source, doc);
    assert.equal(doc.header.plus, 'C');
    assert.equal(scan.malformedTalCount, 0);
    // 120 条记录各有 1 条时间保持（空文本）+ 1556 条 QRS 事件
    assert.equal(scan.annotations.length, 1676);
    const qrs = scan.annotations.filter((e) => e.text === 'QRS');
    assert.equal(qrs.length, 1556);
    assert.ok(Math.abs(qrs[0].onsetS - 0.76) < 1e-12);
    assert.ok(Math.abs(qrs[1].onsetS - 1.61) < 1e-12);
    // 时间轴连续：120 记录 × 10s
    assert.deepEqual(Array.from(scan.recordStartsS.slice(0, 3)), [0, 10, 20]);
    assert.equal(scan.recordStartsS[119], 1190);
  });
});

describe('注释通道缺失的普通 EDF', () => {
  it('扫描结果为空数组 + 连续时间轴（不抛错）', async () => {
    const bytes = loadFixture('edf_basic_two_signals.edf');
    const doc = await openEdfSource(createMemorySource(bytes));
    const scan = await scanAnnotations(createMemorySource(bytes), doc);
    assert.deepEqual(scan.annotations, []);
    assert.equal(scan.timelineSource, 'contiguous');
    assert.deepEqual(Array.from(scan.recordStartsS), [0, 1, 2]);
  });
});

describe('BDF+ 注释通道（BDF Annotations label）', () => {
  it('isAnnotation 判定 + 扫描（合成 bdf_plus_24bit.bdf）', async () => {
    const bytes = loadFixture('bdf_plus_24bit.bdf');
    const doc = await openEdfSource(createMemorySource(bytes));
    assert.equal(doc.header.signals[1].isAnnotation, true);
    const scan = await scanAnnotations(createMemorySource(bytes), doc);
    assert.equal(scan.annotations.length, 4); // 3 时间保持 + 1 事件
    const ev = scan.annotations.find((e) => e.text === 'B event');
    assert.equal(ev.onsetS, 2.5);
    assert.equal(ev.durationS, 0.5);
  });
});

describe('bytesSource 随机访问偏移', () => {
  it('memory source 在任意偏移读出的字节与源一致', () => {
    const src = new Uint8Array(1000);
    for (let i = 0; i < src.length; i += 1) src[i] = i & 0xff;
    const source = createMemorySource(src);
    // 同步断言包装：readBytes 是 Promise，这里用同步抽样校验内部 slice 语义
    assert.equal(source.byteLength, 1000);
    return source.readBytes(500, 8).then((chunk) => {
      assert.deepEqual(Array.from(chunk), [500 & 0xff, 501 & 0xff, 502 & 0xff, 503 & 0xff, 504 & 0xff, 505 & 0xff, 506 & 0xff, 507 & 0xff]);
    });
  });

  it('越界读取 -> out-of-range', async () => {
    const source = createMemorySource(new Uint8Array(10));
    await assert.rejects(() => source.readBytes(5, 6), (e) => e instanceof EdfError && e.code === ERROR_CODES.OUT_OF_RANGE);
    await assert.rejects(() => source.readBytes(-1, 2), (e) => e.code === ERROR_CODES.OUT_OF_RANGE);
  });

  it('readBytes 返回副本（改动不影响源）', async () => {
    const src = new Uint8Array([1, 2, 3]);
    const source = createMemorySource(src);
    const chunk = await source.readBytes(0, 3);
    chunk[0] = 99;
    assert.equal(src[0], 1);
  });
});

// ═══════════ 来源：edfSession.test.mjs ═══════════



describe('EdfSession inline 全链路', () => {
  it('open 官方 edffile.rec：meta 快照齐全且深冻结', async () => {
    const session = await EdfSession.open(createMemorySource(loadFixture('edffile.rec')));
    const meta = session.meta;
    assert.equal(meta.format, 'edf');
    assert.equal(meta.plus, null);
    assert.equal(meta.recordCount, 11);
    assert.equal(meta.recordDurationS, 10);
    assert.equal(meta.durationS, 110);
    assert.equal(meta.fileSize, 25584);
    assert.equal(meta.startDateTimeIso, '2000-07-13T12:05:48');
    assert.equal(meta.signals.length, 2);
    assert.equal(meta.signals[0].sampleRate, 100);
    assert.equal(meta.signals[0].isAnnotation, false);
    assert.ok(Object.isFrozen(meta));
    assert.ok(Object.isFrozen(meta.signals));
    await session.close();
  });

  it('readWindow：整数窗口采样数与缩放（官方 calib.rec 方波 ±50uV）', async () => {
    const session = await EdfSession.open(createMemorySource(loadFixture('calib.rec')));
    const win = await session.readWindow(0, 10);
    assert.equal(win.signals.length, 1);
    assert.equal(win.signals[0].label, 'Calibration');
    assert.equal(win.signals[0].sampleRate, 100);
    assert.equal(win.signals[0].data.length, 1000);
    assert.ok(win.signals[0].data instanceof Float32Array);
    await session.close();
  });

  it('readWindow：窗口起止合法，超出末尾自动截断', async () => {
    const session = await EdfSession.open(createMemorySource(loadFixture('edf_basic_two_signals.edf')));
    const win = await session.readWindow(2, 50); // 文件只有 3s
    assert.equal(win.signals[0].data.length, 10); // 只剩最后 1 条记录
    assert.deepEqual(Array.from(win.recordIndices), [2]);
    await session.close();
  });

  it('readWindow：窗口起点越过末尾 -> 空 signals（不抛错）', async () => {
    const session = await EdfSession.open(createMemorySource(loadFixture('edf_basic_two_signals.edf')));
    const win = await session.readWindow(999, 1);
    assert.deepEqual(win.recordIndices, []);
    assert.deepEqual(win.signals, []);
    await session.close();
  });

  it('readWindow：注释通道不出现在窗口信号里', async () => {
    const session = await EdfSession.open(createMemorySource(loadFixture('edfplus_c_events.edf')));
    const win = await session.readWindow(0, 4);
    assert.equal(win.signals.length, 2); // 2 数据信号，注释通道跳过
    assert.ok(win.signals.every((s) => !s.label.includes('Annotations')));
    await session.close();
  });

  it('annotations()：两次调用返回同一缓存对象', async () => {
    const session = await EdfSession.open(createMemorySource(loadFixture('edfplus_c_events.edf')));
    const a = await session.annotations();
    const b = await session.annotations();
    assert.equal(a, b);
    assert.equal(a.length, 10);
    assert.ok(Object.isFrozen(a));
    await session.close();
  });

  it('close 幂等；关闭后任何方法 -> closed 错误', async () => {
    const session = await EdfSession.open(createMemorySource(loadFixture('calib.rec')));
    await session.close();
    await session.close(); // 幂等
    assert.throws(() => session.meta, (e) => e.code === ERROR_CODES.CLOSED);
    await assert.rejects(() => session.readWindow(0, 1), (e) => e.code === ERROR_CODES.CLOSED);
    await assert.rejects(() => session.annotations(), (e) => e.code === ERROR_CODES.CLOSED);
  });

  it('EDF+D：首窗前惰性建时间轴，窗口取跨洞记录并如实给 recordIndices', async () => {
    const session = await EdfSession.open(createMemorySource(loadFixture('edfplus_d_gaps.edf')));
    const win = await session.readWindow(4, 3); // 覆盖记录 1（起点 5.5）
    assert.deepEqual(Array.from(win.recordIndices), [1]);
    assert.ok(Math.abs(win.recordStartsS[0] - 5.5) < 1e-12);
    assert.equal(win.signals[0].data.length, 2);
    await session.close();
  });
});

describe('open 失败 -> EdfOpenError', () => {
  it('非 Blob 非 source 入参 -> bad-input', async () => {
    await assert.rejects(
      () => EdfSession.open(42),
      (e) => e instanceof EdfOpenError && e.code === 'bad-input',
    );
  });

  it('垃圾字节 -> unsupported-format（open 抛 EdfOpenError，错误后资源已回收）', async () => {
    const junk = new Uint8Array(256).fill(0x41);
    await assert.rejects(
      () => EdfSession.open(createMemorySource(junk)),
      (e) => {
        assert.ok(e instanceof EdfOpenError);
        assert.equal(e.code, 'unsupported-format');
        assert.equal(e.name, 'EdfOpenError');
        return true;
      },
    );
  });

  it('记录数 -1 的文件能开（meta.recordCountSource 如实声明）', async () => {
    const session = await EdfSession.open(createMemorySource(loadFixture('edf_records_minus1.edf')));
    assert.equal(session.meta.recordCount, 4);
    assert.equal(session.meta.recordCountSource, 'computed-from-file-size');
    await session.close();
  });
});

describe('readSignalWindow 纯函数守卫（窗口字节上限）', () => {
  it('窗口覆盖字节超上限 -> window-too-large，且在任何读取前触发', async () => {
    const doc = await openEdfSource(createMemorySource(loadFixture('edf_basic_two_signals.edf')));
    // 伪造一个"巨大"的时间轴与记录数：1e6 条记录 × 30B = 30MB… 需要超 256MB，
    // 用 1e7 条记录（300MB）触发；source 若被真实读取立即抛错（守卫必须先拦）
    const fakeSource = {
      byteLength: doc.header.headerBytes,
      async readBytes() { throw new Error('guard must fire before any read'); },
    };
    const starts = new Float64Array(10000000);
    for (let i = 0; i < starts.length; i += 1) starts[i] = i;
    await assert.rejects(
      () => readSignalWindow(fakeSource, { ...doc, recordCount: 10000000 }, starts, 0, 10000000),
      (e) => e instanceof EdfError && e.code === ERROR_CODES.WINDOW_TOO_LARGE,
    );
  });

  it('非法参数 -> bad-input（startS 负数 / durationS 非正）', async () => {
    const doc = await openEdfSource(createMemorySource(loadFixture('edf_basic_two_signals.edf')));
    const source = createMemorySource(loadFixture('edf_basic_two_signals.edf'));
    const starts = new Float64Array([0, 1, 2]);
    await assert.rejects(
      () => readSignalWindow(source, doc, starts, -1, 1),
      (e) => e.code === ERROR_CODES.BAD_INPUT,
    );
    await assert.rejects(
      () => readSignalWindow(source, doc, starts, 0, 0),
      (e) => e.code === ERROR_CODES.BAD_INPUT,
    );
    await assert.rejects(
      () => readSignalWindow(source, doc, starts, 0, Number.NaN),
      (e) => e.code === ERROR_CODES.BAD_INPUT,
    );
  });
});

describe('worker 协议纯函数', () => {
  it('isRequest：只认 {id 正整数, op 字符串}', () => {
    assert.equal(isRequest({ id: 1, op: 'ping' }), true);
    assert.equal(isRequest({ id: 0, op: 'ping' }), false);
    assert.equal(isRequest({ id: 1.5, op: 'ping' }), false);
    assert.equal(isRequest({ id: 1 }), false);
    assert.equal(isRequest(null), false);
  });

  it('isResponse：按 id + ok 判定', () => {
    assert.equal(isResponse({ id: 1, ok: true }), true);
    assert.equal(isResponse({ id: 1, ok: false, error: { code: 'x', message: 'y' } }), true);
    assert.equal(isResponse({ id: 1 }), false);
    assert.equal(isResponse({ ok: true }), false);
  });

  it('normalizeError：EdfError 原样透传，其余归 worker-internal', () => {
    const e = new EdfError(ERROR_CODES.BAD_HEADER, 'x');
    assert.deepEqual(normalizeError(e), { code: 'bad-header', message: 'x' });
    const w = new EdfWorkerError(ERROR_CODES.WORKER_INTERNAL, 'y');
    assert.deepEqual(normalizeError(w), { code: 'worker-internal', message: 'y' });
    assert.deepEqual(normalizeError(new TypeError('boom')), { code: 'worker-internal', message: 'boom' });
  });

  it('toOpenErrorCode：已知核心码原样映射，未知返回 null', () => {
    assert.equal(toOpenErrorCode(new EdfError(ERROR_CODES.TOO_SHORT, 'x')), 'too-short');
    assert.equal(toOpenErrorCode(new EdfError(ERROR_CODES.WINDOW_TOO_LARGE, 'x')), 'window-too-large');
    assert.equal(toOpenErrorCode(new EdfWorkerError('some-unknown-code', 'x')), null);
    assert.equal(toOpenErrorCode(new TypeError('x')), null);
  });

  it('OPS 常量齐全且冻结', () => {
    assert.deepEqual(Object.keys(OPS).sort(), ['CLOSE_FILE', 'INIT', 'OPEN_BLOB', 'PING', 'READ_ANNOTATIONS', 'READ_WINDOW']);
    assert.ok(Object.isFrozen(OPS));
  });
});

// ═══════════ 来源：eventStore.test.mjs ═══════════


describe('eventStore 插入与快照', () => {
  it('add 写入事件，snapshot 是按 onsetS 升序的数组', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(5, 'spike');
    s.add(1.2, 'artifact');
    s.add(3, 'mark');
    assert.deepEqual(s.snapshot(), [
      { onsetS: 1.2, label: 'artifact' },
      { onsetS: 3, label: 'mark' },
      { onsetS: 5, label: 'spike' },
    ]);
    assert.equal(s.count(), 3);
  });

  it('同刻事件保持插入顺序（升序稳定）', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(2, 'spike');
    s.add(2, 'mark');
    s.add(2, 'artifact');
    assert.deepEqual(s.snapshot().map((e) => e.label), ['spike', 'mark', 'artifact']);
  });

  it('每次 add 产生新快照引用；标签白名单外拒绝', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    const snap0 = s.snapshot();
    const snap1 = s.add(1, 'mark');
    assert.notEqual(snap1, snap0);
    assert.throws(() => s.add(1, 'bad'), /未知事件标签/);
    assert.deepEqual(EVENT_LABELS, ['artifact', 'spike', 'mark']);
    assert.equal(s.count(), 1); // 被拒的 add 不留痕迹
  });

  it('onsetS 非法（负数/NaN/Infinity）拒绝且不产生历史', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    assert.throws(() => s.add(-1, 'mark'), RangeError);
    assert.throws(() => s.add(NaN, 'mark'), RangeError);
    assert.throws(() => s.add(Infinity, 'mark'), RangeError);
    assert.throws(() => s.add('x', 'mark'), RangeError);
    assert.equal(s.canUndo(), false);
  });

  it('maxOnsetS 上界：超出文件时长拒绝', () => {
    const s = createEventStore([], { maxOnsetS: 10 });
    s.add(10, 'mark'); // 恰好等于上界合法
    assert.throws(() => s.add(10.001, 'mark'), RangeError);
    assert.equal(s.count(), 1);
  });

  it('counts 按标签统计', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(1, 'artifact');
    s.add(2, 'artifact');
    s.add(3, 'spike');
    assert.deepEqual(s.counts(), { artifact: 2, spike: 1, mark: 0 });
  });
});

describe('eventStore removeNearest（0 键删除路径）', () => {
  it('容差内删最近的一个，返回被删事件', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(5, 'spike');
    s.add(5.8, 'mark');
    const removed = s.removeNearest(6, 2);
    assert.deepEqual(removed, { onsetS: 5.8, label: 'mark' });
    assert.deepEqual(s.snapshot(), [{ onsetS: 5, label: 'spike' }]);
  });

  it('容差外无可删事件返回 null 且不产生历史', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(5, 'spike');
    const snap = s.snapshot();
    assert.equal(s.removeNearest(50, 2), null);
    assert.equal(s.snapshot(), snap);
    // 历史里只有那一次 add（未命中的删除不进历史）
    s.undo();
    assert.deepEqual(s.snapshot(), []);
    assert.equal(s.canUndo(), false);
  });

  it('空仓库 removeNearest 返回 null', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    assert.equal(s.removeNearest(1), null);
  });

  it('距离并列（同刻多条）取数组里最早的那条', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(5, 'spike');
    s.add(5, 'mark');
    const removed = s.removeNearest(5, DEFAULT_REMOVE_TOLERANCE_S);
    assert.equal(removed.label, 'spike'); // 同刻先插入的先删
    assert.deepEqual(s.snapshot(), [{ onsetS: 5, label: 'mark' }]);
  });

  it('默认容差 2 秒（任务书"光标附近"的量化）', () => {
    assert.equal(DEFAULT_REMOVE_TOLERANCE_S, 2);
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(2.5, 'mark');
    // 光标在 4.4：|4.4-2.5|=1.9 <= 2，删得到；光标在 4.6：距离 2.1，删不到
    assert.notEqual(s.removeNearest(4.4), null);
    s.add(2.5, 'mark');
    assert.equal(s.removeNearest(4.6), null);
  });

  it('自定义容差生效；负容差拒绝', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(5, 'mark');
    assert.notEqual(s.removeNearest(7, 2), null);
    s.add(5, 'mark');
    assert.equal(s.removeNearest(7, 0.1), null);
    s.add(5, 'mark');
    assert.throws(() => s.removeNearest(5, -1), RangeError);
  });
});

describe('eventStore 撤销/重做', () => {
  it('undo/redo 逐步回退与前进，返回值与 snapshot() 一致', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(1, 'artifact'); // S1
    s.add(2, 'spike'); // S2
    const s1 = s.undo();
    assert.equal(s1, s.snapshot());
    assert.deepEqual(s1, [{ onsetS: 1, label: 'artifact' }]);
    const s0 = s.undo();
    assert.deepEqual(s0, []);
    assert.equal(s.canUndo(), false);
    assert.deepEqual(s.redo(), s0 && s1);
    assert.deepEqual(s.redo(), [{ onsetS: 1, label: 'artifact' }, { onsetS: 2, label: 'spike' }]);
    assert.equal(s.canRedo(), false);
  });

  it('undo 到头返回 null，redo 到头返回 null', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    assert.equal(s.undo(), null);
    s.add(1, 'mark');
    assert.deepEqual(s.undo(), []);
    assert.equal(s.undo(), null);
    assert.deepEqual(s.redo(), [{ onsetS: 1, label: 'mark' }]);
    assert.equal(s.redo(), null);
  });

  it('删除后撤销恢复事件（含时间与标签），重做再删', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(4, 'spike');
    s.removeNearest(4);
    assert.deepEqual(s.snapshot(), []);
    s.undo();
    assert.deepEqual(s.snapshot(), [{ onsetS: 4, label: 'spike' }]);
    s.redo();
    assert.deepEqual(s.snapshot(), []);
  });

  it('新提交清空 redo 分支', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(1, 'mark');
    s.add(2, 'mark');
    s.undo();
    s.add(3, 'spike');
    assert.equal(s.canRedo(), false);
    assert.deepEqual(s.snapshot(), [{ onsetS: 1, label: 'mark' }, { onsetS: 3, label: 'spike' }]);
  });

  it('历史标注是 eeg.act.* 结构化文案（菜单双语显示用）', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(1, 'artifact');
    s.add(2, 'spike');
    s.removeNearest(2);
    assert.deepEqual(s.lastLabel(), { code: 'eeg.act.removeSpike', params: {} });
    s.undo(); // 撤销删除
    assert.deepEqual(s.nextRedoLabel(), { code: 'eeg.act.removeSpike', params: {} });
    assert.deepEqual(s.lastLabel(), { code: 'eeg.act.addSpike', params: {} });
    s.undo();
    assert.deepEqual(s.nextRedoLabel(), { code: 'eeg.act.addSpike', params: {} });
    assert.deepEqual(s.lastLabel(), { code: 'eeg.act.addArtifact', params: {} });
  });
});

describe('eventStore 上限 200（超限丢最旧）', () => {
  it('超过 200 条后最早的版本被丢弃', () => {
    const s = createEventStore([], { maxOnsetS: 100000 });
    for (let i = 0; i < 205; i += 1) {
      s.add(i, 'mark'); // 205 次提交
    }
    assert.equal(s.count(), 205);
    for (let i = 0; i < 200; i += 1) s.undo();
    assert.equal(s.canUndo(), false);
    assert.equal(s.count(), 5); // 只能退回到前 5 个事件的状态
    assert.deepEqual(s.snapshot()[0], { onsetS: 0, label: 'mark' });
    for (let i = 0; i < 200; i += 1) s.redo();
    assert.equal(s.canRedo(), false);
    assert.equal(s.count(), 205);
  });

  it('恰好 200 条时不丢历史，能退到空仓库', () => {
    const s = createEventStore([], { maxOnsetS: 100000 });
    for (let i = 0; i < 200; i += 1) s.add(i, 'spike');
    for (let i = 0; i < 200; i += 1) s.undo();
    assert.equal(s.canUndo(), false);
    assert.deepEqual(s.snapshot(), []);
  });

  it('自定义 limit 生效', () => {
    const s = createEventStore([], { maxOnsetS: 100, limit: 3 });
    for (let i = 0; i < 5; i += 1) s.add(i, 'mark');
    for (let i = 0; i < 3; i += 1) s.undo();
    assert.equal(s.canUndo(), false);
    assert.equal(s.count(), 2);
  });
});

describe('eventStore reset / subscribe / 不可变', () => {
  it('reset 清空历史与事件（换文件场景）', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    s.add(1, 'mark');
    s.add(2, 'spike');
    s.reset();
    assert.deepEqual(s.snapshot(), []);
    assert.equal(s.canUndo(), false);
    assert.equal(s.canRedo(), false);
    s.add(3, 'artifact');
    assert.equal(s.count(), 1);
  });

  it('reset 带初始事件时归一排序并拒绝非法项', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    const snap = s.reset([{ onsetS: 9, label: 'mark' }, { onsetS: 2, label: 'spike' }]);
    assert.deepEqual(snap, [{ onsetS: 2, label: 'spike' }, { onsetS: 9, label: 'mark' }]);
    assert.throws(() => s.reset([{ onsetS: 1, label: 'bogus' }]), /未知事件标签/);
  });

  it('构造时非法初始事件直接拒绝', () => {
    assert.throws(() => createEventStore([{ onsetS: -5, label: 'mark' }]), RangeError);
    assert.throws(() => createEventStore([null]), Error);
    assert.throws(() => createEventStore([{ onsetS: 1 }]), /未知事件标签/);
  });

  it('subscribe 收到每次变化的新快照，退订后不再收', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    const seen = [];
    const off = s.subscribe((snap) => seen.push(snap));
    s.add(1, 'mark');
    s.undo();
    off();
    s.add(2, 'mark'); // 已退订，不应记录
    assert.equal(seen.length, 2);
    assert.deepEqual(seen[0], [{ onsetS: 1, label: 'mark' }]);
    assert.deepEqual(seen[1], []);
  });

  it('快照与事件对象都冻结：外部改不动历史（P60 独立定义断言）', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    const snap = s.add(1, 'mark');
    assert.equal(Object.isFrozen(snap), true);
    assert.equal(Object.isFrozen(snap[0]), true);
    assert.throws(() => {
      'use strict';
      snap.push({ onsetS: 9, label: 'mark' }); // 冻结数组写入抛 TypeError
    }, TypeError);
    assert.throws(() => {
      'use strict';
      snap[0].onsetS = 99; // 冻结事件对象写入抛 TypeError
    }, TypeError);
    assert.deepEqual(s.snapshot(), [{ onsetS: 1, label: 'mark' }]);
  });

  it('undo/redo/reset 也通知订阅者', () => {
    const s = createEventStore([], { maxOnsetS: 100 });
    let calls = 0;
    s.subscribe(() => {
      calls += 1;
    });
    s.add(1, 'mark');
    s.undo();
    s.redo();
    s.reset();
    assert.equal(calls, 4);
  });
});
