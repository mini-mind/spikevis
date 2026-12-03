/**
 * EEG 事件标注 TSV 往返与导入单元测试（覆盖全部 6 条预注册判据 + eventStore 导入集成）。
 *
 * 判据清单（跑前写死）：
 *  1. 往返无损：导出 N 条事件（含 duration=0、非整数 onset、带空格与制表符以外特殊字符
 *     label）-> 解析回来逐条全等（onset/duration 走 parseDecimalExact 十进制精确比较，
 *     不走浮点近似）；
 *  2. BIDS events.tsv：onset 必填、duration 缺失按 0、label 列名 label/trial_type/
 *     value_name 均可识别、多余列忽略、制表符分隔、支持 \r\n 行尾；
 *  3. 非法输入：缺 onset 列、onset 非数字、onset 为负数 -> 整份拒绝并给出含行号的报错；
 *  4. onset 超出记录时长：解析不拒绝（完整保留），并准确给出超出记录范围的事件计数；
 *  5. 合并/替换语义：合并时完全相同的事件不重复，替换后只剩导入事件；
 *  6. 阴性对照：把解析器故意改成浮点解析后，判据 1 里的精确相等断言必须失败。
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  parseDecimalExact,
  createEventStore,
  serializeEventsTsv,
  parseEventsTsv,
  mergeEvents,
  replaceEvents,
  countOutOfRangeEvents,
  eventsAreEqual,
  decimalEqual,
  formatDecimalExact,
  numberToDecimalExact,
  EventsParseError,
  EVENTS_PARSE_ERROR_CODES,
} from '../src/core/edf/index.js';

/** 独立定义（P60）：逐条精确断言两组事件在 onset/duration 十进制有理数与 label 上全等 */
function assertRoundtripExactEqual(actual, expected) {
  assert.equal(actual.length, expected.length, `事件条数不一致：实际 ${actual.length}，期望 ${expected.length}`);
  for (let i = 0; i < expected.length; i += 1) {
    const a = actual[i];
    const e = expected[i];
    // 直接交叉乘比较 BigInt 分子分母，不走浮点 seconds 近似
    assert.equal(typeof a.onsetExact?.numerator, 'bigint', `第 ${i + 1} 条缺少精确 onsetExact.numerator`);
    assert.equal(typeof a.onsetExact?.denominator, 'bigint', `第 ${i + 1} 条缺少精确 onsetExact.denominator`);
    assert.equal(
      a.onsetExact.numerator * e.onsetExact.denominator,
      e.onsetExact.numerator * a.onsetExact.denominator,
      `第 ${i + 1} 条 onset 精确值不等：实际 ${formatDecimalExact(a.onsetExact)}，期望 ${formatDecimalExact(e.onsetExact)}`,
    );
    assert.equal(
      a.durationExact.numerator * e.durationExact.denominator,
      e.durationExact.numerator * a.durationExact.denominator,
      `第 ${i + 1} 条 duration 精确值不等：实际 ${formatDecimalExact(a.durationExact)}，期望 ${formatDecimalExact(e.durationExact)}`,
    );
    assert.equal(a.label, e.label, `第 ${i + 1} 条 label 不等：实际 ${JSON.stringify(a.label)}，期望 ${JSON.stringify(e.label)}`);
  }
}

/** 构造带精确十进制 onset/duration 的测试事件夹具（供判据 1 与判据 6 阴性对照共用） */
function makeExactEvent(onsetStr, durationStr, label) {
  const onsetExact = parseDecimalExact(onsetStr);
  const durationExact = parseDecimalExact(durationStr);
  assert.ok(onsetExact, `测试夹具 onset 非法: ${onsetStr}`);
  assert.ok(durationExact, `测试夹具 duration 非法: ${durationStr}`);
  return {
    onsetS: onsetExact.seconds,
    durationS: durationExact.seconds,
    label,
    onsetExact,
    durationExact,
  };
}

/** 判据 1 与判据 6 共用的 N=7 条事件集：覆盖 duration=0、非整数高精度 onset、空格与特殊字符 label */
const ROUNDTRIP_EVENTS = [
  makeExactEvent('0', '0', 'artifact'),
  makeExactEvent('0.1', '0', 'left hand imagery'),
  makeExactEvent('2.375', '1.25', 'stim/A+1, "50%" (Ch-1); \\raw'),
  makeExactEvent('12.34567890123456789', '0', 'spike [F3-C3] #42 @100%'),
  makeExactEvent('15.5', '0.30000000000000004', '眼动 伪迹: 右/左'),
  makeExactEvent('100.00000000000001', '0.0000001', ' padded label '),
  makeExactEvent('120.5', '0', "O'Brien's {trial=7} & <tag>"),
];

describe('判据 1：导出 -> 解析往返无损（十进制精确比较）', () => {
  it('N 条事件（含 duration=0、高精度非整数 onset、带空格与特殊字符 label）往返逐条全等', () => {
    const tsv = serializeEventsTsv(ROUNDTRIP_EVENTS);
    const parsed = parseEventsTsv(tsv);
    assertRoundtripExactEqual(parsed.events, ROUNDTRIP_EVENTS);

    // 独立核对：直接切 TSV 文本中的原始十进制串，用 parseDecimalExact 逐行比对
    const lines = tsv.split('\n');
    assert.equal(lines[0], 'onset_s\tduration_s\tlabel');
    assert.equal(lines.length, ROUNDTRIP_EVENTS.length + 1);
    for (let i = 0; i < ROUNDTRIP_EVENTS.length; i += 1) {
      const [rawOnset, rawDur, rawLabel] = lines[i + 1].split('\t');
      assert.ok(decimalEqual(parseDecimalExact(rawOnset), parsed.events[i].onsetExact));
      assert.ok(decimalEqual(parseDecimalExact(rawDur), parsed.events[i].durationExact));
      assert.equal(rawLabel, parsed.events[i].label);
    }
  });

  it('零条事件往返无损（仅表头 -> 空事件数组）', () => {
    const tsv = serializeEventsTsv([]);
    assert.equal(tsv, 'onset_s\tduration_s\tlabel');
    const parsed = parseEventsTsv(tsv);
    assert.deepEqual(parsed.events, []);
  });

  it('导入进 eventStore 后再次导出并解析，二次往返依然逐条精确全等', () => {
    const tsv1 = serializeEventsTsv(ROUNDTRIP_EVENTS);
    const parsed1 = parseEventsTsv(tsv1);
    const store = createEventStore([], { maxOnsetS: 20 }); // 刻意设小 maxOnsetS，确保超范围事件也被保留
    store.importEvents(parsed1.events, { mode: 'replace' });
    const tsv2 = serializeEventsTsv([...store.snapshot()]);
    const parsed2 = parseEventsTsv(tsv2);
    assertRoundtripExactEqual(parsed2.events, ROUNDTRIP_EVENTS);
  });

  it('label 包含制表符或换行符时序列化明确拒绝（防破坏 TSV 结构）', () => {
    assert.throws(() => serializeEventsTsv([{ onsetS: 1, durationS: 0, label: 'a\tb' }]));
    assert.throws(() => serializeEventsTsv([{ onsetS: 1, durationS: 0, label: 'a\nb' }]));
    assert.throws(() => serializeEventsTsv([{ onsetS: 1, durationS: 0, label: 'a\rb' }]));
  });
});

describe('判据 2：BIDS events.tsv 格式与列名变体容忍', () => {
  it('仅含 onset 必填列时 duration 缺失按 0、label 按空串', () => {
    const tsv = 'onset\r\n0.5\r\n12.25\r\n';
    const parsed = parseEventsTsv(tsv);
    assert.equal(parsed.columns.onset, 'onset');
    assert.equal(parsed.columns.duration, null);
    assert.equal(parsed.columns.label, null);
    assert.equal(parsed.events.length, 2);
    assert.ok(decimalEqual(parsed.events[0].onsetExact, parseDecimalExact('0.5')));
    assert.ok(decimalEqual(parsed.events[0].durationExact, parseDecimalExact('0')));
    assert.equal(parsed.events[0].durationS, 0);
    assert.equal(parsed.events[0].label, '');
    assert.ok(decimalEqual(parsed.events[1].onsetExact, parseDecimalExact('12.25')));
    assert.equal(parsed.events[1].durationS, 0);
  });

  it('label 列名 label / trial_type / value_name / value 均可识别，且多余列忽略', () => {
    const cases = [
      {
        col: 'label',
        tsv: 'sample\tonset\tduration\tlabel\tresponse_time\r\n100\t1.25\t0.5\tspike\t0.32\r\n',
        expectedLabel: 'spike',
      },
      {
        col: 'trial_type',
        tsv: 'onset\tduration\ttrial_type\tvalue\tstim_file\r\n2.5\t1.0\tleft_hand\t1\timg01.png\r\n',
        expectedLabel: 'left_hand',
      },
      {
        col: 'value_name',
        tsv: 'onset\tvalue_name\textra_col\r\n3.75\tauditory oddball\tignored\r\n',
        expectedLabel: 'auditory oddball',
      },
      {
        col: 'value',
        tsv: 'onset\tduration\tvalue\tnotes\r\n4.125\tn/a\tS 12\tok\r\n',
        expectedLabel: 'S 12',
      },
    ];
    for (const c of cases) {
      const parsed = parseEventsTsv(c.tsv);
      assert.equal(parsed.columns.label, c.col, `应识别列 ${c.col}`);
      assert.equal(parsed.events.length, 1);
      assert.equal(parsed.events[0].label, c.expectedLabel);
    }
  });

  it('支持 UTF-8 BOM、大小写混合表头、duration 空串/n/a 按 0、科学计数法与 \\r\\n 行尾', () => {
    const tsv = '\uFEFFONSET_S\tDuration_S\tTrial_Type\tHED\r\n1.5e-3\t\tflash\tSensory-event\r\n2.5e1\tN/A\tbeep\tAuditory\r\n';
    const parsed = parseEventsTsv(tsv);
    assert.equal(parsed.events.length, 2);
    assert.ok(decimalEqual(parsed.events[0].onsetExact, parseDecimalExact('0.0015')));
    assert.equal(parsed.events[0].durationS, 0);
    assert.equal(parsed.events[0].label, 'flash');
    assert.ok(decimalEqual(parsed.events[1].onsetExact, parseDecimalExact('25')));
    assert.equal(parsed.events[1].durationS, 0);
    assert.equal(parsed.events[1].label, 'beep');
  });
});

describe('判据 3：非法输入整份拒绝并给出含行号的错误信息', () => {
  it('空内容与纯空白 -> 整份拒绝并报第 1 行', () => {
    for (const bad of ['', '   \r\n\t\n']) {
      assert.throws(
        () => parseEventsTsv(bad),
        (err) => err instanceof EventsParseError
          && err.code === EVENTS_PARSE_ERROR_CODES.EMPTY_INPUT
          && err.line === 1
          && /1/.test(err.message),
      );
    }
  });

  it('缺少 onset 列（含误用逗号分隔的 CSV）-> 整份拒绝并报表头行号', () => {
    assert.throws(
      () => parseEventsTsv('duration\tlabel\n0.5\tmark\n'),
      (err) => err instanceof EventsParseError
        && err.code === EVENTS_PARSE_ERROR_CODES.MISSING_ONSET_COLUMN
        && err.line === 1
        && /1/.test(err.message),
    );
    // 表头在第 2 行（首行为空行）时，报错行号必须是物理第 2 行
    assert.throws(
      () => parseEventsTsv('\nonset,duration,label\n1.0,0,mark\n'),
      (err) => err instanceof EventsParseError
        && err.code === EVENTS_PARSE_ERROR_CODES.MISSING_ONSET_COLUMN
        && err.line === 2
        && /2/.test(err.message),
    );
  });

  it('onset 非数字或为空 -> 整份拒绝（不静默丢行）并给出精确物理行号', () => {
    const tsv = [
      'onset\tduration\tlabel', // 行 1
      '1.0\t0\tmark',            // 行 2（合法）
      '',                        // 行 3（空行）
      'not_a_number\t0\tspike',  // 行 4（非法）
      '3.0\t0\tartifact',        // 行 5（合法）
    ].join('\n');
    assert.throws(
      () => parseEventsTsv(tsv),
      (err) => err instanceof EventsParseError
        && err.code === EVENTS_PARSE_ERROR_CODES.INVALID_ONSET
        && err.line === 4
        && /4/.test(err.message),
    );

    const tsvEmptyOnset = 'onset\tduration\tlabel\n1.0\t0\ta\n\t0\tb\n';
    assert.throws(
      () => parseEventsTsv(tsvEmptyOnset),
      (err) => err instanceof EventsParseError
        && err.code === EVENTS_PARSE_ERROR_CODES.INVALID_ONSET
        && err.line === 3
        && /3/.test(err.message),
    );
  });

  it('onset 为负数 -> 整份拒绝并给出精确行号', () => {
    const tsv = 'onset\tduration\tlabel\r\n0.5\t0\ta\r\n-0.01\t0\tb\r\n2.0\t0\tc\r\n';
    assert.throws(
      () => parseEventsTsv(tsv),
      (err) => err instanceof EventsParseError
        && err.code === EVENTS_PARSE_ERROR_CODES.NEGATIVE_ONSET
        && err.line === 3
        && /3/.test(err.message),
    );
  });

  it('duration 非数字或负数 -> 整份拒绝并给出精确行号', () => {
    assert.throws(
      () => parseEventsTsv('onset\tduration\tlabel\n1.0\tbad\tmark\n'),
      (err) => err instanceof EventsParseError
        && err.code === EVENTS_PARSE_ERROR_CODES.INVALID_DURATION
        && err.line === 2
        && /2/.test(err.message),
    );
    assert.throws(
      () => parseEventsTsv('onset\tduration\tlabel\n1.0\t0\ta\n2.0\t-0.5\tb\n'),
      (err) => err instanceof EventsParseError
        && err.code === EVENTS_PARSE_ERROR_CODES.NEGATIVE_DURATION
        && err.line === 3
        && /3/.test(err.message),
    );
  });
});

describe('判据 4：onset 超出记录时长不拒绝且给出范围外计数', () => {
  it('解析完整保留超范围事件，并精确统计超出记录时长的条数（恰好等于时长不算超出）', () => {
    const tsv = [
      'onset\tduration\tlabel',
      '0\t0\tstart',
      '19.5\t0.5\tnear_end',
      '20\t0\tat_boundary',
      '20.000001\t0\tjust_past',
      '25.5\t1.0\tpast_1',
      '100\t0\tpast_2',
    ].join('\n');
    const parsed = parseEventsTsv(tsv, { durationS: 20 });
    assert.equal(parsed.events.length, 6);
    assert.equal(parsed.outOfRangeCount, 3);
    assert.equal(countOutOfRangeEvents(parsed.events, 20), 3);
    assert.equal(countOutOfRangeEvents(parsed.events, 200), 0);
    // 导入到 maxOnsetS=20 的 eventStore 同样保留全部 6 条不抛错
    const store = createEventStore([], { maxOnsetS: 20 });
    store.importEvents(parsed.events, { mode: 'replace' });
    assert.equal(store.count(), 6);
    assert.equal(countOutOfRangeEvents([...store.snapshot()], 20), 3);
  });
});

describe('判据 5：合并语义（完全相同不重复）与替换语义（只剩导入事件）', () => {
  it('合并语义：完全相同的事件（含不同尾零写法与点事件 duration 缺失/0 等价）不重复，差异项正常并入', () => {
    const store = createEventStore([], { maxOnsetS: 60 });
    store.add(2, 'artifact'); // 点事件，无 durationS 字段（等价于 duration=0）
    store.add(5, 'spike', 1.5);

    const incomingTsv = [
      'onset\tduration\tlabel',
      '2.000\t0\tartifact',     // 与已有 (2, 0, artifact) 完全相同 -> 跳过
      '2\t0\tmark',             // 同刻不同标签 -> 并入
      '2\t0.5\tartifact',       // 同刻不同时长 -> 并入
      '5.0\t1.50\tspike',       // 与已有 (5, 1.5, spike) 完全相同 -> 跳过
      '8.25\t0\tleft hand',     // 全新自由标签事件 -> 并入
      '8.25\t0\tleft hand',     // 同份导入内的完全相同重复 -> 跳过
    ].join('\n');
    const parsed = parseEventsTsv(incomingTsv);

    const res = store.importEvents(parsed.events, { mode: 'merge' });
    assert.equal(res.addedCount, 3);
    assert.equal(res.skippedCount, 3);
    assert.equal(store.count(), 5);
    assert.deepEqual(
      store.snapshot().map((e) => [e.onsetS, e.durationS ?? 0, e.label]),
      [
        [2, 0, 'artifact'],
        [2, 0, 'mark'],
        [2, 0.5, 'artifact'],
        [5, 1.5, 'spike'],
        [8.25, 0, 'left hand'],
      ],
    );

    // 再次合并完全同一份数据：全部跳过且不产生空撤销步
    const res2 = store.importEvents(parsed.events, { mode: 'merge' });
    assert.equal(res2.addedCount, 0);
    assert.equal(res2.skippedCount, 6);
    assert.equal(store.count(), 5);

    // 撤销一次回到导入前的 2 条，重做回到 5 条
    store.undo();
    assert.equal(store.count(), 2);
    store.redo();
    assert.equal(store.count(), 5);
  });

  it('替换语义：替换后只剩导入的事件，且支持撤销恢复原有事件', () => {
    const store = createEventStore([], { maxOnsetS: 60 });
    store.add(1, 'artifact');
    store.add(3, 'mark');

    const incoming = parseEventsTsv('onset\tduration\tlabel\n10.5\t0.25\ttrial A\n4.25\t0\ttrial B\n').events;
    const res = store.importEvents(incoming, { mode: 'replace' });
    assert.equal(res.addedCount, 2);
    assert.equal(store.count(), 2);
    // 升序排列且只剩导入的事件
    assert.deepEqual(
      store.snapshot().map((e) => [e.onsetS, e.durationS, e.label]),
      [
        [4.25, 0, 'trial B'],
        [10.5, 0.25, 'trial A'],
      ],
    );

    // 撤销恢复原先 2 条，重做再回到替换后的 2 条
    store.undo();
    assert.deepEqual(store.snapshot().map((e) => e.label), ['artifact', 'mark']);
    store.redo();
    assert.deepEqual(store.snapshot().map((e) => e.label), ['trial B', 'trial A']);
  });

  it('纯函数 mergeEvents / replaceEvents 与 eventsAreEqual 语义一致，非法 mode 显式拒绝', () => {
    const a = [makeExactEvent('1.5', '0', 'go')];
    const b = [makeExactEvent('1.50', '0.0', 'go'), makeExactEvent('0.5', '0.2', 'nogo')];
    assert.equal(eventsAreEqual(a[0], b[0]), true);
    const merged = mergeEvents(a, b);
    assert.equal(merged.addedCount, 1);
    assert.equal(merged.skippedCount, 1);
    assert.deepEqual(merged.events.map((e) => e.label), ['nogo', 'go']);
    const replaced = replaceEvents(b);
    assert.deepEqual(replaced.map((e) => e.label), ['nogo', 'go']);

    const store = createEventStore([]);
    assert.throws(() => store.importEvents([], { mode: 'invalid' }), /不支持的导入模式/);
  });

  it('导入自由标签事件后 removeNearest 可正常删除并产出有效历史标注', () => {
    const store = createEventStore([], { maxOnsetS: 60 });
    const incoming = parseEventsTsv('onset\tduration\tlabel\n4.0\t0\tcustom stim\n').events;
    store.importEvents(incoming, { mode: 'replace' });
    const removed = store.removeNearest(4.1, 1);
    assert.equal(removed.label, 'custom stim');
    assert.equal(store.count(), 0);
    assert.deepEqual(store.lastLabel(), { code: 'eeg.act.removeCustom', params: { label: 'custom stim' } });
    store.undo();
    assert.equal(store.count(), 1);
  });
});

describe('判据 6：阴性对照（故意改为浮点解析，判据 1 精确相等必须失败）', () => {
  it('把解析器故意换成 IEEE 754 浮点解析后，同一份判据 1 夹具与精确断言必须失败', () => {
    const tsv = serializeEventsTsv(ROUNDTRIP_EVENTS);

    // 确认正向精确路径通过
    const exactParsed = parseEventsTsv(tsv);
    assertRoundtripExactEqual(exactParsed.events, ROUNDTRIP_EVENTS);

    // 构造故意劣化为浮点解析的解析器：先经 Number() 转 IEEE 754 f64，再转换为十进制对象
    // （对 1e-7 等极小数也能正常解析，唯独在超过 f64 53 位精度的小数上丢失低位数字）
    const buggyFloatParser = (raw) => {
      const n = Number(raw);
      if (!Number.isFinite(n)) return null;
      return numberToDecimalExact(n);
    };

    const floatParsed = parseEventsTsv(tsv, { decimalParser: buggyFloatParser });
    assert.equal(floatParsed.events.length, ROUNDTRIP_EVENTS.length);

    // 验证如果只用浮点 seconds 比较，会被精度截断蒙混过关（证明浮点比较抓不到此误差）
    assert.equal(
      floatParsed.events[3].onsetS,
      ROUNDTRIP_EVENTS[3].onsetS,
      'f64 seconds 对比无法区分 12.34567890123456789 与其浮点舍入值',
    );

    // 用判据 1 的精确相等断言检验浮点解析结果：必须失败（抛出 AssertionError）
    assert.throws(
      () => assertRoundtripExactEqual(floatParsed.events, ROUNDTRIP_EVENTS),
      assert.AssertionError,
      '故意改成浮点解析后，判据 1 的精确相等断言必须失败',
    );
  });
});
