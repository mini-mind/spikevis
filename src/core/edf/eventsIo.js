/**
 * EEG 事件标注 TSV 的序列化、解析、合并/替换与范围检查（纯逻辑，零 DOM/Vue/i18n）。
 *
 * 兼容两类制表符分隔（TSV）格式：
 *  - 本工具导出的三列格式：onset_s / duration_s / label；
 *  - BIDS events.tsv 及常见变体：onset 必填（支持 onset / onset_s / onset_sec / onset_seconds），
 *    duration 可选（缺失、空串或 n/a 按 0 处理），label 可选（支持 label / trial_type /
 *    value_name / value / event_type / description / type / name），多余列忽略。
 *
 * 精度纪律：onset 与 duration 一律经 annotations.js 的 parseDecimalExact 做 BigInt
 * 十进制定点精确解析与比较，不经浮点近似；序列化时优先写出精确十进制表示，保证
 * 导出 → 解析往返逐条无损全等。
 *
 * 错误纪律：缺 onset 列、onset/duration 非数字或为负数时整份拒绝并抛 EventsParseError
 * （含 1-based 行号与结构化错误码），绝不静默丢行。
 * onset 超出记录时长不拒绝（保留事件），由 countOutOfRangeEvents 计算超范围条数供 UI 提示。
 */

import { parseDecimalExact } from './annotations.js';
import { EdfError, ERROR_CODES, deepFreeze } from './errors.js';

/** 精确十进制零常量（BigInt 0 / 1） */
export const ZERO_DECIMAL = Object.freeze({
  numerator: 0n,
  denominator: 1n,
  seconds: 0,
});

/** TSV 解析结构化错误码（UI 层按 code 映射到双语文案，不依赖中文 message 匹配） */
export const EVENTS_PARSE_ERROR_CODES = Object.freeze({
  EMPTY_INPUT: 'empty-input',
  MISSING_ONSET_COLUMN: 'missing-onset-column',
  INVALID_ONSET: 'invalid-onset',
  NEGATIVE_ONSET: 'negative-onset',
  INVALID_DURATION: 'invalid-duration',
  NEGATIVE_DURATION: 'negative-duration',
});

/** 列名变体优先级表（统一按 trim + lowerCase 匹配） */
const ONSET_COLUMN_ALIASES = Object.freeze(['onset', 'onset_s', 'onset_sec', 'onset_seconds']);
const DURATION_COLUMN_ALIASES = Object.freeze(['duration', 'duration_s', 'duration_sec', 'duration_seconds']);
const LABEL_COLUMN_ALIASES = Object.freeze([
  'label',
  'trial_type',
  'value_name',
  'value',
  'event_type',
  'description',
  'type',
  'name',
]);

/** 允许展开科学计数法的指数绝对值上限（防极端输入撑爆内存） */
const MAX_SCIENTIFIC_EXP = 30;

/**
 * 事件 TSV 解析错误：携带结构化错误码、1-based 原始物理行号和触发错误的原始值。
 */
export class EventsParseError extends Error {
  constructor(code, line, message, value = null) {
    super(message);
    this.name = 'EventsParseError';
    this.code = code;
    this.line = line;
    this.value = value;
  }
}

/** 精确有理数判等（交叉乘，避免浮点近似） */
export function decimalEqual(a, b) {
  return a.numerator * b.denominator === b.numerator * a.denominator;
}

/** 精确有理数比较：a < b 返回 -1，a > b 返回 1，相等返回 0 */
export function decimalCompare(a, b) {
  const diff = a.numerator * b.denominator - b.numerator * a.denominator;
  if (diff < 0n) return -1;
  if (diff > 0n) return 1;
  return 0;
}

/**
 * 将十进制定点精确值无损格式化为规范十进制字符串（去除无意义的尾随零与孤立小数点）。
 * 例如 { numerator: 150n, denominator: 100n } -> "1.5"；
 * { numerator: 1234567890123456789n, denominator: 100000000000000000n } -> "12.34567890123456789"。
 */
export function formatDecimalExact(dec) {
  if (!dec || typeof dec.numerator !== 'bigint' || typeof dec.denominator !== 'bigint' || dec.denominator <= 0n) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, '无效的精确十进制对象');
  }
  if (dec.numerator === 0n) return '0';
  const neg = dec.numerator < 0n;
  const absNum = neg ? -dec.numerator : dec.numerator;
  const den = dec.denominator;
  // parseDecimalExact 产出的分母恒为 10^k；先求幂次 scale
  let scale = 0;
  let pow10 = 1n;
  while (pow10 < den) {
    pow10 *= 10n;
    scale += 1;
  }
  if (pow10 === den) {
    if (scale === 0) return (neg ? '-' : '') + absNum.toString();
    const digits = absNum.toString().padStart(scale + 1, '0');
    const intPart = digits.slice(0, digits.length - scale);
    const fracPart = digits.slice(digits.length - scale).replace(/0+$/, '');
    const body = fracPart.length > 0 ? `${intPart}.${fracPart}` : intPart;
    return neg ? `-${body}` : body;
  }
  // 兜底：非 10^k 分母（非本模块构造）回退 f64 十进制表示
  const fallback = Number(dec.numerator) / Number(dec.denominator);
  return formatNumberDecimal(fallback);
}

/**
 * 将科学计数法字符串（如 "1.5e-3"、"2.5E+2"）按纯字符移位无损展开为普通十进制串，
 * 以便直接送入 parseDecimalExact 而不经过 IEEE 754 浮点转换。非法或指数超限返回 null。
 */
function expandScientificDecimal(text) {
  const m = /^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))[eE]([+-]?\d+)$/.exec(text);
  if (!m) return null;
  const sign = m[1] === '-' ? '-' : '';
  const intPart = m[2] ?? '';
  const fracPart = m[3] ?? m[4] ?? '';
  const exp = Number(m[5]);
  if (!Number.isSafeInteger(exp) || Math.abs(exp) > MAX_SCIENTIFIC_EXP) return null;
  const digits = intPart + fracPart;
  const dotPos = intPart.length + exp;
  if (dotPos <= 0) {
    return `${sign}0.${'0'.repeat(-dotPos)}${digits}`;
  }
  if (dotPos >= digits.length) {
    return `${sign}${digits}${'0'.repeat(dotPos - digits.length)}`;
  }
  return `${sign}${digits.slice(0, dotPos)}.${digits.slice(dotPos)}`;
}

/** 有限 JS Number -> 无科学计数法的十进制串 */
function formatNumberDecimal(num) {
  if (Object.is(num, -0) || num === 0) return '0';
  const s = String(num);
  if (s.includes('e') || s.includes('E')) {
    const expanded = expandScientificDecimal(s);
    if (expanded !== null) return expanded;
  }
  return s;
}

/**
 * 有限 JS Number -> parseDecimalExact 精确对象。
 * 供未携带 onsetExact / durationExact 的手工打标事件转换为统一精确表示。
 */
export function numberToDecimalExact(num) {
  if (typeof num !== 'number' || !Number.isFinite(num)) return null;
  if (Object.is(num, -0) || num === 0) return ZERO_DECIMAL;
  const decStr = formatNumberDecimal(num);
  const parsed = parseDecimalExact(decStr);
  if (!parsed || !Number.isFinite(parsed.seconds)) return null;
  return Object.freeze(parsed);
}

/**
 * 解析单个十进制字段文本。默认走 parseDecimalExact（含科学计数法纯字符串无损展开）；
 * 也支持通过 decimalParser 注入替代解析器（用于阴性对照测试验证精度守卫有效）。
 */
function parseDecimalField(raw, decimalParser) {
  const trimmed = String(raw ?? '').trim();
  if (trimmed.length === 0) return null;
  let parsed;
  if (decimalParser === parseDecimalExact) {
    if (trimmed.includes('e') || trimmed.includes('E')) {
      const expanded = expandScientificDecimal(trimmed);
      if (expanded === null) return null;
      parsed = parseDecimalExact(expanded);
    } else {
      parsed = parseDecimalExact(trimmed);
    }
  } else {
    parsed = decimalParser(trimmed);
  }
  if (
    !parsed ||
    typeof parsed !== 'object' ||
    typeof parsed.numerator !== 'bigint' ||
    typeof parsed.denominator !== 'bigint' ||
    parsed.denominator <= 0n ||
    !Number.isFinite(parsed.seconds)
  ) {
    return null;
  }
  return Object.freeze({
    numerator: parsed.numerator,
    denominator: parsed.denominator,
    seconds: parsed.seconds,
  });
}

/** 取事件的精确 onset（优先 onsetExact，否则从 onsetS 数值转换） */
export function exactOnsetOf(ev) {
  if (!ev || typeof ev !== 'object') return null;
  if (ev.onsetExact) {
    const d = ev.onsetExact;
    if (typeof d.numerator === 'bigint' && typeof d.denominator === 'bigint' && d.denominator > 0n && Number.isFinite(d.seconds)) {
      return d;
    }
    return null;
  }
  return numberToDecimalExact(ev.onsetS);
}

/** 取事件的精确 duration（优先 durationExact；缺失或 null/undefined 视为 0） */
export function exactDurationOf(ev) {
  if (!ev || typeof ev !== 'object') return null;
  if (ev.durationExact) {
    const d = ev.durationExact;
    if (typeof d.numerator === 'bigint' && typeof d.denominator === 'bigint' && d.denominator > 0n && Number.isFinite(d.seconds)) {
      return d;
    }
    return null;
  }
  if (ev.durationS === null || ev.durationS === undefined) return ZERO_DECIMAL;
  return numberToDecimalExact(ev.durationS);
}

/** 两条事件是否在精确十进制语义下完全相同（onset、duration、label 均全等） */
export function eventsAreEqual(a, b) {
  const oa = exactOnsetOf(a);
  const ob = exactOnsetOf(b);
  const da = exactDurationOf(a);
  const db = exactDurationOf(b);
  if (!oa || !ob || !da || !db) return false;
  return decimalEqual(oa, ob) && decimalEqual(da, db) && String(a.label ?? '') === String(b.label ?? '');
}

/** 事件精确去重键（与 eventsAreEqual 数学等价） */
function eventExactKey(ev) {
  const o = exactOnsetOf(ev);
  const d = exactDurationOf(ev);
  if (!o || !d) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, '事件缺少合法的 onset 或 duration');
  }
  return JSON.stringify([formatDecimalExact(o), formatDecimalExact(d), String(ev.label ?? '')]);
}

/** 按优先级列表在规范化表头中查找首个匹配的列索引；找不到返回 -1 */
function findColumnIndex(headers, aliases) {
  for (const alias of aliases) {
    const idx = headers.indexOf(alias);
    if (idx !== -1) return idx;
  }
  return -1;
}

/**
 * 将事件列表序列化为三列 TSV（onset_s / duration_s / label，制表符分隔，LF 换行）。
 * 点事件（durationS 缺失或为 0）的 duration_s 写出 "0"；带 onsetExact / durationExact 的事件
 * 按精确十进制原样写出，不截断精度。标签中禁止包含制表符或换行符（会破坏 TSV 结构）。
 */
export function serializeEventsTsv(events) {
  if (!Array.isArray(events)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, 'serializeEventsTsv 需要事件数组');
  }
  const rows = [['onset_s', 'duration_s', 'label']];
  for (let i = 0; i < events.length; i += 1) {
    const ev = events[i];
    if (!ev || typeof ev !== 'object') {
      throw new EdfError(ERROR_CODES.BAD_INPUT, `第 ${i + 1} 条事件不是对象`);
    }
    const onset = exactOnsetOf(ev);
    if (!onset || onset.numerator < 0n) {
      throw new EdfError(ERROR_CODES.BAD_INPUT, `第 ${i + 1} 条事件的 onset 非法或为负数`);
    }
    const duration = exactDurationOf(ev);
    if (!duration || duration.numerator < 0n) {
      throw new EdfError(ERROR_CODES.BAD_INPUT, `第 ${i + 1} 条事件的 duration 非法或为负数`);
    }
    const label = ev.label === null || ev.label === undefined ? '' : String(ev.label);
    if (/[\t\r\n]/.test(label)) {
      throw new EdfError(ERROR_CODES.BAD_INPUT, `第 ${i + 1} 条事件的标签包含制表符或换行符，无法写入 TSV`);
    }
    rows.push([formatDecimalExact(onset), formatDecimalExact(duration), label]);
  }
  return rows.map((r) => r.join('\t')).join('\n');
}

/**
 * 解析事件 TSV 文本（支持本工具导出的格式与 BIDS events.tsv 变体）。
 *
 * @param {string} text TSV 文本内容（允许 UTF-8 BOM、\r\n 或 \n 行尾）
 * @param {object} [opts]
 * @param {number|null} [opts.durationS=null] 可选记录时长（秒），传入时同步统计超出范围的事件数
 * @param {Function} [opts.decimalParser=parseDecimalExact] 十进制解析函数（默认使用精确解析）
 * @returns {{ events: ReadonlyArray<object>, columns: object, headerLine: number, outOfRangeCount: number }}
 */
export function parseEventsTsv(text, opts = {}) {
  const { durationS = null, decimalParser = parseDecimalExact } = opts;
  if (typeof text !== 'string') {
    throw new EventsParseError(EVENTS_PARSE_ERROR_CODES.EMPTY_INPUT, 1, '第 1 行：TSV 内容必须为字符串');
  }
  // 剥离 Windows / Excel 常见的 UTF-8 BOM
  const cleaned = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  const rawLines = cleaned.split(/\r\n|\n|\r/);

  // 定位首个非空行作为表头（行号保持 1-based 原始物理行号）
  let headerIdx = -1;
  for (let i = 0; i < rawLines.length; i += 1) {
    if (rawLines[i].trim().length > 0) {
      headerIdx = i;
      break;
    }
  }
  if (headerIdx === -1) {
    throw new EventsParseError(EVENTS_PARSE_ERROR_CODES.EMPTY_INPUT, 1, '第 1 行：TSV 内容为空');
  }

  const headerLine = headerIdx + 1;
  const headerCells = rawLines[headerIdx].split('\t').map((c) => c.trim().toLowerCase());
  const onsetIdx = findColumnIndex(headerCells, ONSET_COLUMN_ALIASES);
  if (onsetIdx === -1) {
    throw new EventsParseError(
      EVENTS_PARSE_ERROR_CODES.MISSING_ONSET_COLUMN,
      headerLine,
      `第 ${headerLine} 行：表头缺少必填的 onset 列（请确认使用制表符分隔）`,
    );
  }
  const durationIdx = findColumnIndex(headerCells, DURATION_COLUMN_ALIASES);
  const labelIdx = findColumnIndex(headerCells, LABEL_COLUMN_ALIASES);

  const events = [];
  for (let i = headerIdx + 1; i < rawLines.length; i += 1) {
    const rawLine = rawLines[i];
    const lineNo = i + 1;
    if (rawLine.trim().length === 0) continue; // 跳过空行与文件尾换行

    const cells = rawLine.split('\t');
    const rawOnset = onsetIdx < cells.length ? cells[onsetIdx].trim() : '';
    if (rawOnset.length === 0) {
      throw new EventsParseError(
        EVENTS_PARSE_ERROR_CODES.INVALID_ONSET,
        lineNo,
        `第 ${lineNo} 行：onset 列为空`,
        rawOnset,
      );
    }
    const onsetExact = parseDecimalField(rawOnset, decimalParser);
    if (!onsetExact) {
      throw new EventsParseError(
        EVENTS_PARSE_ERROR_CODES.INVALID_ONSET,
        lineNo,
        `第 ${lineNo} 行：onset 不是有效数字（${rawOnset}）`,
        rawOnset,
      );
    }
    if (onsetExact.numerator < 0n) {
      throw new EventsParseError(
        EVENTS_PARSE_ERROR_CODES.NEGATIVE_ONSET,
        lineNo,
        `第 ${lineNo} 行：onset 不能为负数（${rawOnset}）`,
        rawOnset,
      );
    }

    // duration：缺列、空串或 BIDS 哨兵 "n/a" 统一按 0 处理；其余值必须是非负合法数字
    let durationExact = ZERO_DECIMAL;
    if (durationIdx !== -1 && durationIdx < cells.length) {
      const rawDur = cells[durationIdx].trim();
      if (rawDur.length > 0 && rawDur.toLowerCase() !== 'n/a') {
        const parsedDur = parseDecimalField(rawDur, decimalParser);
        if (!parsedDur) {
          throw new EventsParseError(
            EVENTS_PARSE_ERROR_CODES.INVALID_DURATION,
            lineNo,
            `第 ${lineNo} 行：duration 不是有效数字（${rawDur}）`,
            rawDur,
          );
        }
        if (parsedDur.numerator < 0n) {
          throw new EventsParseError(
            EVENTS_PARSE_ERROR_CODES.NEGATIVE_DURATION,
            lineNo,
            `第 ${lineNo} 行：duration 不能为负数（${rawDur}）`,
            rawDur,
          );
        }
        durationExact = parsedDur;
      }
    }

    // label：缺列或列数不足按空串；保留原始空格与特殊字符不做 trim，保证往返无损
    const label = labelIdx !== -1 && labelIdx < cells.length ? cells[labelIdx] : '';

    events.push(Object.freeze({
      onsetS: onsetExact.seconds,
      durationS: durationExact.seconds,
      label,
      onsetExact,
      durationExact,
    }));
  }

  const outOfRangeCount = countOutOfRangeEvents(events, durationS);

  return deepFreeze({
    events,
    columns: {
      onset: headerCells[onsetIdx],
      duration: durationIdx !== -1 ? headerCells[durationIdx] : null,
      label: labelIdx !== -1 ? headerCells[labelIdx] : null,
    },
    headerLine,
    outOfRangeCount,
  });
}

/**
 * 统计 onset 严格大于记录时长 durationS 的事件条数。
 * 边界说明：恰好等于 durationS 不算超出；durationS 非正或未提供时返回 0。
 */
export function countOutOfRangeEvents(events, durationS) {
  if (!Array.isArray(events) || typeof durationS !== 'number' || !Number.isFinite(durationS) || durationS <= 0) {
    return 0;
  }
  const limitExact = numberToDecimalExact(durationS);
  if (!limitExact) return 0;
  let count = 0;
  for (const ev of events) {
    const onset = exactOnsetOf(ev);
    if (onset && decimalCompare(onset, limitExact) > 0) {
      count += 1;
    }
  }
  return count;
}

/** 按精确 onset 升序稳定排序（返回新数组，不改入参） */
function sortEventsByOnsetExact(events) {
  return events
    .map((ev, index) => ({ ev, index, onset: exactOnsetOf(ev) }))
    .sort((a, b) => {
      const cmp = decimalCompare(a.onset, b.onset);
      return cmp !== 0 ? cmp : a.index - b.index;
    })
    .map((item) => item.ev);
}

/**
 * 合并语义：保留全部已有事件，仅追加导入中与已有集合不完全相同的事件（基于精确
 * onset / duration / label 去重），结果按 onset 升序稳定排序。
 * 返回 { events, addedCount, skippedCount }。
 */
export function mergeEvents(existing, incoming) {
  if (!Array.isArray(existing) || !Array.isArray(incoming)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, 'mergeEvents 需要两个事件数组');
  }
  const seen = new Set();
  for (const ev of existing) {
    seen.add(eventExactKey(ev));
  }
  const added = [];
  let skippedCount = 0;
  for (const ev of incoming) {
    const key = eventExactKey(ev);
    if (seen.has(key)) {
      skippedCount += 1;
    } else {
      seen.add(key);
      added.push(ev);
    }
  }
  const combined = sortEventsByOnsetExact([...existing, ...added]);
  return {
    events: combined,
    addedCount: added.length,
    skippedCount,
  };
}

/**
 * 替换语义：丢弃原有事件，仅保留导入的事件并按精确 onset 升序稳定排序。
 */
export function replaceEvents(incoming) {
  if (!Array.isArray(incoming)) {
    throw new EdfError(ERROR_CODES.BAD_INPUT, 'replaceEvents 需要事件数组');
  }
  return sortEventsByOnsetExact(incoming);
}
