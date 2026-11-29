/**
 * EDF+/BDF+ 注释（TAL, Time-stamped Annotations List）解析。
 *
 * 注释通道的"样本"是 UTF-8 文本字节。TAL 结构（EDF+ 规范 2.2.2）：
 *   +onset(0x2B/0x2D 开头, ASCII 数字与小数点)
 *   [0x15 duration]        <- 0x15 = 21，可整体省略
 *   0x14 text 0x14 ...     <- 0x14 = 20；同一 onset/duration 可挂多条注释
 *   0x14 0x00              <- TAL 以 0x14+0x00 收尾；记录内未用空间填 0x00
 * 一条记录内可以有多条 TAL；TAL（含收尾）不允许跨记录。
 *
 * 时间保持（规范 2.2.4）：每条记录第一条注释通道的第一条注释文本为空，其 onset
 * 就是该记录的起点（相对文件 startdate/time 的秒数）；第一条记录的首 TAL 必为
 * '+0.X'。EDF+D（不连续）与 EDF+C（连续）都按此规则；EDF+D 的时间轴重建依据
 * 就是这些空文本时间戳。
 *
 * onset/duration 一律按十进制定点精确解析（分子/分母 BigInt + 就近 f64 秒值），
 * 不做浮点累计——避免 0.1 类小数累出误差。控制字节外的文本按 UTF-8 解码。
 */

import { deepFreeze } from './errors.js';

const DURATION_MARK = 0x15;
const TEXT_MARK = 0x14;
const PADDING = 0x00;

/**
 * 十进制定点精确解析："+12.345" -> { numerator: 12345n, denominator: 1000n, seconds: 12.345 }。
 * seconds = Number(numerator) / Number(denominator)（一次 f64 除法，误差 <= 1 ulp）。
 * 空串/无数字/多小数点等畸形返回 null（调用方按畸形 TAL 处理，不猜）。
 */
export function parseDecimalExact(text) {
  if (text.length === 0) return null;
  let sign = 1n;
  let body = text;
  if (body[0] === '+') {
    body = body.slice(1);
  } else if (body[0] === '-') {
    sign = -1n;
    body = body.slice(1);
  }
  const dotAt = body.indexOf('.');
  let intPart;
  let fracPart;
  if (dotAt === -1) {
    intPart = body;
    fracPart = '';
  } else {
    intPart = body.slice(0, dotAt);
    fracPart = body.slice(dotAt + 1);
  }
  if (intPart.length === 0 && fracPart.length === 0) return null;
  if (!/^\d*$/.test(intPart) || !/^\d*$/.test(fracPart)) return null;
  const digits = (intPart.length > 0 ? intPart : '0') + fracPart;
  const numerator = sign * BigInt(digits);
  const denominator = 10n ** BigInt(fracPart.length);
  return {
    numerator,
    denominator,
    seconds: Number(numerator) / Number(denominator),
  };
}

/**
 * 解析一条记录内一个注释通道块的 TAL 序列。
 * 返回 { events, malformed }：events = [{ onset, duration, text }]（onset/duration
 * 为 parseDecimalExact 的精确值对象；duration 为 null 表示 TAL 未带时长）；
 * malformed = 遇到结构破坏时已解析的部分结果 + 次数（防御性：真实文件可能写得
 * 不规范，Polyman 式宽容——能解析多少收多少，不抛）。
 */
export function parseTalBlock(bytes) {
  const events = [];
  let malformed = 0;
  let i = 0;
  const len = bytes.length;
  while (i < len) {
    // 未用空间 0 填充：跳过（规范允许记录内任意尾部填充；防御性也容忍块首填充）
    if (bytes[i] === PADDING) {
      i += 1;
      continue;
    }
    // TAL 必须以 onset 开头（'+'/'-'），否则按畸形收尾
    if (bytes[i] !== 0x2b && bytes[i] !== 0x2d) {
      malformed += 1;
      break;
    }
    // onset：'+-0-9.' 字符串
    const onsetStart = i;
    while (i < len && bytes[i] !== DURATION_MARK && bytes[i] !== TEXT_MARK && bytes[i] !== PADDING) {
      i += 1;
    }
    const onset = parseDecimalExact(latin1(bytes, onsetStart, i));
    if (!onset) {
      malformed += 1;
      break;
    }
    // duration：可选
    let duration = null;
    if (i < len && bytes[i] === DURATION_MARK) {
      const durStart = i + 1;
      let j = durStart;
      while (j < len && bytes[j] !== TEXT_MARK && bytes[j] !== PADDING) j += 1;
      duration = parseDecimalExact(latin1(bytes, durStart, j));
      i = j;
      if (!duration) {
        malformed += 1;
        break;
      }
    }
    // 注释列表。分隔符是共享的：+onset[0x15 dur] 0x14 textA 0x14 textB 0x14 0x00
    // ——首条注释以 0x14 打头；其后每条注释的"开头 0x14"就是上一条的"收尾 0x14"，
    //   文本直接紧跟（官方 Osas 语料逐字节核对过此布局）。文本允许为空（时间保持注释）。
    let first = true;
    for (;;) {
      if (first) {
        if (i >= len || bytes[i] !== TEXT_MARK) {
          malformed += 1; // 时间戳后没等到 0x14：结构破坏，就此收手
          return deepFreeze({ events, malformed });
        }
        i += 1;
        first = false;
      } else {
        // 上一条注释的收尾 0x14 已消费。0x00 = 本 TAL 正常结束；
        // '+'/'-' = 个别写者省了 0x00 就直接跟新 TAL（宽容，回外层）；
        // 其余 = 同一 onset/duration 的下一条注释，文本直接开始。
        if (i >= len) break;
        if (bytes[i] === PADDING) {
          i += 1;
          break;
        }
        if (bytes[i] === 0x2b || bytes[i] === 0x2d) break;
      }
      const textStart = i;
      while (i < len && bytes[i] !== TEXT_MARK && bytes[i] !== PADDING) {
        i += 1;
      }
      const text = decodeUtf8(bytes, textStart, i);
      events.push({ onset, duration, text });
      if (i < len && bytes[i] === TEXT_MARK) {
        i += 1; // 收尾 0x14（也是下一条注释的开头标记，消费后进下一轮判定）
        continue;
      }
      // 文本扫描停在 0x00 或块尾：收尾标记缺失，按畸形记账并结束本 TAL
      malformed += 1;
      if (i < len && bytes[i] === PADDING) i += 1;
      break;
    }
  }
  return deepFreeze({ events, malformed });
}

/** 该块内时间保持注释（记录起点）：规范上第一条注释文本为空、其 onset 即记录起点 */
export function recordStartOnset(talResult) {
  const first = talResult.events[0];
  if (first && first.text.length === 0) {
    return first.onset;
  }
  return null;
}

/**
 * 精确有理数减法 a − b：分子分母全程 BigInt，最后只做一次 f64 除法。
 * 用于 onset 重定基（rebase）——逐事件做浮点减法会差 1 ulp（如 1.00000001 − 0.25），
 * 先精确相减再取 f64 则与"正确入舍的十进制值"逐位一致。
 */
export function exactSubSeconds(a, b) {
  const numerator = a.numerator * b.denominator - b.numerator * a.denominator;
  const denominator = a.denominator * b.denominator;
  return {
    numerator,
    denominator,
    seconds: Number(numerator) / Number(denominator),
  };
}

function latin1(bytes, start, end) {
  let text = '';
  for (let i = start; i < end; i += 1) {
    text += String.fromCharCode(bytes[i]);
  }
  return text.trim();
}

/** 注释文本按 UTF-8 解码（规范 2.2.3）；node 与浏览器都有全局 TextDecoder */
function decodeUtf8(bytes, start, end) {
  return new TextDecoder('utf-8').decode(bytes.subarray(start, end));
}
