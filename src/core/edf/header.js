/**
 * EDF/EDF+/BDF 头解析纯函数。
 *
 * 布局（EDF 规范）：主头 256 字节 ASCII 定长字段——
 *   8 version | 80 patient | 80 recording | 8 startdate | 8 starttime |
 *   8 headerBytes | 44 reserved | 8 nrRecords | 8 recordDuration | 4 ns
 * 随后 ns 个信号子头，每个占 256 字节（头记录总长 = 256×(ns+1)，edfcore 同款
 * 算法），字段按"字段主序"（先全部信号的 label，再全部 transducer……）：
 *   16 label | 80 transducer | 8 unit | 8 physMin | 8 physMax |
 *   8 digMin | 8 digMax | 80 prefiltering | 8 samplesPerRecord | 32 reserved
 * 字段实际占用 184 字节/信号，剩余 72 字节/信号是尾部冗余（官方 Osas 语料与
 * edfcore 实现逐字节核对过）。
 *
 * 坑防御（判据跑前写死）：
 *   - physical_min == physical_max：缩放增益为 0，不得除零——缩放退化为常数 pmin；
 *   - physical_min > physical_max：极性反转是合法写法（负增益），照常缩放、不翻转；
 *   - 数据记录数 = -1：按 (文件大小 − 头长) / 记录字节数 反推；
 *   - BDF：首字节 0xFF + "BIOSEMI"，采样为 3 字节 Int24；注释通道 label 在 BDF+
 *     里按规范是 "BDF Annotations"（兼容个别写成 "EDF Annotations" 的文件）。
 *
 * 数字年份按 EDF+ 规范 2.1.3-2 的裁剪日规则展开：yy 00..84 -> 20yy，85..99 -> 19yy。
 */

import { ERROR_CODES, LIMITS, EdfError, deepFreeze } from './errors.js';

export const MAIN_HEADER_BYTES = 256;
/** 每信号子头区域的字节数（头记录总长 = MAIN_HEADER_BYTES + ns × 本值） */
export const SIGNAL_SUBHEADER_BYTES = 256;
/** 子头里九个字段实际占用的字节数（其余是尾部冗余） */
export const SIGNAL_FIELDS_BYTES = 184;

/** 主头字段偏移与长度 */
const FIELDS = Object.freeze({
  version: [0, 8],
  patient: [8, 80],
  recording: [88, 80],
  startDate: [168, 8],
  startTime: [176, 8],
  headerBytes: [184, 8],
  reserved: [192, 44],
  dataRecords: [236, 8],
  recordDuration: [244, 8],
  signals: [252, 4],
});

/**
 * 子头字段与长度。注意 EDF 的子头是"字段主序"不是"信号主序"：先全部信号的
 * label（16×ns），再全部 transducer（80×ns）……最后 reserved（32×ns）。
 * 每字段组内按信号序号排；组偏移 = 前面字段组的大小之和。
 */
const SIGNAL_FIELDS = Object.freeze([
  ['label', 16],
  ['transducer', 80],
  ['unit', 8],
  ['physicalMin', 8],
  ['physicalMax', 8],
  ['digitalMin', 8],
  ['digitalMax', 8],
  ['prefiltering', 80],
  ['samplesPerRecord', 8],
]);

const EDF_ANNOTATION_LABEL = 'EDF Annotations';
const BDF_ANNOTATION_LABEL = 'BDF Annotations';

/** ASCII（LATIN-1 足够：EDF 头只允许 32..126 可打印 ASCII）解码后去首尾空格 */
function asciiField(bytes, offset, length) {
  let text = '';
  for (let i = 0; i < length; i += 1) {
    text += String.fromCharCode(bytes[offset + i]);
  }
  return text.trim();
}

/** 定长数字字段 -> number；空串或非数字抛 bad-header（不猜，P48） */
function parseNumberField(text, fieldName) {
  if (text.length === 0) {
    throw new EdfError(ERROR_CODES.BAD_HEADER, `头字段 ${fieldName} 为空`, { field: fieldName });
  }
  const value = Number(text);
  if (!Number.isFinite(value)) {
    throw new EdfError(ERROR_CODES.BAD_HEADER, `头字段 ${fieldName} 不是数字："${text}"`, { field: fieldName, raw: text });
  }
  return value;
}

/**
 * 判定格式版本：BDF = 首字节 0xFF + ASCII "BIOSEMI"；EDF = version 字段 trim 后为 '0'。
 * 其余 -> unsupported-format。返回 { variant, versionRaw }。
 */
export function detectVariant(bytes) {
  if (bytes[0] === 0xff) {
    let magic = '';
    for (let i = 1; i < 8; i += 1) magic += String.fromCharCode(bytes[i]);
    if (magic.startsWith('BIOSEMI')) {
      return { variant: 'bdf', versionRaw: magic };
    }
    throw new EdfError(ERROR_CODES.UNSUPPORTED_FORMAT, `首字节 0xFF 但不是 BIOSEMI BDF 头："${magic}"`);
  }
  const versionRaw = asciiField(bytes, FIELDS.version[0], FIELDS.version[1]);
  if (versionRaw !== '0') {
    throw new EdfError(
      ERROR_CODES.UNSUPPORTED_FORMAT,
      `不支持的格式版本："${versionRaw}"（本层只认 EDF "0" 与 BDF "24BIT"）`,
    );
  }
  return { variant: 'edf', versionRaw };
}

/** EDF+ 标记：reserved 字段前缀 "EDF+C"/"EDF+D"（BDF+ 用 "BDF+C"/"BDF+D"） */
function parseReserved(reservedRaw, variant) {
  const prefixes = variant === 'bdf' ? ['BDF+C', 'BDF+D'] : ['EDF+C', 'EDF+D'];
  for (const prefix of prefixes) {
    if (reservedRaw.startsWith(prefix)) {
      return { plus: prefix.slice(-1), reservedRaw };
    }
  }
  return { plus: null, reservedRaw };
}

/**
 * 年份展开（EDF+ 规范裁剪日 1985）：00..84 -> 2000+yy；85..99 -> 1900+yy。
 * 超范围返回 null（调用方记 diagnostic，不硬失败——老文件日期字段常有脏值）。
 */
export function expandYear(yy) {
  if (!Number.isInteger(yy)) return null;
  if (yy >= 0 && yy <= 84) return 2000 + yy;
  if (yy >= 85 && yy <= 99) return 1900 + yy;
  return null;
}

/** startdate "dd.mm.yy" + starttime "hh.mm.ss" -> 结构化时间；脏字段记 diagnostic 不抛 */
export function parseStartDateTime(startDateRaw, startTimeRaw) {
  const diagnostics = [];
  const sd = startDateRaw.split('.');
  const st = startTimeRaw.split('.');
  const day = Number(sd[0]);
  const month = Number(sd[1]);
  const yy = Number(sd[2]);
  const hour = Number(st[0]);
  const minute = Number(st[1]);
  const second = Number(st[2]);
  const year = expandYear(yy);
  const valid = [day, month, yy, hour, minute, second].every(Number.isInteger)
    && year !== null
    && month >= 1 && month <= 12
    && day >= 1 && day <= 31
    && hour >= 0 && hour <= 23
    && minute >= 0 && minute <= 59
    && second >= 0 && second <= 59;
  if (!valid) {
    diagnostics.push({ code: 'bad-start-datetime', message: `开始时间字段无法解析："${startDateRaw}" "${startTimeRaw}"` });
  }
  const pad = (n) => String(n).padStart(2, '0');
  return {
    startDateRaw,
    startTimeRaw,
    year,
    month: valid ? month : null,
    day: valid ? day : null,
    hour: valid ? hour : null,
    minute: valid ? minute : null,
    second: valid ? second : null,
    /** 本地墙上钟时间字符串（不带时区；EDF 头本就不含时区信息） */
    startDateTimeIso: valid ? `${year}-${pad(month)}-${pad(day)}T${pad(hour)}:${pad(minute)}:${pad(second)}` : null,
    diagnostics,
  };
}

/**
 * 解析信号子头（subBytes 长度须为 ns*184）。产出规范信号对象数组：
 * label/unit 去空格；数值字段转 number；isAnnotation 按 label 判定
 * （EDF 全版本认 "EDF Annotations"；BDF+ 认 "BDF Annotations"，兼容误写 "EDF Annotations"）。
 */
export function parseSignalSubheaders(subBytes, ns, variant) {
  if (!(subBytes instanceof Uint8Array) || subBytes.length < ns * SIGNAL_FIELDS_BYTES) {
    throw new EdfError(
      ERROR_CODES.TOO_SHORT,
      `信号子头字段区不完整：需要 ${ns * SIGNAL_FIELDS_BYTES} 字节，实际 ${subBytes?.length ?? 0}`,
    );
  }
  // 字段组基址：组内偏移 = 基址 + 信号序号 × 字段宽
  const groupBase = new Map();
  let cursor = 0;
  for (const [name, width] of SIGNAL_FIELDS) {
    groupBase.set(name, cursor);
    cursor += width * ns;
  }
  const signals = [];
  for (let s = 0; s < ns; s += 1) {
    const get = (name) => {
      const width = SIGNAL_FIELDS.find(([n]) => n === name)[1];
      return asciiField(subBytes, groupBase.get(name) + s * width, width);
    };
    const label = get('label');
    const physicalMin = parseNumberField(get('physicalMin'), `signal[${s}].physicalMin`);
    const physicalMax = parseNumberField(get('physicalMax'), `signal[${s}].physicalMax`);
    const digitalMin = parseNumberField(get('digitalMin'), `signal[${s}].digitalMin`);
    const digitalMax = parseNumberField(get('digitalMax'), `signal[${s}].digitalMax`);
    const samplesPerRecordRaw = get('samplesPerRecord');
    const samplesPerRecord = Math.round(parseNumberField(samplesPerRecordRaw, `signal[${s}].samplesPerRecord`));
    if (samplesPerRecord <= 0) {
      throw new EdfError(
        ERROR_CODES.BAD_HEADER,
        `signal[${s}] "${label}" 每记录采样数必须为正数，实际 "${samplesPerRecordRaw}"`,
      );
    }
    const trimmedLabel = label.trim();
    const isAnnotation = trimmedLabel === EDF_ANNOTATION_LABEL
      || (variant === 'bdf' && trimmedLabel === BDF_ANNOTATION_LABEL);
    signals.push({
      index: s,
      label: trimmedLabel,
      transducer: get('transducer'),
      unit: get('unit'),
      physicalMin,
      physicalMax,
      digitalMin,
      digitalMax,
      prefiltering: get('prefiltering'),
      samplesPerRecord,
      isAnnotation,
      /** 缩放增益 0（常数通道）或数字区间退化时置 null，读侧按常数 pmin 处理 */
      scale: computeScale(physicalMin, physicalMax, digitalMin, digitalMax),
      /** 该信号块在每条数据记录里的字节长度 */
      recordByteLength: samplesPerRecord * (variant === 'bdf' ? 3 : 2),
    });
  }
  return signals;
}

/**
 * 缩放参数（坑防御在此一处收口）：physical = digital*gain + offset，
 * 其中 gain = (pmax-pmin)/(dmax-dmin)，offset = pmin - dmin*gain。
 * - pmax == pmin：增益 0，不得除零——缩放退化，scale = null，读侧输出常数 pmin；
 * - pmax < pmin：负增益（极性反转是合法写法），照常算；
 * - dmax <= dmin：规范禁止（digital maximum 必须大于 minimum），防御性按退化处理。
 */
export function computeScale(physicalMin, physicalMax, digitalMin, digitalMax) {
  if (physicalMax === physicalMin || digitalMax <= digitalMin) {
    return null;
  }
  const gain = (physicalMax - physicalMin) / (digitalMax - digitalMin);
  return deepFreeze({ gain, offset: physicalMin - digitalMin * gain });
}

/**
 * 主头两步走：先 parseMainHeader 拿到 ns，才能读出子头区域；再 parseSignalSubheaders
 * + assembleHeader 拼成完整规范头。parseHeader 是"两段字节都已在手"时的便捷入口。
 */
export function parseMainHeader(mainBytes, sourceByteLength) {
  if (!(mainBytes instanceof Uint8Array) || mainBytes.length < MAIN_HEADER_BYTES) {
    throw new EdfError(ERROR_CODES.TOO_SHORT, `文件不足主头 ${MAIN_HEADER_BYTES} 字节（实际 ${mainBytes?.length ?? 0}）`);
  }
  const { variant, versionRaw } = detectVariant(mainBytes);
  const get = (name) => {
    const [off, len] = FIELDS[name];
    return asciiField(mainBytes, off, len);
  };
  const { plus } = parseReserved(get('reserved'), variant);

  const nsRaw = get('signals');
  const ns = Math.round(parseNumberField(nsRaw, 'signals'));
  if (ns <= 0) {
    throw new EdfError(ERROR_CODES.BAD_SIGNAL_COUNT, `信号数必须为正数，实际 "${nsRaw}"`);
  }
  if (ns > LIMITS.MAX_SIGNALS) {
    throw new EdfError(ERROR_CODES.TOO_MANY_SIGNALS, `信号数 ${ns} 超过上限 ${LIMITS.MAX_SIGNALS}`);
  }

  // 头长：用"算出来的"256×(ns+1)（edfcore 同款约定），声明的值只用来对账
  const declaredHeaderBytes = Math.round(parseNumberField(get('headerBytes'), 'headerBytes'));
  const headerBytes = MAIN_HEADER_BYTES + ns * SIGNAL_SUBHEADER_BYTES;
  const diagnostics = [];
  if (declaredHeaderBytes !== headerBytes) {
    diagnostics.push({ code: 'header-bytes-mismatch', message: `头字节数声明 ${declaredHeaderBytes} 与 256*(ns+1)=${headerBytes} 不一致，按算出的值走` });
  }
  if (headerBytes > sourceByteLength) {
    throw new EdfError(ERROR_CODES.TOO_SHORT, `头声明的区域（${headerBytes} 字节）超出文件长度 ${sourceByteLength}`);
  }

  const declaredRecordCount = Math.round(parseNumberField(get('dataRecords'), 'dataRecords'));
  if (declaredRecordCount < -1) {
    throw new EdfError(ERROR_CODES.BAD_HEADER, `数据记录数非法："${declaredRecordCount}"（只允许 >=0 或 -1）`);
  }

  const recordDurationS = parseNumberField(get('recordDuration'), 'recordDuration');
  if (recordDurationS < 0) {
    throw new EdfError(ERROR_CODES.BAD_HEADER, `数据记录时长必须 >= 0，实际 "${recordDurationS}"`);
  }

  const time = parseStartDateTime(get('startDate'), get('startTime'));
  diagnostics.push(...time.diagnostics);

  return {
    variant,
    plus,
    versionRaw,
    ns,
    patient: get('patient'),
    recording: get('recording'),
    startDateRaw: get('startDate'),
    startTimeRaw: get('startTime'),
    startDateTimeIso: time.startDateTimeIso,
    reservedRaw: get('reserved'),
    declaredHeaderBytes,
    headerBytes,
    declaredRecordCount,
    recordDurationS,
    diagnostics,
  };
}

/** 主头 + 信号子头 -> 深冻结规范头 */
export function assembleHeader(main, signals) {
  const recordByteLength = signals.reduce((sum, sig) => sum + sig.recordByteLength, 0);
  if (recordByteLength <= 0) {
    throw new EdfError(ERROR_CODES.BAD_HEADER, `数据记录字节数为 0（信号采样数全为 0）`);
  }
  const header = {
    variant: main.variant,
    plus: main.plus,
    versionRaw: main.versionRaw,
    bytesPerSample: main.variant === 'bdf' ? 3 : 2,
    patient: main.patient,
    recording: main.recording,
    startDate: main.startDateRaw,
    startTime: main.startTimeRaw,
    startDateTimeIso: main.startDateTimeIso,
    reserved: main.reservedRaw,
    declaredHeaderBytes: main.declaredHeaderBytes,
    headerBytes: main.headerBytes,
    declaredRecordCount: main.declaredRecordCount,
    recordDurationS: main.recordDurationS,
    recordByteLength,
    signals,
    diagnostics: main.diagnostics,
  };
  return deepFreeze(header);
}

/** 解析主头（bytes 须为完整 256 字节）+ ns 个子头（subBytes）。产出深冻结规范头。 */
export function parseHeader(mainBytes, subBytes, sourceByteLength) {
  const main = parseMainHeader(mainBytes, sourceByteLength);
  const signals = parseSignalSubheaders(subBytes, main.ns, main.variant);
  return assembleHeader(main, signals);
}

/**
 * 数据记录数解析（坑：记录数 = -1 表示"写文件时还没合拢，头里没存"），
 * 按 (文件大小 − 头长) / 记录字节数 反推；声明数超出文件容量（截断文件）时
 * 收缩到容量并记 diagnostic——按字面读会越界。
 */
export function resolveRecordCount(header, sourceByteLength) {
  const capacity = Math.max(0, Math.floor((sourceByteLength - header.headerBytes) / header.recordByteLength));
  if (header.declaredRecordCount === -1) {
    return { recordCount: capacity, source: 'computed-from-file-size', diagnostics: [] };
  }
  if (header.declaredRecordCount > capacity) {
    return {
      recordCount: capacity,
      source: 'clamped-to-file-size',
      diagnostics: [{ code: 'truncated-data', message: `声明的记录数 ${header.declaredRecordCount} 超出文件容量（最多 ${capacity} 条），按容量收缩` }],
    };
  }
  return { recordCount: header.declaredRecordCount, source: 'header-field', diagnostics: [] };
}
