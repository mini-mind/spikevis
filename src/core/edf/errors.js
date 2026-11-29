/**
 * EDF/EDF+/BDF 解析层错误类型与错误码（零依赖）。
 *
 * 错误码是稳定字符串常量（对齐 NwbOpenError/NwbWorkerError 模式）：
 * 核心层只抛 {code, message, detail}，不碰 DOM/i18n；UI 层按 i18n key 翻译。
 */

/** 错误码集合（open 阶段与读阶段共用一套，语义见各抛出点注释） */
export const ERROR_CODES = Object.freeze({
  /** 文件比主头 256 字节还短，或比头声明的字节数还短 */
  TOO_SHORT: 'too-short',
  /** 头字段缺失/非数字/字段间自相矛盾 */
  BAD_HEADER: 'bad-header',
  /** 信号数 <= 0 */
  BAD_SIGNAL_COUNT: 'bad-signal-count',
  /** 版本字段既不是 EDF 的 '0' 也不是 BDF 的 0xFF+'BIOSEMI' */
  UNSUPPORTED_FORMAT: 'unsupported-format',
  /** 文件超过上限守卫（1 GiB） */
  TOO_LARGE: 'too-large',
  /** 信号数超过上限守卫（512） */
  TOO_MANY_SIGNALS: 'too-many-signals',
  /** 字节读取越界（source 层） */
  OUT_OF_RANGE: 'out-of-range',
  /** 请求窗口字节量超过单窗上限守卫 */
  WINDOW_TOO_LARGE: 'window-too-large',
  /** 入参形状不对（open 既没拿到 Blob 也没拿到 source 等） */
  BAD_INPUT: 'bad-input',
  /** 会话已关闭后继续使用 */
  CLOSED: 'closed',
  /** worker 内部故障（含未知 op、非法包） */
  WORKER_INTERNAL: 'worker-internal',
});

/** 上限守卫常量（与 NwbView 的 500MB/2000 单元守卫同一风格） */
export const LIMITS = Object.freeze({
  /** 文件总字节上限：1 GiB */
  MAX_FILE_BYTES: 1073741824,
  /** 信号条数上限（含注释通道） */
  MAX_SIGNALS: 512,
  /** 单次 readWindow 允许的原始字节上限（约 256 MiB，够几十分钟 PSG 窗口） */
  MAX_WINDOW_BYTES: 268435456,
  /** 注释全扫描时分块读取的目标字节量（只取注释通道所在字节，内存有界） */
  ANNOTATION_CHUNK_BYTES: 8388608,
});

/** 核心层错误：code ∈ ERROR_CODES */
export class EdfError extends Error {
  constructor(code, message, detail) {
    super(message);
    this.name = 'EdfError';
    this.code = code;
    this.detail = detail;
  }
}

/** 任意异常归一成 { code, message }：EdfError 原样透传，其余归 worker-internal */
export function normalizeEdfError(err) {
  if (err instanceof EdfError) {
    return { code: err.code, message: err.message };
  }
  return { code: ERROR_CODES.WORKER_INTERNAL, message: err?.message ?? String(err) };
}

/** 深冻结：头对象与元数据快照按 nir 纯函数层惯例不可变（TypedArray 不可冻结，按约定只读跳过） */
export function deepFreeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value) && !ArrayBuffer.isView(value)) {
    Object.freeze(value);
    for (const key of Object.keys(value)) {
      deepFreeze(value[key]);
    }
  }
  return value;
}
