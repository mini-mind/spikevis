/**
 * 文件类型路由纯函数（自动识别轮；route 泛化轮改造）：决定一个文件应该进哪条视图线。
 *
 * 只做纯映射——不碰 DOM、不碰 worker、不做任何 IO；内容嗅探的执行在
 * src/core/nwb/sniff.js（worker 里 h5wasm 打开），嗅探结果以普通对象传回本模块映射。
 * 路由规则（任务书 2026-11-29）：
 *   扩展名 .nwb            -> nwb（NWB 数据打标视图）
 *   扩展名 .nir            -> editor（NIR 编辑器）
 *   扩展名 .json           -> editor（旧版 JSON 模型，只读）
 *   扩展名 .edf/.bdf/.rec  -> edf（EEG 波形浏览与标注视图；.rec 是 EDF 的传统扩展名）
 *   扩展名 .onnx           -> editor（ONNX 导入：转换成 NIR 文档后走编辑器既有管线）
 *   .h5 / .hdf5 / 未知扩展名 -> 内容嗅探：根级含 /units 或 /general 组按 NWB 走 nwb，
 *                             否则按 NIR 试 editor；两条都失败由调用方报"无法识别的文件类型"。
 *
 * 扩展方式（route 泛化轮定版）：新增一条数据线（如 EDF/ONNX）只动三处——
 *   1) 本文件 EXTENSION_ROUTES 加一行（嗅探类格式则在 routeBySniff 加对应判定）；
 *   2) 新页壳组件（src/components/<线名>/）；
 *   3) App.vue 的 ROUTE_CONFIGS 映射表加一个条目。
 * 不新增任何硬编码 route 分支。EDF 线（P4）已按此方式接入：EXTENSION_ROUTES 加
 * edf/bdf/rec 三行 + EegView 页壳 + ROUTE_CONFIGS 一条目；ONNX 导入（P4 交付物 B）
 * 走 editor 线：路由层只加扩展名行，转换产物经 App 的 editor openFile 分支进既有
 * 编辑器管线（不新增 route 值、不新增页壳）。
 */

/** 目标 route 常量（与 App.vue 顶层 route 的取值一致；一条数据线一个值） */
export const ROUTE_EDITOR = 'editor';
export const ROUTE_NWB = 'nwb';
/** EDF 数据线（P4 接入）：EEG 波形浏览与标注视图 */
export const ROUTE_EDF = 'edf';
/** 主页（Q3）：应用入口页，四张格式卡片 + 样例；不是文件路由目标（EXTENSION_ROUTES 不含它） */
export const ROUTE_HOME = 'home';
/** "扩展名定不了，需要内容嗅探"的中间裁决值（resolveTarget 在嗅探结果缺失时返回它） */
export const ROUTE_SNIFF = 'sniff';

/** 扩展名 -> 路由目标 映射表（显式映射，不做裸字符串比较，P01/P17） */
const EXTENSION_ROUTES = Object.freeze({
  nwb: ROUTE_NWB,
  nir: ROUTE_EDITOR,
  json: ROUTE_EDITOR,
  edf: ROUTE_EDF,
  bdf: ROUTE_EDF,
  rec: ROUTE_EDF, // EDF 的传统扩展名（官方校准文件用）
  onnx: ROUTE_EDITOR, // ONNX 导入：转换成 NIR 文档后走编辑器既有管线（P4 交付物 B）
});

/**
 * 取文件名的小写扩展名（不含点）。无点、裸点、以点结尾时返回空串。
 * 目录分隔符后的最后一段才算（防 "dir.nwb/name" 这类路径误判）。
 */
export function extensionOf(fileName) {
  if (typeof fileName !== 'string' || fileName.length === 0) return '';
  const base = fileName.split(/[\\/]/).pop() || '';
  const dot = base.lastIndexOf('.');
  if (dot <= 0 || dot === base.length - 1) return '';
  return base.slice(dot + 1).toLowerCase();
}

/**
 * 按扩展名路由。返回 route 常量（'nwb' | 'editor' | 'edf'）或 'sniff'。
 * .h5 / .hdf5 / 其他未知扩展名（含无扩展名、以及尚未接入的 onnx 之外的类型）都返回
 * 'sniff'，由调用方做内容嗅探。
 */
export function routeByExtension(fileName) {
  const ext = extensionOf(fileName);
  return EXTENSION_ROUTES[ext] ?? ROUTE_SNIFF;
}

/**
 * 嗅探结果 -> 目标 route。sniffResult 形如 { hdf5: boolean, isNwbLike: boolean }：
 * hdf5 = h5wasm 能否按 HDF5 打开；isNwbLike = 根级是否含 /units 或 /general 组。
 * 只有"是 HDF5 且带 NWB 标记组"才走 nwb；其余（缺字段、非 HDF5、无标记组）一律 editor，
 * 由 editor 侧读不开时统一报"无法识别的文件类型"。
 */
export function routeBySniff(sniffResult) {
  const isObj = sniffResult !== null && typeof sniffResult === 'object';
  const hdf5 = isObj && sniffResult.hdf5 === true;
  const isNwbLike = isObj && sniffResult.isNwbLike === true;
  return hdf5 && isNwbLike ? ROUTE_NWB : ROUTE_EDITOR;
}

/**
 * 组合裁决：扩展名能定就直接定；定不了（'sniff'）看嗅探结果——
 * 还没嗅探（null/undefined）返回 { target: 'sniff', bySniff: true } 提示上层先去嗅探；
 * 已有结果返回 { target: routeBySniff(...), bySniff: true }。
 * 返回 { target, bySniff }；bySniff = 该决定是否依赖内容嗅探（调用方据此决定
 * editor 读失败时报"解析失败"还是"无法识别的文件类型"）。
 */
export function resolveTarget(fileName, sniffResult = null) {
  const byExt = routeByExtension(fileName);
  if (byExt !== ROUTE_SNIFF) {
    return { target: byExt, bySniff: false };
  }
  if (sniffResult === null || sniffResult === undefined) {
    return { target: ROUTE_SNIFF, bySniff: true };
  }
  return { target: routeBySniff(sniffResult), bySniff: true };
}
