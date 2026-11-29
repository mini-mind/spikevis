/**
 * 文件类型路由纯函数（自动识别轮）：决定一个文件应该进哪个视图模式。
 *
 * 只做纯映射——不碰 DOM、不碰 worker、不做任何 IO；内容嗅探的执行在
 * src/nwb/sniff.js（worker 里 h5wasm 打开），嗅探结果以普通对象传回本模块映射。
 * 路由规则（任务书 2026-11-29）：
 *   扩展名 .nwb            -> data（数据打标视图）
 *   扩展名 .nir            -> editor（NIR 编辑器）
 *   扩展名 .json           -> editor（旧版 JSON 模型，只读）
 *   .h5 / .hdf5 / 未知扩展名 -> 内容嗅探：根级含 /units 或 /general 组按 NWB 走 data，
 *                             否则按 NIR 试 editor；两条都失败由调用方报"无法识别的文件类型"。
 */

/** 目标模式常量（与 App.vue 顶层 mode 的两个取值一致） */
export const ROUTE_EDITOR = 'editor';
export const ROUTE_DATA = 'data';
/** "扩展名定不了，需要内容嗅探"的中间裁决值（resolveTarget 在嗅探结果缺失时返回它） */
export const ROUTE_SNIFF = 'sniff';

/** 扩展名 -> 路由目标 映射表（显式映射，不做裸字符串比较，P01/P17） */
const EXTENSION_ROUTES = Object.freeze({
  nwb: ROUTE_DATA,
  nir: ROUTE_EDITOR,
  json: ROUTE_EDITOR,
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
 * 按扩展名路由。返回 'data' | 'editor' | 'sniff'。
 * .h5 / .hdf5 / 其他未知扩展名（含无扩展名）都返回 'sniff'，由调用方做内容嗅探。
 */
export function routeByExtension(fileName) {
  const ext = extensionOf(fileName);
  return EXTENSION_ROUTES[ext] ?? ROUTE_SNIFF;
}

/**
 * 嗅探结果 -> 目标模式。sniffResult 形如 { hdf5: boolean, isNwbLike: boolean }：
 * hdf5 = h5wasm 能否按 HDF5 打开；isNwbLike = 根级是否含 /units 或 /general 组。
 * 只有"是 HDF5 且带 NWB 标记组"才走 data；其余（缺字段、非 HDF5、无标记组）一律 editor，
 * 由 editor 侧读不开时统一报"无法识别的文件类型"。
 */
export function routeBySniff(sniffResult) {
  const isObj = sniffResult !== null && typeof sniffResult === 'object';
  const hdf5 = isObj && sniffResult.hdf5 === true;
  const isNwbLike = isObj && sniffResult.isNwbLike === true;
  return hdf5 && isNwbLike ? ROUTE_DATA : ROUTE_EDITOR;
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
