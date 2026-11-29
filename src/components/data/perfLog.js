/**
 * 正式打点收集器（B5 起；预注册 §3.2 的 performance.now 内置打点）。
 *
 * 打点位置写死（预注册 §3 第 2 条，位置不得移动）：
 *   listMs          文件确认 -> units 列表渲染完成（阈值 A1，DataView 埋点）
 *   firstFrameMs    raster 请求 -> 首帧上屏回调（阈值 B1/B1b，RasterView 埋点）
 *   windowRedrawMs  时间窗松手 -> 重绘完成（阈值 B2，RasterView 埋点）
 *   selectMs        点击选中 -> 高亮同步完成回调（阈值 C1，DataView 埋点）
 *   labelMs         打标 -> 四处同步完成回调（阈值 C2，DataView 埋点）
 *   rasterRedraws   drawRaster 调用计数（滚动零重绘证据：滚动不增）
 *   windowPoints / oversampleStride   当前窗口点数与抽稀步长（显示口径，非判据）
 *
 * C1/C2 终点口径：操作提交后 nextTick（Vue flush：列表色点/侧栏/状态条 DOM 更新 +
 * RasterView watch 整幅重绘完成）再双 rAF（≈上屏），与 listMs/firstFrameMs 同口径。
 *
 * B5 撤展示层：临时调试条已删、console 三路暴露已删（预注册判据采数不靠 console）。
 * 本模块只做两件事：标量快照（window.__svPerf，冒烟/采数驱动可读）与原始事件流
 * （window.__svPerfEvents，每条 {t, key, value}，t 为 performance.now 原始值，
 * 由 B5 采数驱动逐轮落 JSON——预注册 §5.4"计时原始 JSON"）。
 * E1（导出点击 -> zip 落盘）打点在浏览器下载管线，由采数驱动经 CDP
 * downloadProgress 回调计时，不在页面内打点。
 */

/** 标量快照：同一键只保留最新读数（滚动零重绘断言等冒烟用途沿用） */
export const svPerf = {
  listMs: null,
  firstFrameMs: null,
  windowRedrawMs: null,
  selectMs: null,
  labelMs: null,
  rasterRedraws: 0,
  oversampleStride: 0,
  windowPoints: 0,
  fileName: null,
  units: null,
  spikes: null,
};

/** 原始事件流：每次 reportPerf 追加一条，采数驱动每轮读走后 resetPerfLog 清空 */
const perfEvents = [];

/**
 * 记一条读数：写标量快照 + 追加原始事件（含打点完成时刻的 performance.now 原始值）。
 * 注意：正式采数路径不在本函数里做任何展示（无 console、无 UI）。
 */
export function reportPerf(key, value) {
  svPerf[key] = value;
  perfEvents.push({ t: performance.now(), key, value });
}

/** 每轮冷态开始时由采数驱动调用：清事件流与标量（计数器一并归零） */
export function resetPerfLog() {
  for (const k of Object.keys(svPerf)) {
    svPerf[k] = typeof svPerf[k] === 'number' ? 0 : null;
  }
  perfEvents.length = 0;
}

// 采数/冒烟驱动经 window 句柄读取（机读接口，不是用户可见展示）
if (typeof window !== 'undefined') {
  window.__svPerf = svPerf;
  window.__svPerfEvents = perfEvents;
  window.__svPerfReset = resetPerfLog;
}
