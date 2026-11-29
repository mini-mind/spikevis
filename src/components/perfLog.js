/**
 * 数据线性能打点收集器（两线合一：原 src/components/{nwb,eeg}/perfLog.js 双拷贝合并）。
 *
 * 两线的打点键集合不同、语义各自独立，合并为一个工厂 createPerfLog(line, initial)，
 * 每条数据线一个单例实例（nwbPerfLog / edfPerfLog）。window 机读句柄按线分槽
 * （__svPerf.nwb / __svPerf.edf）：双拷贝时代两线写同名顶层键 __svPerf 互相覆盖，
 * 同页采数会串线；合并后按线分槽，两线读数互不可见。
 *
 * 打点位置写死，位置不得移动；终点口径两线一致：
 * nextTick/DOM 更新后双 rAF ≈ 上屏。
 *
 * NWB 线（nwbPerfLog；预注册 §3.2 的 performance.now 内置打点）：
 *   listMs          文件确认 -> units 列表渲染完成（阈值 A1，NwbView 埋点）
 *   firstFrameMs    raster 请求 -> 首帧上屏回调（阈值 B1/B1b，RasterView 埋点）
 *   windowRedrawMs  时间窗松手 -> 重绘完成（阈值 B2，RasterView 埋点）
 *   selectMs        点击选中 -> 高亮同步完成回调（阈值 C1，NwbView 埋点）
 *   labelMs         打标 -> 四处同步完成回调（阈值 C2，NwbView 埋点）
 *   rasterRedraws   drawRaster 调用计数（滚动零重绘证据：滚动不增）
 *   windowPoints / oversampleStride   当前窗口点数与抽稀步长（显示口径，非判据）
 *
 * EDF 线（edfPerfLog；P4 任务书）：
 *   openMs          文件确认 -> session 打开 + meta 就绪 + 首窗请求发出（EegView 埋点）
 *   firstFrameMs    首个 readWindow 请求发出 -> 首帧波形上屏回调（WaveView 埋点）
 *   windowSwitchMs  时间窗变化请求 -> 该窗数据重绘完成回调（WaveView 埋点，首帧不计）
 *   eventMs         插入/删除事件 -> 事件轨重绘 + 事件面板刷新完成回调（EegView 埋点）
 *   channels        数据信号条数（显示口径，非判据）
 *   windowPoints    当前窗口总采样点数（显示口径）
 *   decimStride     当前像素列平均聚合倍数（显示口径；1 = 未抽稀）
 *
 * 两线共有的 fileName 记当前文件名。
 *
 * 正式采数路径不做任何展示（无 console、无 UI；B5 撤展示层的决定沿用）：
 * 本模块只做两件事——标量快照（window.__svPerf.<line>，冒烟/采数驱动可读）与
 * 原始事件流（window.__svPerfEvents.<line>，每条 {t, key, value}，t 为
 * performance.now 原始值，由采数驱动逐轮落 JSON）。
 * E1（导出点击 -> zip/TSV 落盘）打点在浏览器下载管线，由采数驱动经 CDP
 * downloadProgress 回调计时，不在页面内打点。
 */

/**
 * 建一条线的打点收集器：标量快照 + 原始事件流 + window 机读句柄（按线分槽）。
 * line = 数据线名（'nwb' | 'edf'）；initial = 该线标量键的初始值表（数字键
 * reset 时归零、其余置 null，与双拷贝时代行为一致）。
 */
function createPerfLog(line, initial) {
  /** 标量快照：同一键只保留最新读数 */
  const svPerf = { ...initial };

  /** 原始事件流：每次 reportPerf 追加一条 */
  const perfEvents = [];

  /**
   * 记一条读数：写标量快照 + 追加原始事件（含打点完成时刻的 performance.now 原始值）。
   * 注意：正式采数路径不在本函数里做任何展示。
   */
  function reportPerf(key, value) {
    svPerf[key] = value;
    perfEvents.push({ t: performance.now(), key, value });
  }

  /** 每轮冷态开始时由采数驱动调用：清事件流与标量（数字键归零，其余置 null） */
  function resetPerfLog() {
    for (const k of Object.keys(svPerf)) {
      svPerf[k] = typeof svPerf[k] === 'number' ? 0 : null;
    }
    perfEvents.length = 0;
  }

  // 采数/冒烟驱动经 window 句柄读取（机读接口，不是用户可见展示）；
  // 句柄按线分槽（__svPerf.nwb / __svPerf.edf），修掉双拷贝时代同名顶层键互相覆盖的问题
  if (typeof window !== 'undefined') {
    window.__svPerf = window.__svPerf || {};
    window.__svPerf[line] = svPerf;
    window.__svPerfEvents = window.__svPerfEvents || {};
    window.__svPerfEvents[line] = perfEvents;
    window.__svPerfReset = window.__svPerfReset || {};
    window.__svPerfReset[line] = resetPerfLog;
  }

  return { svPerf, reportPerf, resetPerfLog };
}

/** NWB 线打点收集器（window.__svPerf.nwb） */
export const nwbPerfLog = createPerfLog('nwb', {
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
});

/** EDF 线打点收集器（window.__svPerf.edf） */
export const edfPerfLog = createPerfLog('edf', {
  openMs: null,
  firstFrameMs: null,
  windowSwitchMs: null,
  eventMs: null,
  channels: null,
  windowPoints: null,
  decimStride: null,
  fileName: null,
});
