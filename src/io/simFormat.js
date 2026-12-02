/**
 * 仿真结果的共享展示格式化（纯函数，零依赖）。
 *
 * 分层轮说明：这两个小助手原先在 components/sim/analysis.js，但 editor 模块的
 * NetworkCanvas（画布发放率着色与节点提示）也要用同一份口径——功能模块之间
 * 不许互相 import，所以下沉到 io 层（editor 与 sim 都能依赖的下层），两边引同一份，
 * 不做拷贝。口径改动时两处同步变，不会漂移。
 */

/** 3 位有效数字的展示串（0.00123 / 1.05e-8 / 0 / NaN -> '-'） */
export function format3Sig(v) {
  if (!Number.isFinite(v)) return '-';
  if (v === 0) return '0';
  return Number(v.toPrecision(3)).toString() === v.toString() ? v.toString() : v.toPrecision(3);
}

/** 发放率 -> 冷到热的边框颜色（h=220 蓝 -> h=0 红，固定饱和度/亮度适配深色主题） */
export function rateColor(r) {
  const x = Math.min(1, Math.max(0, Number(r) || 0));
  const hue = Math.round(220 * (1 - x));
  return `hsl(${hue}, 72%, 60%)`;
}
