<template>
  <div ref="wrapEl" class="raster-view">
    <!-- 时间轴：sticky 钉在滚动容器可见区顶部，不随垂直滚动（design-tech §4.1） -->
    <div class="raster-timeline" :style="{ height: timelineH + 'px' }">
      <canvas ref="tlCanvas" class="raster-tl-canvas" />
      <span class="raster-time-hint">{{ t('data.timeHint') }}</span>
    </div>
    <!-- 整幅光栅 canvas：css 高度 = 单元数 × rowHeight，一次画好，滚动零重绘 -->
    <canvas
      ref="rasterCanvas"
      class="raster-canvas"
      :style="{ height: n * rowHeight + 'px' }"
      @mousedown="onMouseDown"
      @dblclick="onDblClick"
    />
    <!-- 时间窗橡皮筋：拖拽过程只画这个半透明遮罩，点阵不重画（design-UX §2.3） -->
    <div v-show="drag.active" class="raster-band" :style="bandStyle" />
  </div>
</template>

<script>
/**
 * RasterView：时间轴 + 整幅光栅 canvas + 时间窗拖拽（design-tech §4）。
 *
 * 结构要点：
 *  - 本组件放在与 UnitList 共享的 overflow-y:auto 滚动容器里；滚动是浏览器合成层
 *    行为，不触发任何 JS 重绘（重绘计数器 rasterRedraws 只在显式绘制时增加）。
 *  - 整幅一次画好：css 高度 = 单元数 × 16px；物理分辨率 = css × dprEff，
 *    dprEff = min(devicePixelRatio, 2, 32767/cssH)——2000 行 × 16px 在 2x 屏会超出
 *    canvas 单边 32767px 硬上限，按比例降内部分辨率（css 尺寸不变，只影响锐度）。
 *  - drawWindow（design-tech §4.2）：每行两端二分裁剪（窗口外一点不碰）+ 精确点数
 *    统计；窗口内点数 > 20 万按固定步长抽稀（design-UX §9）；pxPerSec < 1 时同
 *    像素列去重。点色按标签（B3 起），未打标 = --sv-text-secondary 灰。
 *  - 重绘时机只有三个：首帧、时间窗松手、双击复位（外加容器 resize / 重新激活）。
 *    拖拽过程只画半透明橡皮筋，不碰点阵。
 */
import { computed, reactive, ref, onMounted, onBeforeUnmount, onActivated, watch } from 'vue';
import { t } from '../../i18n/index.js';
import { nwbPerfLog } from '../perfLog.js';

/** canvas 单边物理上限（浏览器硬上限 32767） */
const MAX_CANVAS_SIDE = 32767;
/** 窗口内点数超过该值按固定步长抽稀（design-UX §9：>20 万抽稀 + 提示） */
const DRAW_POINT_CAP = 200000;
/** 拖拽位移超过该像素数才算"设窗"，否则当单击选行 */
const DRAG_THRESHOLD_PX = 4;

export default {
  name: 'RasterView',
  props: {
    /** NwbSession（raw，勿包 reactive——Float64Array 进代理会慢） */
    session: { type: Object, default: null },
    n: { type: Number, default: 0 },
    durationS: { type: Number, default: 0 },
    selection: { type: Array, default: () => [] },
    /** { 行号: 'good'|'mua'|'noise' }（labelStore 快照镜像，B3 起有值；空对象全灰） */
    labels: { type: Object, default: () => ({}) },
    rowHeight: { type: Number, default: 16 },
    timelineH: { type: Number, default: 28 },
  },
  emits: ['row-click', 'oversample'],
  setup(props, { emit }) {
    const wrapEl = ref(null);
    const rasterCanvas = ref(null);
    const tlCanvas = ref(null);

    // 当前时间窗（非响应式：改窗后显式重绘，不需要触发 Vue 更新）
    const win = { t0: 0, t1: 1 };
    // 画布几何（resizeCanvases 里维护）
    let cssW = 0;
    let cssH = 0;
    let dprEff = 1;
    // 每行窗口起止索引的复用缓冲（drawRaster 两遍扫描用）
    let boundsLo = new Int32Array(0);
    let boundsHi = new Int32Array(0);
    // 上次上报给状态条的抽稀步长（只在变化时 emit，B5 抽稀提示正式落点）
    let lastEmittedStride = -1;

    // 拖拽橡皮筋（响应式：只有这个小 div 需要 Vue 跟随）
    const drag = reactive({ active: false, left: 0, width: 0, top: 0, height: 0 });
    let dragging = false;
    let dragMoved = false;
    let dragX0 = 0;
    let dragX1 = 0;

    // ---- 主题取色（NetworkCanvas 同款：颜色只在 theme.css 一处定义）----
    const varCache = {};
    const themeColor = (name) => {
      if (!(name in varCache)) {
        varCache[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#808080';
      }
      return varCache[name];
    };

    // 标签色（design-UX §1.1 / design-tech §4.2）：good=绿 mua=金 noise=红 未打标=灰
    const LABEL_VAR = { good: '--sv-success-bright', mua: '--sv-warning-bright', noise: '--sv-danger' };
    const colorForRow = (r) => {
      const lab = props.labels ? props.labels[r] : null;
      return lab && LABEL_VAR[lab] ? themeColor(LABEL_VAR[lab]) : themeColor('--sv-text-secondary');
    };

    // ---- 几何 ----

    function resizeCanvases() {
      if (!wrapEl.value) return;
      const rect = wrapEl.value.getBoundingClientRect();
      if (rect.width < 10) return; // 不可见（KeepAlive 停用等）时保持现状
      cssW = Math.floor(rect.width);
      cssH = props.n * props.rowHeight;
      const rawDpr = window.devicePixelRatio || 1;
      // 物理高度 = cssH × dprEff 不得超过 32767（2000 行 × 16px × 2x 屏 = 64000 会超）
      const cap = MAX_CANVAS_SIDE / Math.max(1, cssH);
      dprEff = Math.max(1, Math.min(rawDpr, 2, cap));
      const c = rasterCanvas.value;
      if (c) {
        c.width = Math.max(1, Math.round(cssW * dprEff));
        c.height = Math.max(1, Math.round(cssH * dprEff));
        c.style.width = `${cssW}px`;
      }
      const tl = tlCanvas.value;
      if (tl) {
        tl.width = Math.max(1, Math.round(cssW * dprEff));
        tl.height = Math.max(1, Math.round(props.timelineH * dprEff));
        tl.style.width = `${cssW}px`;
        tl.style.height = `${props.timelineH}px`;
      }
      if (boundsLo.length !== props.n) {
        boundsLo = new Int32Array(props.n);
        boundsHi = new Int32Array(props.n);
      }
    }

    // ---- 绘制 ----

    /** 行内二分：seg 升序，返回第一个 >= t 的下标 */
    function lowerBound(seg, t) {
      let lo = 0;
      let hi = seg.length;
      while (lo < hi) {
        const m = (lo + hi) >> 1;
        if (seg[m] < t) lo = m + 1;
        else hi = m;
      }
      return lo;
    }

    /** 整幅重绘（drawWindow，design-tech §4.2）：二分裁剪 + 抽稀 + 像素列合并 */
    function drawRaster() {
      const c = rasterCanvas.value;
      const s = props.session;
      if (!c || !s || props.n <= 0) return;
      if (boundsLo.length !== props.n) resizeCanvases(); // 换文件后尺寸未跟上的自愈
      nwbPerfLog.svPerf.rasterRedraws += 1; // 滚动零重绘证据：本计数只在显式绘制时增加

      const ctx = c.getContext('2d');
      ctx.setTransform(dprEff, 0, 0, dprEff, 0, 0);
      ctx.fillStyle = themeColor('--sv-bg-canvas');
      ctx.fillRect(0, 0, cssW, cssH);

      const t0 = win.t0;
      const t1 = win.t1;
      const span = Math.max(1e-12, t1 - t0);
      const pxPerSec = cssW / span;
      const dotH = Math.min(props.rowHeight, 8);
      const mergeCols = pxPerSec < 1; // 一列多点的降采样（design-tech §4.2）

      // 第 1 遍：每行两端二分，拿到窗口内精确点数（不改数据、不画）
      let total = 0;
      for (let r = 0; r < props.n; r += 1) {
        const seg = s.readSpikeTimes(r);
        const i0 = lowerBound(seg, t0);
        const i1 = lowerBound(seg, t1);
        boundsLo[r] = i0;
        boundsHi[r] = i1;
        total += i1 - i0;
      }
      nwbPerfLog.svPerf.windowPoints = total;
      const stride = total > DRAW_POINT_CAP ? Math.ceil(total / DRAW_POINT_CAP) : 1;
      nwbPerfLog.svPerf.oversampleStride = stride;
      // 抽稀提示（design-UX §9）正式落点：状态条 hint。只在步长变化时上报，
      // 避免每次整幅重绘都触发 Vue 更新。
      if (stride !== lastEmittedStride) {
        lastEmittedStride = stride;
        emit('oversample', { points: total, stride });
      }

      // 第 2 遍：画点（fillStyle 只在颜色变化时切换）
      let lastColor = null;
      for (let r = 0; r < props.n; r += 1) {
        const i0 = boundsLo[r];
        const i1 = boundsHi[r];
        const seg = s.readSpikeTimes(r);
        if (i1 > i0) {
          const color = colorForRow(r);
          if (color !== lastColor) {
            ctx.fillStyle = color;
            lastColor = color;
          }
          const y = r * props.rowHeight;
          let lastCol = -1;
          if (stride === 1) {
            for (let j = i0; j < i1; j += 1) {
              const x = (seg[j] - t0) * pxPerSec;
              if (mergeCols) {
                const col = Math.floor(x);
                if (col === lastCol) continue;
                lastCol = col;
                ctx.fillRect(col, y, 2, dotH);
              } else {
                ctx.fillRect(x, y, 2, dotH);
              }
            }
          } else {
            // 抽稀：窗口内点数超 20 万，按固定步长取样（披露在状态条抽稀提示，design-UX §9）
            for (let j = i0; j < i1; j += stride) {
              const x = (seg[j] - t0) * pxPerSec;
              if (mergeCols) {
                const col = Math.floor(x);
                if (col === lastCol) continue;
                lastCol = col;
                ctx.fillRect(col, y, 2, dotH);
              } else {
                ctx.fillRect(x, y, 2, dotH);
              }
            }
          }
        }
      }

      // 行首 4px 色条（design-tech §4.2 选中/标签态）：标签行 = 标签色，
      // 选中行 = 主题主色画在标签色之上（选中是瞬时焦点态，盖住标签色条）
      for (let r = 0; r < props.n; r += 1) {
        const lab = props.labels ? props.labels[r] : null;
        if (!(lab && LABEL_VAR[lab])) continue;
        ctx.fillStyle = themeColor(LABEL_VAR[lab]);
        ctx.fillRect(0, r * props.rowHeight, 4, props.rowHeight);
      }
      if (props.selection.length > 0) {
        const selColor = themeColor('--sv-primary-hover');
        ctx.fillStyle = selColor;
        for (const r of props.selection) {
          if (r >= 0 && r < props.n) ctx.fillRect(0, r * props.rowHeight, 4, props.rowHeight);
        }
      }
    }

    /** 时间轴：1/2/5×10^n 档自适应刻度，标相对秒（design-UX §2.3） */
    function drawTimeline() {
      const c = tlCanvas.value;
      if (!c || cssW <= 0) return;
      const ctx = c.getContext('2d');
      ctx.setTransform(dprEff, 0, 0, dprEff, 0, 0);
      ctx.fillStyle = themeColor('--sv-bg-panel');
      ctx.fillRect(0, 0, cssW, props.timelineH);
      ctx.strokeStyle = themeColor('--sv-border');
      ctx.beginPath();
      ctx.moveTo(0, props.timelineH - 0.5);
      ctx.lineTo(cssW, props.timelineH - 0.5);
      ctx.stroke();

      const span = Math.max(1e-12, win.t1 - win.t0);
      const px = cssW / span;
      const target = 80 / px; // 期望刻度间距（秒）
      const pow = Math.pow(10, Math.floor(Math.log10(Math.max(1e-9, target))));
      let step = pow * 10;
      for (const m of [1, 2, 5, 10]) {
        if (m * pow >= target) { step = m * pow; break; }
      }
      const k0 = Math.ceil(win.t0 / step);
      const k1 = Math.floor(win.t1 / step);
      ctx.strokeStyle = themeColor('--sv-border-strong');
      ctx.fillStyle = themeColor('--sv-text-secondary');
      ctx.font = '11px ui-monospace, SFMono-Regular, Consolas, monospace';
      ctx.textBaseline = 'middle';
      for (let k = k0; k <= k1; k += 1) {
        const tv = k * step;
        const x = (tv - win.t0) * px;
        ctx.beginPath();
        ctx.moveTo(x + 0.5, props.timelineH - 7);
        ctx.lineTo(x + 0.5, props.timelineH);
        ctx.stroke();
        ctx.fillText(formatTick(tv), x + 3, (props.timelineH - 7) / 2 + 1);
      }
    }

    /** 刻度文字：去掉浮点噪声，如 0.5 / 1 / 2.5 */
    function formatTick(tv) {
      const r = Math.round(tv * 1000) / 1000;
      return Number.isInteger(r) ? String(r) : String(r);
    }

    function fullRedraw() {
      resizeCanvases();
      drawRaster();
      drawTimeline();
    }

    // ---- 时间窗 ----

    /** 设窗并整幅重绘；返回是否真的改了窗（调用方负责按 B2 打点计时） */
    function setWindow(t0, t1) {
      const dur = props.durationS > 0 ? props.durationS : 1;
      let a = Math.max(0, Math.min(t0, t1));
      let b = Math.min(dur, Math.max(t0, t1));
      if (!(b - a > 1e-9)) return false;
      win.t0 = a;
      win.t1 = b;
      drawRaster();
      drawTimeline();
      return true;
    }

    /** 首帧（design-tech §4.3）：resize + 全程窗 + 绘制，双 rAF 后报"上屏"回调 */
    function renderFirstFrame() {
      const tReq = performance.now(); // 打点起点：raster 请求
      resizeCanvases();
      win.t0 = 0;
      win.t1 = props.durationS > 0 ? props.durationS : 1;
      drawRaster();
      drawTimeline();
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          nwbPerfLog.reportPerf('firstFrameMs', performance.now() - tReq);
        });
      });
    }

    /**
     * 时间窗整页翻（Shift+←/→；dir = -1 上一页 / +1 下一页）：
     * 窗宽不变、起点平移一个窗宽，钳制在 [0, 时长-窗宽]；到头不动返回 false。
     * 经 NwbView.pageRaster（App 键位分派）转交进来。
     */
    function pageWindow(dir) {
      const dur = props.durationS > 0 ? props.durationS : 1;
      const span = Math.max(1e-9, win.t1 - win.t0);
      const maxStart = Math.max(0, dur - span);
      let a = win.t0 + (dir > 0 ? 1 : -1) * span;
      a = Math.max(0, Math.min(maxStart, a));
      if (Math.abs(a - win.t0) < 1e-9) return false;
      win.t0 = a;
      win.t1 = a + span;
      drawRaster();
      drawTimeline();
      return true;
    }

    // ---- 拖拽设窗 / 单击选行 / 双击复位 ----

    function onMouseDown(e) {
      if (e.button !== 0 || !props.session) return;
      dragging = true;
      dragMoved = false;
      dragX0 = e.clientX;
      dragX1 = e.clientX;
      const tlRect = tlCanvas.value ? tlCanvas.value.getBoundingClientRect() : { bottom: 0 };
      drag.top = tlRect.bottom;
      drag.height = Math.max(0, window.innerHeight - drag.top);
      drag.left = dragX0;
      drag.width = 0;
      window.addEventListener('mousemove', onMouseMove);
      window.addEventListener('mouseup', onMouseUp);
    }

    function onMouseMove(e) {
      if (!dragging) return;
      dragX1 = e.clientX;
      if (!dragMoved && Math.abs(dragX1 - dragX0) > DRAG_THRESHOLD_PX) {
        dragMoved = true;
        drag.active = true;
      }
      if (dragMoved) {
        drag.left = Math.min(dragX0, dragX1);
        drag.width = Math.abs(dragX1 - dragX0);
      }
    }

    function onMouseUp(e) {
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
      if (!dragging) return;
      dragging = false;
      const wasDrag = dragMoved;
      drag.active = false;
      dragMoved = false;
      drag.width = 0;
      const tMark = performance.now(); // B2 打点起点：时间窗松手
      if (wasDrag) {
        const rect = rasterCanvas.value.getBoundingClientRect();
        const span = win.t1 - win.t0;
        const ta = win.t0 + ((Math.min(dragX0, dragX1) - rect.left) / rect.width) * span;
        const tb = win.t0 + ((Math.max(dragX0, dragX1) - rect.left) / rect.width) * span;
        if (setWindow(ta, tb)) {
          nwbPerfLog.reportPerf('windowRedrawMs', performance.now() - tMark);
        }
      } else {
        // 单击 = 选中该行（命中测试 y÷16，design-UX §2.4）
        const rect = rasterCanvas.value.getBoundingClientRect();
        const y = e.clientY - rect.top;
        if (y >= 0 && y < rect.height) {
          const row = Math.floor(y / props.rowHeight);
          if (row >= 0 && row < props.n) emit('row-click', row, e);
        }
      }
    }

    function onDblClick() {
      if (!props.session) return;
      const tMark = performance.now();
      if (setWindow(0, props.durationS)) {
        nwbPerfLog.reportPerf('windowRedrawMs', performance.now() - tMark);
      }
    }

    // ---- 生命周期 ----

    let ro = null;
    let resizePending = false;
    onMounted(() => {
      ro = new ResizeObserver(() => {
        if (resizePending) return;
        resizePending = true;
        requestAnimationFrame(() => {
          resizePending = false;
          fullRedraw(); // rAF 合帧：短时间多次 resize 只画最后一次（design-tech §4.3）
        });
      });
      if (wrapEl.value) ro.observe(wrapEl.value);
    });
    onBeforeUnmount(() => {
      if (ro) ro.disconnect();
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
    });
    // KeepAlive 回来时视口尺寸可能变过：整幅重画一次
    onActivated(() => {
      requestAnimationFrame(() => fullRedraw());
    });

    // 选中变化：只补画色条与点色（整幅重绘，成本低）
    watch(() => props.selection, () => {
      drawRaster();
    });
    watch(() => props.labels, () => {
      fullRedraw();
    });

    const bandStyle = computed(() => ({
      position: 'fixed',
      left: `${drag.left}px`,
      top: `${drag.top}px`,
      width: `${drag.width}px`,
      height: `${drag.height}px`,
    }));

    return {
      t,
      wrapEl,
      rasterCanvas,
      tlCanvas,
      drag,
      bandStyle,
      onMouseDown,
      onDblClick,
      renderFirstFrame,
      fullRedraw,
      setWindow,
      pageWindow,
    };
  },
};
</script>

<style scoped>
.raster-view {
  flex: 1 1 auto;
  min-width: 0;
  position: relative;
  background: var(--sv-bg-canvas);
}

.raster-timeline {
  position: sticky;
  top: 0;
  z-index: 2;
}

.raster-tl-canvas {
  display: block;
}

.raster-time-hint {
  position: absolute;
  right: 12px;
  top: 50%;
  transform: translateY(-50%);
  font-size: 11px;
  color: var(--sv-text-secondary);
  background: var(--sv-bg-panel);
  padding: 1px 8px;
  border-radius: 999px;
  pointer-events: none;
  white-space: nowrap;
}

.raster-canvas {
  display: block;
  cursor: crosshair;
}

.raster-band {
  position: fixed;
  z-index: 5;
  background: rgba(11, 140, 233, 0.18); /* --sv-primary 半透明 */
  border: 1px solid var(--sv-primary);
  pointer-events: none;
}
</style>
