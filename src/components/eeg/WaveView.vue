<template>
  <div ref="wrapEl" class="wave-view">
    <!-- 顶部固定区：时间轴 + 事件轨（sticky，不随通道区垂直滚动） -->
    <div class="wave-head">
      <canvas ref="tlCanvas" class="wave-tl-canvas" />
      <canvas ref="trackCanvas" class="wave-track-canvas" @click="onTrackClick" />
    </div>
    <!-- 通道区：与时间滚动解耦的垂直滚动容器；单 canvas 分行绘制全部通道 -->
    <div class="wave-body">
      <canvas ref="waveCanvas" class="wave-canvas" @click="onWaveClick" />
    </div>
  </div>
</template>

<script>
/**
 * WaveView：堆叠 scroll 通道波形查看器（EEGLAB / MNE eegplot 同型；P4 EDF 线主视图）。
 *
 * 结构与职责：
 *  - 顶部固定区两块 canvas：时间轴（1/2/5×10^n 自适应刻度，RasterView 同款）与
 *    事件轨（EDF+ 注释只读样式 + 用户标注事件按标签着色 + 光标竖线）；
 *  - 通道区单 canvas 分行绘制：css 高度 = 信号数 × ROW_H，物理分辨率按
 *    dprEff = min(devicePixelRatio, 2, 32767/cssH) 封顶（512 路 × 40px 不超 canvas
 *    单边上限）；通道多时通道区自身垂直滚动，与时间滚动解耦；
 *  - 懒加载（大文件纪律）：时间窗 [winStartS, winStartS+windowS] 变化才
 *    session.readWindow 取数（rAF 合帧 + 请求序号守卫，旧响应直接丢弃），
 *    整文件不进内存；
 *  - 抽稀：每信号先算每像素采样数 spp；spp <= 2 逐点折线，> 2 按像素列取
 *    min/max 双值画竖线（包络不失真）；越出行界的尖峰钳制在行内防串行；
 *  - 时间平移：滚轮 / 左键拖拽横向平移，emit('navigate', newStartS) 交页壳钳制
 *    后回写（winStart 的唯一事实源在页壳）；点击任意 canvas 定光标
 *    emit('cursor', tS)；
 *  - 打点（perfLog 头注释的口径）：firstFrameMs（renderFirstFrame 起点到首帧
 *    上屏回调）、windowSwitchMs（后续窗口变化请求到重绘完成回调）。
 *
 * 会话/窗口/控件状态的唯一事实源都在页壳（EegView），本组件纯受控 + 事件上报。
 */
import { ref, computed, watch, onMounted, onBeforeUnmount, onActivated } from 'vue';
import { edfPerfLog } from '../perfLog.js';

/** 每通道行高（px） */
const ROW_H = 40;
/** 时间轴高度（px，RasterView 同款） */
const TIMELINE_H = 28;
/** 事件轨高度（px） */
const TRACK_H = 26;
/** canvas 单边物理上限（浏览器硬上限） */
const MAX_CANVAS_SIDE = 32767;
/** 每像素采样数超过该值才走 min-max 抽稀，否则逐点折线 */
const DECIM_THRESHOLD = 2;

/** EDF 信号单位 -> µV 换算系数（未知单位按 1 原样缩放） */
const UNIT_TO_UV = {
  'uv': 1,
  'µv': 1,
  'mv': 1000,
  'v': 1e6,
  'nv': 0.001,
};

/** 事件标签 -> 主题色变量（与 NwbView 标签色同一套语义：伪迹=金 棘波=红 标记=主色） */
const LABEL_VAR = {
  artifact: '--sv-warning-bright',
  spike: '--sv-danger',
  mark: '--sv-primary-hover',
};

export default {
  name: 'WaveView',
  props: {
    /** EdfSession（raw，勿包 reactive） */
    session: { type: Object, default: null },
    /** 数据信号元数据清单（已滤掉注释通道；与 readWindow 返回的 signals 顺序一致） */
    signals: { type: Array, default: () => [] },
    /** 全文件时长（秒） */
    durationS: { type: Number, default: 0 },
    /** 当前时间窗起点（秒；页壳持有唯一事实源） */
    winStartS: { type: Number, default: 0 },
    /** 时间窗宽（秒/屏） */
    windowS: { type: Number, default: 10 },
    /** 极性翻转：负向上（临床惯例），默认关 */
    polarityFlip: { type: Boolean, default: false },
    /** 灵敏度（µV/格；一格 = 半行高） */
    sensitivity: { type: Number, default: 50 },
    /** 用户标注事件（eventStore 冻结快照，按 onsetS 升序） */
    events: { type: Array, default: () => [] },
    /** EDF+ 注释（只读；[{onsetS, durationS, text}]） */
    annotations: { type: Array, default: () => [] },
    /** 光标时间（秒；事件插入点） */
    cursorS: { type: Number, default: 0 },
  },
  emits: ['navigate', 'cursor', 'window-error', 'decim'],
  setup(props, { emit }) {
    const wrapEl = ref(null);
    const tlCanvas = ref(null);
    const trackCanvas = ref(null);
    const waveCanvas = ref(null);

    // 画布几何（resizeCanvases 里维护）
    let cssW = 0;
    let dprEff = 1;
    // 当前窗口数据缓存（session.readWindow 的结果；窗口变化才换）
    let winData = null;
    // 请求序号守卫：窗口快速连动时旧响应直接丢弃
    let loadSeq = 0;
    // rAF 合帧：拖拽/滚轮连动时一帧只发一次读取
    let loadScheduled = false;
    // 首帧打点：renderFirstFrame 设起点，首个加载完成回调上报
    let firstFrameT0 = null;
    let firstFramePending = false;
    // 窗口切换打点起点
    let windowSwitchT0 = null;

    // 拖拽平移状态（非响应式）
    let dragging = false;
    let dragMoved = false;
    let dragX0 = 0;
    let dragWinStart = 0;
    // 抽稀步长上报去重（只在变化时打点，避免光标移动这类纯重刷灌爆事件流）
    let lastDecim = -1;

    // ---- 主题取色（RasterView 同款：颜色只在 theme.css 一处定义）----
    const varCache = {};
    const themeColor = (name) => {
      if (!(name in varCache)) {
        varCache[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#808080';
      }
      return varCache[name];
    };

    // ---- 几何 ----

    function resizeCanvases() {
      if (!wrapEl.value) return;
      const rect = wrapEl.value.getBoundingClientRect();
      if (rect.width < 10) return; // 不可见（KeepAlive 停用等）时保持现状
      cssW = Math.floor(rect.width);
      const rawDpr = window.devicePixelRatio || 1;
      const cssH = Math.max(1, props.signals.length * ROW_H);
      const cap = MAX_CANVAS_SIDE / Math.max(1, cssH);
      dprEff = Math.max(1, Math.min(rawDpr, 2, cap));
      const wc = waveCanvas.value;
      if (wc) {
        wc.width = Math.max(1, Math.round(cssW * dprEff));
        wc.height = Math.max(1, Math.round(cssH * dprEff));
        wc.style.width = `${cssW}px`;
        wc.style.height = `${cssH}px`;
      }
      for (const [cRef, h] of [[tlCanvas, TIMELINE_H], [trackCanvas, TRACK_H]]) {
        const c = cRef.value;
        if (c) {
          c.width = Math.max(1, Math.round(cssW * dprEff));
          c.height = Math.max(1, Math.round(h * dprEff));
          c.style.width = `${cssW}px`;
          c.style.height = `${h}px`;
        }
      }
    }

    // ---- 懒加载 ----

    /** 请求当前窗口数据（rAF 合帧）；窗口变化才发请求 */
    function scheduleLoad() {
      if (loadScheduled) return;
      loadScheduled = true;
      requestAnimationFrame(() => {
        loadScheduled = false;
        doLoad();
      });
    }

    async function doLoad() {
      const s = props.session;
      if (!s) return;
      const seq = (loadSeq += 1);
      const isFirst = firstFramePending;
      if (!isFirst) windowSwitchT0 = performance.now(); // 窗口切换打点起点
      try {
        const win = await s.readWindow(props.winStartS, props.windowS);
        if (seq !== loadSeq || s !== props.session) return; // 旧响应丢弃
        winData = win;
        let total = 0;
        for (const sig of win.signals) total += sig.data.length;
        edfPerfLog.reportPerf('windowPoints', total);
        drawAll();
        afterPaint(() => {
          if (isFirst) {
            firstFramePending = false;
            edfPerfLog.reportPerf('firstFrameMs', performance.now() - firstFrameT0);
          } else {
            edfPerfLog.reportPerf('windowSwitchMs', performance.now() - windowSwitchT0);
          }
        });
      } catch (e) {
        if (seq !== loadSeq) return; // 旧请求的错误一并丢弃
        emit('window-error', e && e.code ? e.code : 'read-failed');
      }
    }

    /** 双 rAF ≈ 上屏后回调（打点终点口径，与 nwb 线一致） */
    function afterPaint(fn) {
      requestAnimationFrame(() => {
        requestAnimationFrame(fn);
      });
    }

    /** 首帧（页壳 open 成功后调用）：resize + 请求 + 首帧打点 */
    function renderFirstFrame() {
      resizeCanvases();
      firstFrameT0 = performance.now();
      firstFramePending = true;
      doLoad();
    }

    // ---- 绘制 ----

    function drawAll() {
      drawWave();
      drawTimeline();
      drawTrack();
    }

    /** 全部通道行重绘：min-max 抽稀或逐点折线 */
    function drawWave() {
      const c = waveCanvas.value;
      if (!c || cssW <= 0) return;
      const ctx = c.getContext('2d');
      ctx.setTransform(dprEff, 0, 0, dprEff, 0, 0);
      ctx.fillStyle = themeColor('--sv-bg-canvas');
      ctx.fillRect(0, 0, cssW, props.signals.length * ROW_H);
      if (!winData) return;

      const t0 = props.winStartS;
      const pxPerS = cssW / Math.max(1e-9, props.windowS);
      const stroke = themeColor('--sv-text-regular');
      const mid = themeColor('--sv-border');
      // 全图最粗的每像素采样数（抽稀口径显示用；只在变化时打点）
      let maxSpp = 0;
      // 各信号行：winData.signals 与 props.signals（已滤注释通道）同序
      for (let r = 0; r < winData.signals.length; r += 1) {
        const sig = winData.signals[r];
        const y0 = r * ROW_H;
        const yMid = y0 + ROW_H / 2;
        // 行中线（格点基准）
        ctx.strokeStyle = mid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, yMid + 0.5);
        ctx.lineTo(cssW, yMid + 0.5);
        ctx.stroke();
        const data = sig.data;
        if (!data || data.length === 0) continue;
        const rate = sig.sampleRate || 0;
        if (!(rate > 0)) continue;
        // 像素/物理单位换算：灵敏度 µV/格，一格 = 半行高；值先换算成 µV
        const unitKey = String(sig.unit || '').trim().toLowerCase();
        const scale = (UNIT_TO_UV[unitKey] ?? 1) * (ROW_H / 2) / Math.max(1e-9, props.sensitivity);
        const sign = props.polarityFlip ? -1 : 1; // 默认正向上；开负向上后取反
        const yMax = y0 + ROW_H - 1;
        const yMin = y0 + 1;
        const toY = (v) => {
          const y = yMid - sign * v * scale;
          return y < yMin ? yMin : (y > yMax ? yMax : y);
        };
        // 窗口内采样区间（sampleStartS 是首选中记录起点；EDF+D 有洞时 data 已按
        // 选中记录拼接，按名义采样率均匀铺开是既定近似口径）
        const s0 = sig.sampleStartS ?? 0;
        const jStart = Math.max(0, Math.floor((t0 - s0) * rate));
        const jEnd = Math.min(data.length, Math.ceil((t0 + props.windowS - s0) * rate));
        if (jEnd <= jStart) continue;
        const spp = rate / pxPerS; // 每像素采样数
        if (spp > maxSpp) maxSpp = spp;
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1;
        if (spp <= DECIM_THRESHOLD) {
          // 逐点折线（稀疏窗：保真）
          ctx.beginPath();
          for (let j = jStart; j < jEnd; j += 1) {
            const x = (s0 + j / rate - t0) * pxPerS;
            const y = toY(data[j]);
            if (j === jStart) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
        } else {
          // min-max 抽稀（密集窗：每像素列取最小/最大双值画竖线，包络不失真）
          ctx.beginPath();
          for (let p = 0; p < cssW; p += 1) {
            const ta = t0 + p / pxPerS;
            const tb = t0 + (p + 1) / pxPerS;
            let ja = Math.floor((ta - s0) * rate);
            let jb = Math.ceil((tb - s0) * rate);
            if (ja < jStart) ja = jStart;
            if (jb > jEnd) jb = jEnd;
            if (jb <= ja) continue;
            let vmin = data[ja];
            let vmax = data[ja];
            for (let j = ja + 1; j < jb; j += 1) {
              const v = data[j];
              if (v < vmin) vmin = v;
              else if (v > vmax) vmax = v;
            }
            const x = p + 0.5;
            ctx.moveTo(x, toY(vmax));
            ctx.lineTo(x, toY(vmin));
          }
          ctx.stroke();
        }
      }
      // 光标竖线（画在通道区全高）
      drawCursorLine(ctx, pxPerS, props.signals.length * ROW_H);
      // 抽稀步长打点（显示口径；1 = 未抽稀。变化才报，防纯重刷灌爆事件流）
      const stride = maxSpp > DECIM_THRESHOLD ? Math.ceil(maxSpp) : 1;
      if (stride !== lastDecim) {
        lastDecim = stride;
        edfPerfLog.reportPerf('decimStride', stride);
        emit('decim', stride); // 页壳状态条的抽稀提示用（响应式）
      }
    }

    /** 时间轴：1/2/5×10^n 档自适应刻度（RasterView 同款算法） */
    function drawTimeline() {
      const c = tlCanvas.value;
      if (!c || cssW <= 0) return;
      const ctx = c.getContext('2d');
      ctx.setTransform(dprEff, 0, 0, dprEff, 0, 0);
      ctx.fillStyle = themeColor('--sv-bg-panel');
      ctx.fillRect(0, 0, cssW, TIMELINE_H);
      ctx.strokeStyle = themeColor('--sv-border');
      ctx.beginPath();
      ctx.moveTo(0, TIMELINE_H - 0.5);
      ctx.lineTo(cssW, TIMELINE_H - 0.5);
      ctx.stroke();

      const span = Math.max(1e-9, props.windowS);
      const px = cssW / span;
      const target = 80 / px; // 期望刻度间距（秒）
      const pow = Math.pow(10, Math.floor(Math.log10(Math.max(1e-9, target))));
      let step = pow * 10;
      for (const m of [1, 2, 5, 10]) {
        if (m * pow >= target) { step = m * pow; break; }
      }
      const k0 = Math.ceil(props.winStartS / step);
      const k1 = Math.floor((props.winStartS + props.windowS) / step);
      ctx.strokeStyle = themeColor('--sv-border-strong');
      ctx.fillStyle = themeColor('--sv-text-secondary');
      ctx.font = '11px ui-monospace, SFMono-Regular, Consolas, monospace';
      ctx.textBaseline = 'middle';
      for (let k = k0; k <= k1; k += 1) {
        const tv = k * step;
        const x = (tv - props.winStartS) * px;
        ctx.beginPath();
        ctx.moveTo(x + 0.5, TIMELINE_H - 7);
        ctx.lineTo(x + 0.5, TIMELINE_H);
        ctx.stroke();
        ctx.fillText(formatTick(tv), x + 3, (TIMELINE_H - 7) / 2 + 1);
      }
    }

    /** 刻度文字：去掉浮点噪声 */
    function formatTick(tv) {
      const r = Math.round(tv * 1000) / 1000;
      return String(r);
    }

    /** 事件轨：EDF+ 注释（只读样式）+ 用户事件（按标签着色）+ 光标 */
    function drawTrack() {
      const c = trackCanvas.value;
      if (!c || cssW <= 0) return;
      const ctx = c.getContext('2d');
      ctx.setTransform(dprEff, 0, 0, dprEff, 0, 0);
      ctx.fillStyle = themeColor('--sv-bg-panel');
      ctx.fillRect(0, 0, cssW, TRACK_H);
      const pxPerS = cssW / Math.max(1e-9, props.windowS);
      const t0 = props.winStartS;
      const t1 = t0 + props.windowS;

      // EDF+ 注释：蓝灰半透明块（有时长）或细竖线（无时长），与用户事件样式区分
      ctx.fillStyle = themeColor('--sv-text-secondary');
      ctx.globalAlpha = 0.45;
      for (const a of props.annotations) {
        if (a.onsetS < t0 - Math.max(0, a.durationS || 0) || a.onsetS > t1) continue;
        const x = (a.onsetS - t0) * pxPerS;
        if (a.durationS && a.durationS > 0) {
          const w = Math.max(2, a.durationS * pxPerS);
          ctx.fillRect(x, 2, w, TRACK_H - 4);
        } else {
          ctx.fillRect(x - 1, 2, 2, TRACK_H - 4);
        }
      }
      ctx.globalAlpha = 1;

      // 用户标注事件：按标签着色的短竖块（顶部对齐，比注释更醒目）
      const varCache2 = {};
      for (const ev of props.events) {
        if (ev.onsetS < t0 || ev.onsetS > t1) continue;
        const name = LABEL_VAR[ev.label] || '--sv-text-primary';
        if (!(name in varCache2)) varCache2[name] = themeColor(name);
        const x = (ev.onsetS - t0) * pxPerS;
        ctx.fillStyle = varCache2[name];
        ctx.fillRect(x - 1.5, 0, 3, TRACK_H - 3);
        // 底部小三角标记（下指），提示对应时刻
        ctx.beginPath();
        ctx.moveTo(x - 3, TRACK_H - 4);
        ctx.lineTo(x + 3, TRACK_H - 4);
        ctx.lineTo(x, TRACK_H - 1);
        ctx.closePath();
        ctx.fill();
      }

      // 光标
      drawCursorLine(ctx, pxPerS, TRACK_H);
    }

    /** 光标竖线（通道区与事件轨各自调用） */
    function drawCursorLine(ctx, pxPerS, height) {
      const x = (props.cursorS - props.winStartS) * pxPerS;
      if (x < -1 || x > cssW + 1) return;
      ctx.strokeStyle = themeColor('--sv-primary');
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, height);
      ctx.stroke();
    }

    // ---- 交互：滚轮/拖拽平移、点击定光标 ----

    /** 滚轮：纵向滚轮也当时间平移（通道区垂直滚动不受影响——滚轮只挂在两块画布上） */
    function onWheel(e) {
      if (!props.session) return;
      e.preventDefault();
      const delta = (Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY);
      const dStart = (delta > 0 ? 1 : -1) * props.windowS * 0.12;
      emit('navigate', props.winStartS + dStart);
    }

    function onDragStart(e) {
      if (e.button !== 0 || !props.session) return;
      dragging = true;
      dragMoved = false;
      dragX0 = e.clientX;
      dragWinStart = props.winStartS;
      window.addEventListener('mousemove', onDragMove);
      window.addEventListener('mouseup', onDragEnd);
    }

    function onDragMove(e) {
      if (!dragging) return;
      if (!dragMoved && Math.abs(e.clientX - dragX0) > 3) dragMoved = true;
      if (!dragMoved) return;
      const pxPerS = cssW / Math.max(1e-9, props.windowS);
      const dStart = -((e.clientX - dragX0) / pxPerS);
      emit('navigate', dragWinStart + dStart);
    }

    function onDragEnd() {
      dragging = false;
      window.removeEventListener('mousemove', onDragMove);
      window.removeEventListener('mouseup', onDragEnd);
    }

    /** 点击：波形容器/事件轨统一定光标（x -> 时间）；刚拖拽过（位移 > 3px）不算 */
    function onCanvasClick(e) {
      if (!props.session || dragging || dragMoved) {
        dragMoved = false; // 消费掉一次拖拽后的 click 事件
        return;
      }
      const rect = e.currentTarget.getBoundingClientRect();
      const t = props.winStartS + ((e.clientX - rect.left) / Math.max(1, rect.width)) * props.windowS;
      emit('cursor', t);
    }
    const onWaveClick = onCanvasClick;
    const onTrackClick = onCanvasClick;

    // ---- 生命周期与响应 ----

    let ro = null;
    let resizePending = false;
    onMounted(() => {
      ro = new ResizeObserver(() => {
        if (resizePending) return;
        resizePending = true;
        requestAnimationFrame(() => {
          resizePending = false;
          resizeCanvases();
          drawAll();
        });
      });
      if (wrapEl.value) ro.observe(wrapEl.value);
      // wheel 用非 passive 监听（preventDefault 需要；拖拽用 Vue 的 @mousedown 不够，
      // mousemove 在 window 上，故也在这里显式挂）
      const wc = waveCanvas.value;
      if (wc) {
        wc.addEventListener('wheel', onWheel, { passive: false });
        wc.addEventListener('mousedown', onDragStart);
      }
      const tc = trackCanvas.value;
      if (tc) tc.addEventListener('wheel', onWheel, { passive: false });
      const lc = tlCanvas.value;
      if (lc) lc.addEventListener('wheel', onWheel, { passive: false });
    });
    onBeforeUnmount(() => {
      if (ro) ro.disconnect();
      window.removeEventListener('mousemove', onDragMove);
      window.removeEventListener('mouseup', onDragEnd);
      const wc = waveCanvas.value;
      if (wc) {
        wc.removeEventListener('wheel', onWheel);
        wc.removeEventListener('mousedown', onDragStart);
      }
      const tc = trackCanvas.value;
      if (tc) tc.removeEventListener('wheel', onWheel);
      const lc = tlCanvas.value;
      if (lc) lc.removeEventListener('wheel', onWheel);
    });
    // KeepAlive 回来时视口尺寸可能变过：resize + 重画（数据缓存还在，不重新取数）
    onActivated(() => {
      requestAnimationFrame(() => {
        resizeCanvases();
        drawAll();
      });
    });

    // 会话更换：清缓存换新窗（页壳 open 后调 renderFirstFrame，这里只清场）
    watch(() => props.session, () => {
      loadSeq += 1; // 作废在途请求
      winData = null;
    });

    // 窗口变化：重新取数（rAF 合帧 + 序号守卫）
    watch(() => [props.winStartS, props.windowS], () => {
      if (props.session) scheduleLoad();
    });
    // 纯样式/标注/光标变化：只重画，不取数
    watch(() => [props.sensitivity, props.polarityFlip], () => drawAll());
    watch(() => props.events, () => drawAll());
    watch(() => props.annotations, () => drawAll());
    watch(() => props.cursorS, () => drawAll());
    watch(() => props.signals, () => {
      resizeCanvases();
      drawAll();
    });

    const rowCount = computed(() => props.signals.length);

    return {
      wrapEl,
      tlCanvas,
      trackCanvas,
      waveCanvas,
      rowCount,
      renderFirstFrame,
      onTrackClick,
      onWaveClick,
    };
  },
};
</script>

<style scoped>
.wave-view {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  flex-direction: column;
  background: var(--sv-bg-canvas);
  min-height: 0;
}

/* 顶部固定区：时间轴 + 事件轨，不随通道区垂直滚动 */
.wave-head {
  flex: none;
  border-bottom: 1px solid var(--sv-border-strong);
  background: var(--sv-bg-panel);
}

.wave-tl-canvas,
.wave-track-canvas {
  display: block;
  cursor: crosshair;
}

/* 通道区：垂直滚动与时间滚动解耦 */
.wave-body {
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
}

.wave-canvas {
  display: block;
  cursor: grab;
}

.wave-canvas:active {
  cursor: grabbing;
}
</style>
