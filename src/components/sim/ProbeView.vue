<template>
  <!-- 探针图：选中节点的脉冲光栅（上）与膜电位曲线（下），canvas 自绘不引库。
       空态按缺什么给什么提示：没跑过 / 没选中节点 / 该节点没有记录。 -->
  <div class="probe-view">
    <div class="probe-head">
      <span class="probe-head-label">{{ t('sim.probeTitle') }}</span>
      <span class="probe-head-name">{{ nodeName || '—' }}</span>
    </div>

    <div v-if="!result" class="probe-hint">{{ t('sim.probeNeedRun') }}</div>
    <div v-else-if="!nodeName" class="probe-hint">{{ t('sim.probeEmpty') }}</div>
    <div v-else-if="!record" class="probe-hint">{{ t('sim.probeNoRecord', { name: nodeName }) }}</div>

    <template v-else>
      <div class="probe-canvas-wrap" ref="wrapRef">
        <canvas ref="canvasRef"></canvas>
      </div>
      <div v-if="rasterCapped" class="probe-note">{{ t('sim.probeRasterCapped', { total: channelCount }) }}</div>
      <div v-if="!hasSpikes" class="probe-note">{{ t('sim.probeNoSpikes') }}</div>
      <div v-if="!hasV" class="probe-note">{{ t('sim.probeNoVoltage') }}</div>
      <div v-else-if="vCapped" class="probe-note">{{ t('sim.probeChannelsCapped', { total: channelCount }) }}</div>
    </template>
  </div>
</template>

<script>
/**
 * ProbeView：单节点探针图（canvas 自绘）。
 *  - 上半幅脉冲光栅：output > 0.5 记一次脉冲，通道各占一行（超过 64 行只画前 64 并提示）；
 *  - 下半幅膜电位曲线：最多画前 8 条通道（超过给提示），8 条固定类别色区分；
 *  - 横轴都是时间步（0..steps-1）；容器宽度变化时重画（ResizeObserver）。
 * props：
 *  - result：一次运行的结果 { dt, steps, records }（本页参考结果）；
 *  - nodeName：当前选中的节点名（App 现有选中状态同步过来）。
 */
import { ref, computed, watch, onMounted, onUnmounted } from 'vue'
import { t } from '../../i18n/index.js'

// 膜电位曲线的通道上限（任务约定：最多 8 条）
const V_MAX_CHANNELS = 8
// 光栅行数上限：更多通道时只画前 64 行并提示
const RASTER_MAX_ROWS = 64

// 膜电位 8 条通道的固定配色（与画布类别色同源，深底可读）
const LINE_COLORS = ['#31b9f4', '#47e469', '#fcbf64', '#ceaac9', '#afa3db', '#f75951', '#00cd72', '#b4b4b4']

export default {
  name: 'ProbeView',
  props: {
    // 一次运行结果 { dt, steps, records }；null = 还没跑过
    result: { type: Object, default: null },
    // 探针节点名（与画布选中同步）
    nodeName: { type: String, default: '' },
  },
  setup(props) {
    const canvasRef = ref(null)
    const wrapRef = ref(null)

    // 当前节点的记录：{ shape, output, v? }
    const record = computed(() => {
      if (!props.result || !props.result.records || !props.nodeName) return null
      return props.result.records[props.nodeName] || null
    })

    // 通道数：优先用 shape 各维乘积，退化用 output 长度 / 步数
    const channelCount = computed(() => {
      const rec = record.value
      if (!rec) return 0
      if (Array.isArray(rec.shape) && rec.shape.length > 0) {
        const n = rec.shape.reduce((a, b) => a * Number(b || 1), 1)
        if (Number.isFinite(n) && n > 0) return n
      }
      const steps = Number(props.result && props.result.steps) || 0
      return steps > 0 && rec.output ? Math.floor(rec.output.length / steps) : 1
    })
    const rasterCapped = computed(() => channelCount.value > RASTER_MAX_ROWS)
    const vCapped = computed(() => hasV.value && channelCount.value > V_MAX_CHANNELS)
    const hasV = computed(() => !!(record.value && record.value.v && record.value.v.length > 0))
    // 光栅有没有可画的脉冲（没有就说明输出从未超过 0.5）
    const hasSpikes = computed(() => {
      const rec = record.value
      if (!rec || !rec.output) return false
      for (let i = 0; i < rec.output.length; i += 1) {
        if (rec.output[i] > 0.5) return true
      }
      return false
    })

    // 主题取色（canvas 绘制时现读 CSS 变量，与画布组件同一做法）
    const cssVar = (name, fallback) => {
      const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim()
      return v || fallback
    }

    /** 主绘制：光栅（上）+ 膜电位（下），横轴时间步 */
    const draw = () => {
      const canvas = canvasRef.value
      const wrap = wrapRef.value
      const rec = record.value
      if (!canvas || !wrap || !rec || !props.result) return
      const steps = Number(props.result.steps) || 1
      const out = rec.output
      const v = hasV.value ? rec.v : null
      const channels = channelCount.value

      const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1
      const cssWidth = Math.max(160, wrap.clientWidth)
      const cssHeight = 330
      canvas.width = Math.round(cssWidth * dpr)
      canvas.height = Math.round(cssHeight * dpr)
      canvas.style.width = cssWidth + 'px'
      canvas.style.height = cssHeight + 'px'
      const ctx = canvas.getContext('2d')
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, cssWidth, cssHeight)

      const axisColor = cssVar('--sv-border-strong', '#494a50')
      const textColor = cssVar('--sv-text-secondary', '#b4b4b4')
      const dotColor = cssVar('--sv-primary-hover', '#31b9f4')
      const marginL = 46
      const marginR = 10
      const marginB = 20
      const plotW = cssWidth - marginL - marginR

      // 布局：光栅区上半（150px），膜电位区下半（140px），中间 12px 分隔
      const rasterTop = 6
      const rasterH = 150
      const voltTop = rasterTop + rasterH + 16
      const voltH = cssHeight - voltTop - marginB

      ctx.font = '11px ' + cssVar('--sv-font-mono', 'monospace')
      ctx.textBaseline = 'middle'

      // 横轴（两个区共用一套时间步刻度，只画光栅区下缘一条）
      const drawXTicks = () => {
        ctx.strokeStyle = axisColor
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.moveTo(marginL, rasterTop + rasterH + 0.5)
        ctx.lineTo(marginL + plotW, rasterTop + rasterH + 0.5)
        ctx.stroke()
        ctx.fillStyle = textColor
        const ticks = Math.min(6, steps)
        for (let k = 0; k <= ticks; k += 1) {
          const stepIdx = Math.round((steps - 1) * (k / ticks))
          const x = marginL + (steps <= 1 ? plotW / 2 : (stepIdx / (steps - 1)) * plotW)
          ctx.textAlign = 'center'
          ctx.fillText(String(stepIdx), x, rasterTop + rasterH + 10)
        }
        // 区块小标题
        ctx.textAlign = 'left'
        ctx.fillStyle = textColor
        ctx.fillText(t('sim.probeRaster'), marginL, rasterTop - 1 + 5)
        ctx.fillText(t('sim.probeVoltage'), marginL, voltTop + 4)
      }

      // 纵轴行标注（光栅：通道下标；膜电位：数值范围）
      const rowHeight = rasterH / Math.min(channels, RASTER_MAX_ROWS)
      ctx.textAlign = 'right'
      const rows = Math.min(channels, RASTER_MAX_ROWS)
      for (let k = 0; k < rows; k += 1) {
        if (rows <= 12 || k % Math.ceil(rows / 10) === 0) {
          ctx.fillStyle = textColor
          ctx.fillText(String(k), marginL - 4, rasterTop + k * rowHeight + rowHeight / 2)
        }
      }

      // 光栅：output > 0.5 的 (步, 通道) 画点
      ctx.fillStyle = dotColor
      const drawnRows = Math.min(channels, RASTER_MAX_ROWS)
      for (let c = 0; c < drawnRows; c += 1) {
        for (let s = 0; s < steps; s += 1) {
          const idx = s * channels + c
          if (idx < out.length && out[idx] > 0.5) {
            const x = marginL + (steps <= 1 ? plotW / 2 : (s / (steps - 1)) * plotW)
            ctx.fillRect(x - 1, rasterTop + c * rowHeight + rowHeight / 2 - 1.5, 2.5, 3)
          }
        }
      }

      // 膜电位：前 8 条通道各一条曲线，y 按这 8 条的全局范围缩放
      if (v) {
        let vMin = Infinity
        let vMax = -Infinity
        const n = Math.min(channels, V_MAX_CHANNELS)
        for (let c = 0; c < n; c += 1) {
          for (let s = 0; s < steps; s += 1) {
            const val = v[s * channels + c]
            if (val < vMin) vMin = val
            if (val > vMax) vMax = val
          }
        }
        if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) { vMin = 0; vMax = 1 }
        if (vMax - vMin < 1e-12) { vMin -= 0.5; vMax += 0.5 }
        const pad = (vMax - vMin) * 0.08
        vMin -= pad
        vMax += pad
        const yOf = (val) => voltTop + voltH - ((val - vMin) / (vMax - vMin)) * voltH
        // 范围标注
        ctx.fillStyle = textColor
        ctx.textAlign = 'right'
        ctx.fillText(vMax.toPrecision(3), marginL - 4, voltTop + 6)
        ctx.fillText(vMin.toPrecision(3), marginL - 4, voltTop + voltH - 6)
        for (let c = 0; c < n; c += 1) {
          ctx.strokeStyle = LINE_COLORS[c % LINE_COLORS.length]
          ctx.lineWidth = 1.4
          ctx.beginPath()
          for (let s = 0; s < steps; s += 1) {
            const x = marginL + (steps <= 1 ? plotW / 2 : (s / (steps - 1)) * plotW)
            const y = yOf(v[s * channels + c])
            if (s === 0) ctx.moveTo(x, y)
            else ctx.lineTo(x, y)
          }
          ctx.stroke()
        }
      }

      drawXTicks()
    }

    // 结果/选中变化重画；容器宽度变化（面板折叠、窗口缩放）也重画
    watch([record, () => props.result, () => props.nodeName], () => {
      // 等 v-if 分支的 canvas 挂载后再画
      setTimeout(draw, 0)
    })

    let resizeObserver = null
    onMounted(() => {
      if (typeof ResizeObserver !== 'undefined' && wrapRef.value) {
        resizeObserver = new ResizeObserver(() => draw())
        resizeObserver.observe(wrapRef.value)
      }
    })
    onUnmounted(() => {
      if (resizeObserver) resizeObserver.disconnect()
    })

    return {
      canvasRef,
      wrapRef,
      record,
      channelCount,
      rasterCapped,
      vCapped,
      hasV,
      hasSpikes,
      t,
    }
  },
}
</script>

<style scoped>
.probe-view {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}

.probe-head {
  display: flex;
  align-items: baseline;
  gap: 8px;
  font-size: 12px;
  color: var(--sv-text-secondary);
  min-width: 0;
}

.probe-head-label {
  flex: none;
}

.probe-head-name {
  font-family: var(--sv-font-mono);
  font-size: 12px;
  color: var(--sv-text-primary);
  word-break: break-all;
  min-width: 0;
}

.probe-hint {
  font-size: 12px;
  color: var(--sv-text-muted, var(--sv-text-secondary));
  padding: 10px 0;
}

.probe-canvas-wrap {
  width: 100%;
  min-width: 0;
  overflow: hidden;
}

.probe-note {
  font-size: 11px;
  color: var(--sv-text-muted, var(--sv-text-secondary));
}
</style>
