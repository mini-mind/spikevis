<template>
  <!-- 权重热图编辑组件：canvas 自绘发散配色（负=蓝 / 0=中性灰 / 正=红），
       点击格子可精确改单个权重，悬停滚轮 ±10%，大矩阵截取前 64×64 子块。 -->
  <div class="weight-heatmap">
    <div v-if="heatmap.truncated" class="hm-truncated">
      {{ t('sidebar.heatmapTruncated', { rows: heatmap.totalRows, cols: heatmap.totalCols }) }}
    </div>
    <div class="hm-canvas-wrap">
      <canvas
        ref="canvasRef"
        class="hm-canvas"
        :width="canvasW"
        :height="canvasH"
        @mousemove="onMouseMove"
        @mouseleave="hoverCell = null"
        @click="onClick"
        @wheel.prevent="onWheel"
      />
    </div>
    <div class="hm-status">
      <span v-if="hoverCell" class="hm-coord">
        [{{ hoverCell.r }}, {{ hoverCell.c }}] = {{ formatVal(hoverCell.val) }}
      </span>
      <span v-else class="hm-hint">{{ t('sidebar.heatmapHint') }}</span>
    </div>
    <!-- 点击格子后的单格编辑条 -->
    <div v-if="editingCell" class="hm-editor">
      <span class="hm-editor-label">[{{ editingCell.r }}, {{ editingCell.c }}]</span>
      <el-input-number
        v-model="editValue"
        size="small"
        :step="0.1"
        :precision="5"
        class="hm-editor-input"
        @keydown.enter.prevent="applyEdit"
      />
      <el-button size="small" type="primary" @click="applyEdit">{{ t('common.ok') }}</el-button>
      <el-button size="small" @click="editingCell = null">{{ t('common.cancel') }}</el-button>
    </div>
  </div>
</template>

<script>
import { ref, computed, watch, onMounted, nextTick } from 'vue'
import { t } from '../../i18n/index.js'

/** 发散配色：v in [-1, 1]，负=蓝，0=中性浅灰，正=红 */
function divergingColor(norm) {
  const clamped = Math.max(-1, Math.min(1, norm))
  const neutral = [240, 242, 245]
  const neg = [43, 108, 176]
  const pos = [197, 48, 48]
  const target = clamped >= 0 ? pos : neg
  const k = Math.abs(clamped)
  const r = Math.round(neutral[0] + (target[0] - neutral[0]) * k)
  const g = Math.round(neutral[1] + (target[1] - neutral[1]) * k)
  const b = Math.round(neutral[2] + (target[2] - neutral[2]) * k)
  return `rgb(${r},${g},${b})`
}

export default {
  name: 'WeightHeatmap',
  props: {
    heatmap: {
      type: Object,
      required: true,
    },
  },
  emits: ['edit-cell'],
  setup(props, { emit }) {
    const canvasRef = ref(null)
    const hoverCell = ref(null)
    const editingCell = ref(null)
    const editValue = ref(0)

    // 计算合适的单元格像素尺寸，使热图在侧栏宽度（~310px）内清晰可读
    const cellSize = computed(() => {
      const cols = props.heatmap.cols || 1
      const rows = props.heatmap.rows || 1
      const maxDim = Math.max(cols, rows)
      if (maxDim <= 8) return 24
      if (maxDim <= 16) return 16
      if (maxDim <= 32) return 9
      return 5
    })
    const canvasW = computed(() => Math.max(24, (props.heatmap.cols || 1) * cellSize.value))
    const canvasH = computed(() => Math.max(24, (props.heatmap.rows || 1) * cellSize.value))

    const draw = () => {
      const canvas = canvasRef.value
      if (!canvas) return
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      const { rows, cols, values, maxAbs } = props.heatmap
      const s = cellSize.value
      const denom = maxAbs > 1e-12 ? maxAbs : 1
      ctx.clearRect(0, 0, canvas.width, canvas.height)
      for (let r = 0; r < rows; r += 1) {
        for (let c = 0; c < cols; c += 1) {
          const val = values[r * cols + c]
          ctx.fillStyle = divergingColor(val / denom)
          ctx.fillRect(c * s, r * s, s, s)
          if (s >= 8) {
            ctx.strokeStyle = 'rgba(0,0,0,0.08)'
            ctx.lineWidth = 0.5
            ctx.strokeRect(c * s, r * s, s, s)
          }
        }
      }
      // 高亮当前悬停或正在编辑的格子
      const mark = editingCell.value || hoverCell.value
      if (mark && mark.r < rows && mark.c < cols) {
        ctx.strokeStyle = '#111827'
        ctx.lineWidth = 1.5
        ctx.strokeRect(mark.c * s + 0.5, mark.r * s + 0.5, s - 1, s - 1)
      }
    }

    const cellFromEvent = (e) => {
      const canvas = canvasRef.value
      if (!canvas) return null
      const rect = canvas.getBoundingClientRect()
      const scaleX = canvas.width / (rect.width || 1)
      const scaleY = canvas.height / (rect.height || 1)
      const x = (e.clientX - rect.left) * scaleX
      const y = (e.clientY - rect.top) * scaleY
      const s = cellSize.value
      const c = Math.floor(x / s)
      const r = Math.floor(y / s)
      if (r < 0 || r >= props.heatmap.rows || c < 0 || c >= props.heatmap.cols) return null
      const val = props.heatmap.values[r * props.heatmap.cols + c]
      const index = r * props.heatmap.totalCols + c
      return { r, c, val, index }
    }

    const onMouseMove = (e) => {
      hoverCell.value = cellFromEvent(e)
      draw()
    }

    const onClick = (e) => {
      const cell = cellFromEvent(e)
      if (!cell) return
      editingCell.value = cell
      editValue.value = Number(cell.val)
      draw()
    }

    const onWheel = (e) => {
      const cell = cellFromEvent(e)
      if (!cell) return
      const dir = e.deltaY < 0 ? 1 : -1
      const cur = Number(cell.val)
      const next = Math.abs(cur) < 1e-9
        ? dir * 0.01
        : cur * (1 + dir * 0.1)
      const rounded = Math.round(next * 1e6) / 1e6
      emit('edit-cell', { index: cell.index, value: rounded })
    }

    const applyEdit = () => {
      if (!editingCell.value || !Number.isFinite(editValue.value)) return
      emit('edit-cell', { index: editingCell.value.index, value: editValue.value })
      editingCell.value = null
    }

    const formatVal = (v) => (v === null || v === undefined ? '-' : Math.round(v * 1e4) / 1e4)

    watch(() => props.heatmap, () => {
      editingCell.value = null
      hoverCell.value = null
      nextTick(draw)
    }, { deep: false })

    onMounted(() => nextTick(draw))

    return {
      canvasRef,
      canvasW,
      canvasH,
      hoverCell,
      editingCell,
      editValue,
      onMouseMove,
      onClick,
      onWheel,
      applyEdit,
      formatVal,
      t,
    }
  },
}
</script>

<style scoped>
.weight-heatmap {
  margin: 6px 0 8px;
}

.hm-truncated {
  font-size: 11px;
  color: var(--sv-warning, #b7791f);
  margin-bottom: 4px;
}

.hm-canvas-wrap {
  max-width: 100%;
  overflow: auto;
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  background: var(--sv-bg-input);
  padding: 4px;
  display: inline-block;
}

.hm-canvas {
  display: block;
  cursor: crosshair;
  image-rendering: pixelated;
}

.hm-status {
  margin-top: 4px;
  font-size: 11px;
  color: var(--sv-text-secondary);
  min-height: 16px;
}

.hm-coord {
  font-family: var(--sv-font-mono);
  color: var(--sv-text-primary);
}

.hm-editor {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 6px;
  flex-wrap: wrap;
}

.hm-editor-label {
  font-family: var(--sv-font-mono);
  font-size: 12px;
  color: var(--sv-text-regular);
}

.hm-editor-input {
  width: 120px;
}
</style>
