<template>
  <!-- 后端对比表：行 = 有记录的节点，列 = 本页参考（JS 引擎）+ 各后端；
       单元格 = 相对本页参考的最大偏差 max|a−b|/(max(1,max|b|))，3 位有效数字，
       超过阈值（可调，默认 1e-3）高亮；底部导出 TSV。 -->
  <div class="backend-compare">
    <div class="compare-head">
      <span class="compare-title">{{ t('sim.compareTitle') }}</span>
      <label class="compare-threshold">
        <span>{{ t('sim.compareThreshold') }}</span>
        <el-input-number
          :model-value="threshold"
          size="small"
          :step="1e-3"
          :min="0"
          :precision="6"
          :controls="false"
          class="compare-threshold-input"
          @update:model-value="(v) => $emit('update:threshold', v)"
        />
      </label>
    </div>

    <div v-if="!hasCompare" class="compare-hint">{{ t('sim.compareEmpty') }}</div>

    <div v-else class="compare-table-wrap">
      <table class="compare-table">
        <thead>
          <tr>
            <th class="col-node">{{ t('sim.compareNodeCol') }}</th>
            <th>{{ t('sim.compareRef') }}</th>
            <th v-for="run in backendRuns" :key="run.backend">{{ run.backend }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in rows" :key="row.name">
            <td class="col-node">{{ row.name }}</td>
            <td class="cell-ref">—</td>
            <td
              v-for="run in backendRuns"
              :key="run.backend"
              :class="{ 'cell-over': isOver(row.devs[run.backend]) }"
              :title="isOver(row.devs[run.backend]) ? t('sim.compareExceeds', { threshold: thresholdText }) : ''"
            >{{ cellText(row.devs[run.backend]) }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="hasCompare" class="compare-actions">
      <el-button size="small" @click="exportTsv">{{ t('sim.compareExport') }}</el-button>
    </div>
  </div>
</template>

<script>
/**
 * BackendCompare：多后端结果与本页参考（JS 引擎）结果的逐节点偏差对比表。
 *  - 偏差定义 max|a−b| / max(1, max|b|)（a = 后端输出，b = 本页参考输出），
 *    展示保留 3 位有效数字；形状不一致显示"形状不一致"，缺记录显示"无记录"；
 *  - 阈值从 App 层传入（BackendCompare 只发 update:threshold——同一阈值也驱动
 *    画布的偏差虚线框，所以状态上提）；
 *  - 导出 TSV：首列节点名，其后一列参考（恒为 ref 占位），再每后端一列偏差。
 */
import { computed } from 'vue'
import { ElMessage } from 'element-plus'
import { t } from '../../i18n/index.js'
import { relativeDeviation } from './analysis.js'
import { format3Sig } from '../../io/simFormat.js'

export default {
  name: 'BackendCompare',
  props: {
    // 本页参考结果 { dt, steps, records }（null = 还没在本页跑过）
    localResult: { type: Object, default: null },
    // 各后端结果 [{ backend, result }]（result 形态同 localResult）
    backendRuns: { type: Array, default: () => [] },
    // 偏差高亮阈值（状态在 App 层：画布虚线框与这里共用）
    threshold: { type: Number, default: 1e-3 },
  },
  emits: ['update:threshold'],
  setup(props) {
    // 行 = 本页参考 ∪ 各后端里出现过记录的节点（先参考的顺序，再补后端独有节点）
    const rows = computed(() => {
      if (!props.localResult || !props.localResult.records) return []
      const names = [...Object.keys(props.localResult.records)]
      for (const run of props.backendRuns) {
        if (!run || !run.result || !run.result.records) continue
        for (const name of Object.keys(run.result.records)) {
          if (!names.includes(name)) names.push(name)
        }
      }
      return names.map((name) => {
        const refRec = props.localResult.records[name]
        const devs = {}
        for (const run of props.backendRuns) {
          if (!run || !run.backend) continue
          const rec = run.result && run.result.records ? run.result.records[name] : null
          // rec 缺记录 -> null（显示"无记录"）；形状不一致 -> NaN（显示"形状不一致"）
          devs[run.backend] = rec ? relativeDeviation(rec.output, refRec && refRec.output) : null
        }
        return { name, devs }
      })
    })

    const hasCompare = computed(() => rows.value.length > 0 && props.backendRuns.length > 0)

    const isOver = (dev) => Number.isFinite(dev) && dev > (Number(props.threshold) || 0)

    const cellText = (dev) => {
      if (dev === null || dev === undefined) return t('sim.compareNoRecord')
      if (!Number.isFinite(dev)) return t('sim.compareShapeMismatch')
      return format3Sig(dev)
    }

    // 阈值提示里也按 3 位有效数字展示
    const thresholdText = computed(() => format3Sig(Number(props.threshold) || 0))

    /** 导出对比表 TSV（下载；单元格与表格同口径，缺记录/形状不一致留空） */
    const exportTsv = () => {
      const header = [t('sim.compareNodeCol'), t('sim.compareRef'), ...props.backendRuns.map((r) => r.backend)]
      const lines = [header.join('\t')]
      for (const row of rows.value) {
        const cells = [row.name, 'ref']
        for (const run of props.backendRuns) {
          const dev = row.devs[run.backend]
          cells.push(Number.isFinite(dev) ? format3Sig(dev) : '')
        }
        lines.push(cells.join('\t'))
      }
      const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/tab-separated-values' })
      const link = document.createElement('a')
      link.download = 'sim_backend_compare.tsv'
      link.href = URL.createObjectURL(blob)
      link.click()
      URL.revokeObjectURL(link.href)
      ElMessage.success(t('sim.compareExported'))
    }

    return {
      rows,
      hasCompare,
      isOver,
      cellText,
      thresholdText,
      exportTsv,
      t,
    }
  },
}
</script>

<style scoped>
.backend-compare {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}

.compare-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.compare-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

.compare-threshold {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.compare-threshold-input {
  width: 110px;
}

.compare-hint {
  font-size: 12px;
  color: var(--sv-text-muted, var(--sv-text-secondary));
  padding: 4px 0;
}

.compare-table-wrap {
  max-height: 260px;
  overflow: auto;
  border: 1px solid var(--sv-border-weak);
  border-radius: var(--sv-radius-sm);
  min-width: 0;
}

.compare-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  font-family: var(--sv-font-mono);
}

.compare-table th,
.compare-table td {
  padding: 4px 8px;
  text-align: right;
  border-bottom: 1px solid var(--sv-border-weak);
  white-space: nowrap;
}

.compare-table th {
  position: sticky;
  top: 0;
  background: var(--sv-bg-panel);
  color: var(--sv-text-secondary);
  font-weight: 600;
}

.compare-table .col-node {
  text-align: left;
  max-width: 160px;
  overflow: hidden;
  text-overflow: ellipsis;
  color: var(--sv-text-regular);
}

.compare-table .cell-ref {
  color: var(--sv-text-muted, var(--sv-text-secondary));
}

/* 超过偏差阈值的单元格：红底高亮（深色主题下用半透明红衬底） */
.compare-table .cell-over {
  background: rgba(247, 89, 81, 0.22);
  color: var(--sv-danger);
  font-weight: 600;
}

.compare-actions {
  display: flex;
  justify-content: flex-end;
}
</style>
