<template>
  <!-- 嵌入式兼容性报告面板（挂载于右侧栏“兼容性”标签；兼容性报告的逻辑所在，
       服务端错误与不支持原因继续走 tServer(code, params) 双语渲染）。 -->
  <div class="compat-panel">
    <div v-if="!doc" class="compat-empty">{{ t('msg.loadFirst') }}</div>

    <template v-else>
      <div class="compat-toolbar">
        <label class="compat-label">{{ t('compat.target') }}</label>
        <el-select v-model="selectedTarget" size="small" class="compat-select">
          <el-option
            v-for="item in targets"
            :key="item.name"
            :value="item.name"
            :label="item.archived ? `${item.label}（${t('compat.archived')}）` : item.label"
          />
        </el-select>
      </div>

      <div class="compat-status-row">
        <el-tag :type="sourceMode === 'live' ? 'success' : 'info'" size="small">
          {{ sourceMode === 'live' ? t('compat.sourceLive') : t(sourceBasis === 'measured' ? 'compat.sourceMeasured' : 'compat.sourceStatic') }}
        </el-tag>
        <span v-if="loading" class="compat-loading">{{ t('compat.checking') }}</span>
      </div>

      <div v-if="targetDesc" class="compat-note">{{ targetDesc }}</div>
      <div v-if="targetSpec && targetSpec.notes" class="compat-note">
        {{ targetSpec.notes }}
      </div>
      <div v-if="targetSpec && targetSpec.measuredNote" class="compat-note">
        {{ targetSpec.measuredNote }}
      </div>

      <div v-if="liveError" class="compat-error">
        {{ liveError }}
      </div>

      <div class="compat-summary">
        <span class="sum-ok">{{ t('compat.summarySupported', { n: supportedCount }) }}</span>
        <span class="sum-sep">/</span>
        <span class="sum-bad" :class="{ zero: unsupportedCount === 0 }">
          {{ t('compat.summaryUnsupported', { n: unsupportedCount }) }}
        </span>
      </div>

      <div class="compat-table-wrap">
        <el-table :data="rows" size="small" border stripe>
          <el-table-column prop="node" :label="t('compat.colNode')" min-width="110" show-overflow-tooltip />
          <el-table-column prop="type" :label="t('compat.colType')" width="96" show-overflow-tooltip />
          <el-table-column :label="t('compat.colSupport')" width="88" align="center">
            <template #default="{ row }">
              <el-tag :type="row.supported ? (row.condition ? 'warning' : 'success') : 'danger'" size="small">
                {{ row.supported ? (row.condition ? t('compat.conditional') : t('compat.yes')) : t('compat.no') }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column v-if="hasConditional" prop="condition" :label="t('compat.colCondition')" min-width="140" />
        </el-table>
      </div>

      <div class="compat-footer">
        <el-button size="small" type="primary" plain @click="$emit('open-snippet', selectedTarget)">
          {{ t('compat.viewSnippet') }}
        </el-button>
      </div>
    </template>
  </div>
</template>

<script>
import { ref, computed, watch } from 'vue'
import { NIR_TARGETS, checkTargetSupport, getNirTarget } from '../../core/nir/compat.js'
import { t, tOr, tServer } from '../../i18n/index.js'
import { useService } from '../../app/context.js'

function collectNodeTypes(doc) {
  const map = new Map()
  const walk = (graph, prefix) => {
    for (const [name, node] of Object.entries(graph.children || {})) {
      const path = prefix ? `${prefix}.${name}` : name
      map.set(path, node && node.type ? node.type : '(missing)')
      if (node && node.type === 'NIRGraph') walk(node, path)
    }
  }
  if (doc && doc.graph) walk(doc.graph, '')
  return map
}

export default {
  name: 'CompatPanel',
  props: {
    active: { type: Boolean, default: false },
  },
  emits: ['open-snippet'],
  setup(props) {
    const documentService = useService('document')
    const sim = useService('simulation')
    const doc = documentService.doc
    const simClient = sim.client
    const simStatus = sim.status
    const simBackends = sim.backends

    const selectedTarget = ref(NIR_TARGETS[0].name)
    const loading = ref(false)
    const liveResult = ref(null)
    const liveError = ref('')

    const targetSpec = computed(() => getNirTarget(selectedTarget.value))
    const targetDesc = computed(() => tOr(`compat.targetDesc.${selectedTarget.value}`, ''))

    const isBackendLive = computed(() => {
      if (simStatus.value !== 'online' || !simClient.value) return false
      return (simBackends.value || []).some(
        (b) => b && b.name === selectedTarget.value && b.installed
      )
    })

    const sourceMode = computed(() => (isBackendLive.value && liveResult.value ? 'live' : 'static'))

    const runCheck = async () => {
      liveResult.value = null
      liveError.value = ''
      if (!props.active || !doc.value) return
      if (!isBackendLive.value) return
      loading.value = true
      try {
        liveResult.value = await sim.check(doc.value, selectedTarget.value)
        if (liveResult.value && (liveResult.value.error || liveResult.value.errorCode)) {
          liveError.value = tServer(
            liveResult.value.errorCode,
            liveResult.value.errorParams,
            liveResult.value.error ? String(liveResult.value.error) : ''
          )
        }
      } catch (e) {
        liveError.value = e && e.message ? e.message : t('compat.liveFailed')
        liveResult.value = null
      } finally {
        loading.value = false
      }
    }

    watch(() => [props.active, doc.value, selectedTarget.value, simStatus.value], () => {
      if (props.active) runCheck()
    }, { immediate: true })

    const effectiveResult = computed(() => {
      if (!doc.value) return { ok: true, supported: [], unsupported: [] }
      if (sourceMode.value === 'live' && liveResult.value) return liveResult.value
      return checkTargetSupport(doc.value, selectedTarget.value)
    })

    const rows = computed(() => {
      if (!doc.value) return []
      const typeMap = collectNodeTypes(doc.value)
      const res = effectiveResult.value
      const out = []
      const seen = new Set()
      for (const item of res.unsupported || []) {
        const node = typeof item === 'string' ? item : item.node
        const type = (typeof item === 'object' && item.type) ? item.type : (typeMap.get(node) || '-')
        const condition = (typeof item === 'object')
          ? tServer(item.reason_code, item.reason_params, item.reason || '')
          : ''
        seen.add(node)
        out.push({ node, type, supported: false, condition })
      }
      const condMap = new Map((res.conditional || []).map((c) => [c.node, c.condition]))
      for (const node of res.supported || []) {
        if (seen.has(node)) continue
        out.push({ node, type: typeMap.get(node) || '-', supported: true, condition: condMap.get(node) || '' })
      }
      return out
    })

    const sourceBasis = computed(() => {
      if (sourceMode.value === 'live') return 'measured'
      const spec = targetSpec.value
      return spec && spec.measured ? 'measured' : 'docs'
    })
    const hasConditional = computed(() => rows.value.some((r) => r.condition))
    const supportedCount = computed(() => rows.value.filter((r) => r.supported).length)
    const unsupportedCount = computed(() => rows.value.filter((r) => !r.supported).length)

    return {
      doc,
      targets: NIR_TARGETS,
      selectedTarget,
      targetSpec,
      targetDesc,
      loading,
      liveError,
      sourceMode,
      sourceBasis,
      hasConditional,
      rows,
      supportedCount,
      unsupportedCount,
      t,
    }
  },
}
</script>

<style scoped>
.compat-panel {
  padding: 12px 14px 18px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}

.compat-empty {
  font-size: 13px;
  color: var(--sv-text-muted);
  padding: 20px 4px;
  text-align: center;
}

.compat-toolbar {
  display: flex;
  align-items: center;
  gap: 8px;
}

.compat-label {
  font-size: 12px;
  color: var(--sv-text-secondary);
  flex: none;
}

.compat-select {
  flex: 1 1 auto;
  min-width: 0;
}

.compat-status-row {
  display: flex;
  align-items: center;
  gap: 8px;
}

.compat-loading {
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.compat-note {
  font-size: 12px;
  color: var(--sv-text-secondary);
  line-height: 1.5;
}

.compat-error {
  font-size: 12px;
  color: var(--sv-danger);
}

.compat-summary {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 600;
}

.sum-ok {
  color: var(--sv-success-bright);
}

.sum-bad {
  color: var(--sv-danger);
}

.sum-bad.zero {
  color: var(--sv-text-secondary);
}

.sum-sep {
  color: var(--sv-text-secondary);
}

.compat-table-wrap {
  min-width: 0;
  overflow-x: auto;
}

.compat-footer {
  margin-top: 4px;
  display: flex;
  justify-content: flex-end;
}
</style>
