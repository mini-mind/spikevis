<template>
  <el-dialog
    :model-value="visible"
    :title="t('snippet.title')"
    width="760px"
    :close-on-click-modal="true"
    @close="$emit('close')"
  >
    <div class="snippet-layout">
      <!-- 左列：目标框架列表 -->
      <div class="snippet-list">
        <button
          v-for="item in snippets"
          :key="item.target"
          class="snippet-target-btn"
          :class="{ active: item.target === activeTarget }"
          @click="activeTarget = item.target"
        >
          {{ labelOf(item.target) }}
        </button>
      </div>

      <!-- 右列：文件名替换选项 + 代码展示 + 复制 -->
      <div class="snippet-main">
        <div class="snippet-head">
          <span class="snippet-title">{{ current ? current.title : '' }}</span>
          <div class="snippet-actions">
            <el-checkbox v-if="fileName" v-model="useCurrentFile" size="small">
              {{ t('snippet.useCurrentFile', { name: fileName }) }}
            </el-checkbox>
            <el-button size="small" type="primary" @click="copyCode">
              {{ copied ? t('snippet.copied') : t('snippet.copy') }}
            </el-button>
          </div>
        </div>
        <pre class="snippet-code"><code v-html="highlightedHtml" /></pre>
      </div>
    </div>

    <template #footer>
      <el-button @click="$emit('close')">{{ t('common.close') }}</el-button>
    </template>
  </el-dialog>
</template>

<script>
import { ref, computed, watch } from 'vue'
import { NIR_SNIPPETS } from '../../io/nirSnippets.js'
import { getNirTarget } from '../../core/nir/compat.js'
import { t } from '../../i18n/index.js'

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
}

export default {
  name: 'SnippetDialog',
  props: {
    visible: { type: Boolean, default: false },
    initialTarget: { type: String, default: 'norse' },
    fileName: { type: String, default: '' },
  },
  emits: ['close'],
  setup(props) {
    const activeTarget = ref(props.initialTarget || NIR_SNIPPETS[0].target)
    const useCurrentFile = ref(false)
    const copied = ref(false)

    watch(() => props.visible, (v) => {
      if (v) {
        if (props.initialTarget && NIR_SNIPPETS.some((s) => s.target === props.initialTarget)) {
          activeTarget.value = props.initialTarget
        }
        copied.value = false
      }
    })

    const current = computed(() =>
      NIR_SNIPPETS.find((s) => s.target === activeTarget.value) || NIR_SNIPPETS[0]
    )

    const displayFileName = computed(() => {
      if (useCurrentFile.value && props.fileName) return props.fileName
      return 'model.nir'
    })

    const resolvedCode = computed(() => {
      if (!current.value) return ''
      return current.value.code.replace(/"model\.nir"/g, `"${displayFileName.value}"`)
    })

    // 高亮文件名占位符，方便用户一眼看到需要替换的位置
    const highlightedHtml = computed(() => {
      const safe = escapeHtml(resolvedCode.value)
      const targetStr = `&quot;${escapeHtml(displayFileName.value)}&quot;`
      const rawQuoted = `"${escapeHtml(displayFileName.value)}"`
      return safe
        .replace(rawQuoted, `<mark class="snippet-file-mark">${rawQuoted}</mark>`)
        .replace(targetStr, `<mark class="snippet-file-mark">${targetStr}</mark>`)
    })

    const labelOf = (target) => {
      const spec = getNirTarget(target)
      return spec ? spec.label : target
    }

    const copyCode = async () => {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(resolvedCode.value)
        } else {
          const ta = document.createElement('textarea')
          ta.value = resolvedCode.value
          document.body.appendChild(ta)
          ta.select()
          document.execCommand('copy')
          document.body.removeChild(ta)
        }
        copied.value = true
        setTimeout(() => { copied.value = false }, 1800)
      } catch (e) {
        copied.value = false
      }
    }

    return {
      snippets: NIR_SNIPPETS,
      activeTarget,
      useCurrentFile,
      copied,
      current,
      highlightedHtml,
      labelOf,
      copyCode,
      t,
    }
  },
}
</script>

<style scoped>
.snippet-layout {
  display: flex;
  gap: 12px;
  min-height: 320px;
}

.snippet-list {
  width: 140px;
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
  border-right: 1px solid var(--sv-border);
  padding-right: 10px;
}

.snippet-target-btn {
  text-align: left;
  padding: 6px 10px;
  border: 1px solid transparent;
  border-radius: var(--sv-radius);
  background: transparent;
  color: var(--sv-text-regular);
  font-size: 13px;
  cursor: pointer;
}

.snippet-target-btn:hover {
  background: var(--sv-bg-input);
}

.snippet-target-btn.active {
  background: var(--sv-bg-input);
  border-color: var(--sv-accent);
  color: var(--sv-accent);
  font-weight: 600;
}

.snippet-main {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
}

.snippet-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
  flex-wrap: wrap;
}

.snippet-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

.snippet-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

.snippet-code {
  flex: 1;
  margin: 0;
  padding: 12px;
  background: var(--sv-bg-input);
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  font-family: var(--sv-font-mono);
  font-size: 12px;
  line-height: 1.6;
  overflow: auto;
  white-space: pre;
  color: var(--sv-text-primary);
}

:deep(.snippet-file-mark) {
  background: rgba(236, 201, 75, 0.35);
  color: inherit;
  padding: 0 2px;
  border-radius: 2px;
}
</style>
