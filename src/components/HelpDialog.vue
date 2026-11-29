<template>
  <el-dialog
    v-model="dialogVisible"
    :title="t('help.title')"
    width="600px"
    :before-close="handleClose"
  >
    <div class="help-content">
      <!-- 通用段：两种模式一句话 + 自动识别一句 + 隐私说明（两种模式下都显示） -->
      <h4>{{ t('help.commonTitle') }}</h4>
      <ul>
        <li>{{ t('help.modeEditor') }}</li>
        <li>{{ t('help.modeData') }}</li>
        <li>{{ t('help.autoRoute') }}</li>
        <li class="privacy">{{ t('help.privacy') }}</li>
      </ul>

      <!-- 模式段：按当前 mode 二选一（prop 从 App 层传当前顶层模式） -->
      <template v-if="mode === 'data'">
        <h4>{{ t('help.dataTitle') }}</h4>
        <ul>
          <li>{{ t('help.dataOpen') }}</li>
          <li>{{ t('help.dataSync') }}</li>
          <li>{{ t('help.dataHotkeys') }}</li>
          <li>{{ t('help.dataNext') }}</li>
          <li>{{ t('help.dataTimeWindow') }}</li>
          <li>{{ t('help.dataExport') }}</li>
          <li>{{ t('help.dataUndo') }}</li>
        </ul>
      </template>
      <template v-else>
        <h4>{{ t('help.editorTitle') }}</h4>
        <ul>
          <li>{{ t('help.editorFiles') }}</li>
          <li>{{ t('help.editorCanvas') }}</li>
          <li>{{ t('help.editorLanguage') }}</li>
        </ul>
      </template>
    </div>

    <template #footer>
      <span class="dialog-footer">
        <el-button @click="handleClose">{{ t('common.close') }}</el-button>
      </span>
    </template>
  </el-dialog>
</template>

<script>
import { t } from '../i18n/index.js'

export default {
  name: 'HelpDialog',
  props: {
    visible: {
      type: Boolean,
      default: false
    },
    // 顶层模式：'editor' | 'data'（与 App.vue 的 mode 同源；决定显示哪段模式帮助）
    mode: {
      type: String,
      default: 'editor'
    }
  },
  emits: ['close'],
  computed: {
    dialogVisible: {
      get() {
        return this.visible
      },
      set(value) {
        if (!value) {
          this.$emit('close')
        }
      }
    }
  },
  methods: {
    t,
    handleClose() {
      this.$emit('close')
    }
  }
}
</script>

<style scoped>
.help-content {
  padding: 4px 0 0;
}

.help-content h4 {
  margin: 14px 0 8px;
  font-size: 14px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

.help-content h4:first-child {
  margin-top: 0;
}

.help-content ul {
  margin: 0;
  padding-left: 18px;
}

.help-content li {
  margin-bottom: 8px;
  line-height: 1.6;
  color: var(--sv-text-regular);
  word-break: break-word;
}

/* 隐私说明是承诺句，加强调色区分于普通操作说明 */
.help-content li.privacy {
  color: var(--sv-primary-hover);
}

.dialog-footer {
  display: flex;
  justify-content: flex-end;
}
</style>
