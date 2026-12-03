<template>
  <!-- 顶栏：fixed 48px，z-index 1500（高于编辑器浮层 1400、低于弹窗）。
       editor 线按 ComfyUI 风格精简：左区 = 品牌按钮 + 当前文件名（未保存带标记），
       中区留空，右区只有「本页运行」「在所选后端运行」两个主按钮（其余入口收进左侧工具栏）；
       NWB / EEG / 主页保持既有工具区 + 配置菜单不变。 -->
  <div class="app-topbar" :class="{ 'is-editor': route === ROUTE_EDITOR }">
    <div class="tb-left">
      <button class="tb-brand" :title="t('menu.home')" @click="$emit('switch-route', ROUTE_HOME)">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" class="tb-brand-logo">
          <!-- 品牌 logo：动作电位波形（与 public/logo.svg 同款，内联以便 currentColor 联动主题） -->
          <path d="M 2 14 H 8 L 11.5 4 L 14 17 L 16.5 14 H 22" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <span class="tb-brand-text">Spike Vis</span>
      </button>

      <!-- 编辑器工作流文件名 + 未保存标记 + ONNX 来源徽标 -->
      <template v-if="route === ROUTE_EDITOR">
        <span class="tb-slash">/</span>
        <span class="tb-file" :class="{ 'is-empty': !fileName }" :title="fileName || t('shell.untitled')">
          <span class="tb-file-name">{{ fileName || t('shell.untitled') }}</span>
          <span v-if="isDirty" class="tb-dirty" :title="t('shell.unsaved')">*</span>
        </span>
        <span v-if="onnxSource" class="tb-badge">{{ t('status.onnxSource') }}</span>
      </template>
    </div>

    <div class="tb-right">
      <!-- 编辑器线：右侧只有两个主运行按钮（运行中进 loading 并可取消） -->
      <template v-if="route === ROUTE_EDITOR">
        <div class="tb-run-group">
          <button
            class="tb-run-btn tb-run-local"
            :class="{ 'is-loading': simRunningLocal }"
            :disabled="!hasDoc || simRunningLocal"
            :title="!hasDoc ? t('msg.loadFirst') : t('shell.runLocalBtn')"
            data-top-action="run-local"
            @click="$emit('run-local')"
          >
            <Loader2 v-if="simRunningLocal" :size="15" :stroke-width="2.2" class="tb-spin" />
            <Play v-else :size="15" :stroke-width="2.2" />
            <span>{{ t('shell.runLocalBtn') }}</span>
          </button>
          <button
            v-if="simRunningLocal"
            class="tb-cancel-btn"
            :title="t('common.cancel')"
            data-top-action="cancel-local"
            @click="$emit('cancel-local')"
          >
            <Square :size="13" :stroke-width="2.2" />
            <span>{{ t('common.cancel') }}</span>
          </button>
        </div>

        <div
          class="tb-run-group"
          @click="onBackendGroupClick"
        >
          <button
            class="tb-run-btn tb-run-backend"
            :class="{ 'is-loading': simRunningBackend }"
            :disabled="!hasDoc || !simOnline || simSelectedBackends === 0 || simRunningBackend"
            :title="backendRunTooltip"
            data-top-action="run-backends"
            @click.stop="$emit('run-backends')"
          >
            <Loader2 v-if="simRunningBackend" :size="15" :stroke-width="2.2" class="tb-spin" />
            <Cpu v-else :size="15" :stroke-width="2.1" />
            <span>{{ backendRunLabel }}</span>
          </button>
          <button
            v-if="simRunningBackend"
            class="tb-cancel-btn"
            :title="t('common.cancel')"
            data-top-action="cancel-backends"
            @click.stop="$emit('cancel-backends')"
          >
            <Square :size="13" :stroke-width="2.2" />
            <span>{{ t('common.cancel') }}</span>
          </button>
        </div>
      </template>

      <!-- 非编辑器线（NWB / EEG / 主页）：保持既有工具区 + 齿轮配置菜单 -->
      <template v-else>
        <template v-if="toolbarItems.length > 0">
          <button
            v-for="item in toolbarItems"
            :key="item.key"
            class="tb-tool"
            :class="{ 'tb-tool-active': item.active }"
            :disabled="item.disabled"
            :title="item.title"
            @click="onToolClick(item)"
          >
            <component :is="item.icon" :size="18" :stroke-width="2" class="tb-icon" />
            <span>{{ item.text }}</span>
          </button>
          <div class="tb-divider" />
        </template>

        <el-dropdown trigger="click" popper-class="tb-config-popper" @command="onConfigCommand">
          <button class="tb-tool" :title="t('menu.config')">
            <Settings :size="18" :stroke-width="2" class="tb-icon" />
            <span>{{ t('menu.config') }}</span>
          </button>
          <template #dropdown>
            <el-dropdown-menu>
              <el-dropdown-item command="open-file">
                <span class="tb-dd-label">{{ t('menu.openFile') }}</span>
                <span class="tb-dd-keys">Ctrl+O</span>
              </el-dropdown-item>
              <el-dropdown-item command="toggle-language">
                <span class="tb-dd-label">{{ t('menu.language') }}</span>
              </el-dropdown-item>
              <el-dropdown-item command="docs" divided>
                <span class="tb-dd-label">{{ t('menu.docs') }}</span>
                <span class="tb-dd-keys">?</span>
              </el-dropdown-item>
            </el-dropdown-menu>
          </template>
        </el-dropdown>
      </template>
    </div>

    <!-- 服务未连接时的内联提示条（非弹窗）：在编辑器线、访客点了后端运行按钮时展示 -->
    <div
      v-if="showOfflineBar"
      class="tb-offline-strip"
      data-offline-hint="true"
    >
      <span class="tb-offline-dot" />
      <span class="tb-offline-text">{{ t('shell.offlineInlineHint') }}</span>
      <code class="tb-offline-cmd">{{ t('shell.offlineInlineCmd') }}</code>
      <button type="button" class="tb-offline-action" @click="copyOfflineCmd">
        {{ cmdCopied ? t('shell.cmdCopied') : t('shell.copyCmd') }}
      </button>
      <button type="button" class="tb-offline-action is-link" @click="$emit('open-sim-panel')">
        {{ t('shell.openSimPanel') }}
      </button>
      <button type="button" class="tb-offline-close" :title="t('common.close')" @click="offlineDismissed = true">
        <X :size="13" :stroke-width="2" />
      </button>
    </div>

    <!-- 隐藏的统一文件输入：选中原始 File 交 App 的 openFileAuto 按类型路由（与拖入同一管线） -->
    <input
      ref="fileInput"
      type="file"
      accept=".nir,.nwb,.hdf5,.h5,.edf,.bdf,.rec,.onnx"
      style="display: none"
      @change="handleFileSelect"
    />
  </div>
</template>

<script>
/**
 * AppTopBar：全局顶栏。
 *  - editor 线：左侧产品名 + 当前文件名（未保存带 * 标记），中间留空，右侧仅保留
 *    「本页运行」「在所选后端运行」两个主按钮；运行中进入 loading 并可取消；
 *    服务未连接时在顶栏右下方给一条内联提示（含一行启动命令，非弹窗）。
 *  - NWB / EEG / 主页：保持既有 ROUTE_TOOLBARS 工具区 + 齿轮配置菜单。
 */
import { t, locale, setLocale } from '../i18n/index.js'
import { ROUTE_EDITOR, ROUTE_NWB, ROUTE_EDF, ROUTE_HOME } from '../io/fileRouter.js'
import { Download, Settings, Play, Cpu, Loader2, Square, X } from 'lucide-vue-next'

const ICONS = {
  download: Download,
  config: Settings,
}

const ROUTE_TOOLBARS = {
  [ROUTE_EDITOR]: [],
  [ROUTE_NWB]: [
    { emit: 'export-data', icon: ICONS.download, text: (vm) => vm.t('menu.exportLabels'), keys: 'Ctrl+S', disabled: (vm) => !vm.hasDataFile },
  ],
  [ROUTE_EDF]: [
    { emit: 'export-data', icon: ICONS.download, text: (vm) => vm.t('menu.exportEvents'), keys: 'Ctrl+S', disabled: (vm) => !vm.hasDataFile },
  ],
  [ROUTE_HOME]: [],
}

export default {
  name: 'AppTopBar',
  components: {
    Settings,
    Play,
    Cpu,
    Loader2,
    Square,
    X,
  },
  props: {
    route: { type: String, default: ROUTE_HOME },
    hasDoc: { type: Boolean, default: false },
    fileName: { type: String, default: '' },
    isDirty: { type: Boolean, default: false },
    hasDataFile: { type: Boolean, default: false },
    onnxSource: { type: Boolean, default: false },
    simStatus: { type: String, default: 'off' },
    simOnline: { type: Boolean, default: false },
    simSelectedBackends: { type: Number, default: 0 },
    simRunningLocal: { type: Boolean, default: false },
    simRunningBackend: { type: Boolean, default: false },
  },
  emits: [
    'switch-route',
    'open-file',
    'show-docs',
    'export-data',
    'run-local',
    'cancel-local',
    'run-backends',
    'cancel-backends',
    'open-sim-panel',
  ],
  data() {
    return {
      offlineDismissed: false,
      offlineForced: false,
      cmdCopied: false,
    }
  },
  watch: {
    simOnline(online) {
      if (online) {
        this.offlineForced = false
        this.offlineDismissed = false
      }
    },
  },
  computed: {
    ROUTE_HOME() {
      return ROUTE_HOME
    },
    ROUTE_EDITOR() {
      return ROUTE_EDITOR
    },
    toolbarItems() {
      const entries = ROUTE_TOOLBARS[this.route] || []
      return entries.map((entry, i) => {
        const text = entry.text(this)
        return {
          key: `${entry.emit}:${i}`,
          icon: entry.icon,
          text,
          title: entry.keys ? `${text}（${entry.keys}）` : text,
          disabled: entry.disabled ? entry.disabled(this) : false,
          active: entry.active ? entry.active(this) : false,
          entry,
        }
      })
    },
    backendRunLabel() {
      if (this.simOnline && this.simSelectedBackends > 0) {
        return t('shell.runBackendsCount', { n: this.simSelectedBackends })
      }
      return t('shell.runBackendsBtn')
    },
    backendRunTooltip() {
      if (!this.hasDoc) return t('msg.loadFirst')
      if (!this.simOnline) return `${t('shell.offlineInlineTitle')} — ${t('shell.offlineInlineCmd')}`
      if (this.simSelectedBackends === 0) return t('sim.pickBackend')
      return t('shell.runBackendsBtn')
    },
    showOfflineBar() {
      if (this.route !== ROUTE_EDITOR) return false
      if (this.simOnline || this.simStatus === 'online' || this.simStatus === 'connecting') return false
      // 没有服务时本页运行照常可用，所以不主动弹条；只在访客点了后端按钮后出现
      return this.offlineForced && !this.offlineDismissed
    },
  },
  methods: {
    t,
    onToolClick(item) {
      if (item.disabled) return
      this.$emit(item.entry.emit)
    },
    onBackendGroupClick() {
      if (!this.simOnline && this.simStatus !== 'online' && this.simStatus !== 'connecting') {
        this.offlineDismissed = false
        this.offlineForced = true
      }
    },
    async copyOfflineCmd() {
      const cmd = t('shell.offlineInlineCmd')
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(cmd)
        }
        this.cmdCopied = true
        setTimeout(() => {
          this.cmdCopied = false
        }, 1800)
      } catch (e) {
        // 忽略剪贴板权限拒绝
      }
    },
    openFileBrowser() {
      this.$refs.fileInput.click()
    },
    handleFileSelect(event) {
      const file = event.target.files[0]
      if (file) {
        this.$emit('open-file', file)
      }
      event.target.value = ''
    },
    toggleLocale() {
      setLocale(locale.value === 'zh' ? 'en' : 'zh')
    },
    onConfigCommand(command) {
      if (command === 'open-file') this.openFileBrowser()
      else if (command === 'toggle-language') this.toggleLocale()
      else if (command === 'docs') this.$emit('show-docs')
    },
  },
}
</script>

<style scoped>
.app-topbar {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  height: 48px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 12px;
  background: var(--sv-bg-rail);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--sv-border);
  box-shadow: var(--sv-inset-highlight);
  z-index: 1500;
}

.tb-left {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.tb-right {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  flex: none;
}

.tb-brand {
  display: flex;
  align-items: center;
  gap: 8px;
  height: 34px;
  padding: 0 8px;
  background: transparent;
  border: none;
  border-radius: var(--sv-radius);
  cursor: pointer;
  color: var(--sv-text-primary);
  transition: background-color 0.15s ease;
  flex: none;
}

.tb-brand:hover {
  background: rgba(255, 255, 255, 0.07);
}

.tb-brand-logo {
  width: 22px;
  height: 22px;
  color: var(--sv-primary-hover);
  flex: none;
}

.tb-brand-text {
  font-size: 15px;
  font-weight: 700;
  white-space: nowrap;
}

.tb-slash {
  color: var(--sv-border-strong);
  font-size: 15px;
  user-select: none;
}

.tb-file {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 10px;
  border-radius: 7px;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid var(--sv-border-weak);
  color: var(--sv-text-primary);
  font-family: var(--sv-font-mono);
  font-size: 13px;
  max-width: 320px;
  min-width: 0;
}

.tb-file.is-empty {
  color: var(--sv-text-muted);
  font-family: var(--sv-font);
}

.tb-file-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.tb-dirty {
  color: var(--sv-warning-bright);
  font-weight: 700;
  font-size: 15px;
  line-height: 1;
  flex: none;
}

.tb-badge {
  display: inline-flex;
  align-items: center;
  height: 22px;
  padding: 0 9px;
  border: 1px solid rgba(49, 185, 244, 0.55);
  border-radius: 999px;
  background: rgba(11, 140, 233, 0.12);
  color: var(--sv-primary-hover);
  font-family: var(--sv-font);
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
  flex: none;
}

/* 编辑器线主运行按钮（ComfyUI 扁平圆角） */
.tb-run-group {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.tb-run-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 32px;
  padding: 0 13px;
  border-radius: 8px;
  font-family: var(--sv-font);
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
  transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease, opacity 0.14s ease;
}

.tb-run-local {
  background: rgba(11, 140, 233, 0.16);
  border: 1px solid rgba(49, 185, 244, 0.5);
  color: var(--sv-primary-hover);
}

.tb-run-local:hover:not(:disabled) {
  background: rgba(11, 140, 233, 0.28);
  border-color: var(--sv-primary-hover);
  color: var(--sv-text-primary);
}

.tb-run-backend {
  background: var(--sv-primary);
  border: 1px solid var(--sv-primary);
  color: #071928;
}

.tb-run-backend:hover:not(:disabled) {
  background: var(--sv-primary-hover);
  border-color: var(--sv-primary-hover);
  color: #071928;
}

.tb-run-btn:disabled {
  background: rgba(255, 255, 255, 0.04);
  border-color: var(--sv-border);
  color: var(--sv-text-muted);
  cursor: not-allowed;
  opacity: 0.72;
}

.tb-cancel-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  height: 32px;
  padding: 0 10px;
  border-radius: 8px;
  border: 1px solid rgba(247, 89, 81, 0.55);
  background: rgba(247, 89, 81, 0.15);
  color: var(--sv-danger);
  font-family: var(--sv-font);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}

.tb-cancel-btn:hover {
  background: rgba(247, 89, 81, 0.25);
  color: var(--sv-text-primary);
}

.tb-spin {
  animation: sv-spin 1s linear infinite;
}

@keyframes sv-spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

/* 服务未连接内联提示条（顶栏右下方，非弹窗） */
.tb-offline-strip {
  position: fixed;
  top: 54px;
  right: 12px;
  z-index: 1450;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  max-width: calc(100vw - 80px);
  flex-wrap: wrap;
  background: var(--sv-bg-panel-glass);
  backdrop-filter: blur(10px);
  border: 1px solid var(--sv-border-strong);
  border-radius: 8px;
  box-shadow: var(--sv-shadow-pop);
  font-size: 12px;
  color: var(--sv-text-regular);
}

.tb-offline-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--sv-warning-bright);
  flex: none;
}

.tb-offline-text {
  color: var(--sv-text-secondary);
}

.tb-offline-cmd {
  font-family: var(--sv-font-mono);
  font-size: 12px;
  color: var(--sv-primary-hover);
  background: rgba(0, 0, 0, 0.35);
  border: 1px solid var(--sv-border);
  border-radius: 5px;
  padding: 2px 7px;
  user-select: all;
}

.tb-offline-action {
  border: 1px solid var(--sv-border-strong);
  border-radius: 6px;
  background: rgba(255, 255, 255, 0.05);
  color: var(--sv-text-regular);
  font-family: var(--sv-font);
  font-size: 11px;
  padding: 2px 8px;
  cursor: pointer;
}

.tb-offline-action:hover {
  border-color: var(--sv-primary);
  color: var(--sv-primary-hover);
}

.tb-offline-action.is-link {
  border-color: rgba(49, 185, 244, 0.4);
  color: var(--sv-primary-hover);
}

.tb-offline-close {
  border: none;
  background: transparent;
  color: var(--sv-text-muted);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  padding: 2px;
  border-radius: 4px;
}

.tb-offline-close:hover {
  color: var(--sv-text-primary);
  background: rgba(255, 255, 255, 0.08);
}

/* 非编辑器线工具按钮 */
.tb-tool {
  display: flex;
  align-items: center;
  gap: 6px;
  height: 32px;
  padding: 0 10px;
  background: transparent;
  border: 1px solid transparent;
  border-radius: var(--sv-radius);
  cursor: pointer;
  color: var(--sv-text-regular);
  font-family: var(--sv-font);
  font-size: 14px;
  white-space: nowrap;
  transition: background-color 0.15s ease, color 0.15s ease;
}

.tb-tool:hover {
  background: var(--sv-bg-node-hover);
  color: var(--sv-text-primary);
}

.tb-tool-active {
  background: var(--sv-bg-node-hover);
  border-color: var(--sv-primary);
  color: var(--sv-primary-hover);
}

.tb-tool:disabled {
  opacity: 0.45;
  cursor: not-allowed;
  background: transparent;
  color: var(--sv-text-regular);
}

.tb-icon {
  width: 18px;
  height: 18px;
  flex: none;
  color: var(--sv-text-secondary);
}

.tb-tool:hover .tb-icon,
.tb-tool-active .tb-icon {
  color: var(--sv-primary-hover);
}

.tb-divider {
  width: 1px;
  height: 20px;
  background: var(--sv-border-strong);
  margin: 0 4px;
  flex: none;
}

@media (max-width: 900px) {
  .tb-tool span {
    display: none;
  }
  .tb-tool {
    padding: 0 8px;
  }
  .tb-badge {
    display: none;
  }
}
</style>

<style>
.tb-config-popper.el-dropdown__popper {
  background: var(--sv-bg-overlay);
  border: 1px solid var(--sv-border-strong);
  box-shadow: var(--sv-shadow-pop);
  border-radius: var(--sv-radius);
}
.tb-config-popper .el-dropdown-menu {
  background: transparent;
  padding: 4px;
  min-width: 200px;
}
.tb-config-popper .el-dropdown-menu__item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  color: var(--sv-text-regular);
  border-radius: var(--sv-radius-sm);
  padding: 7px 10px;
  font-family: var(--sv-font);
  font-size: 14px;
}
.tb-config-popper .el-dropdown-menu__item:not(.is-disabled):hover,
.tb-config-popper .el-dropdown-menu__item:not(.is-disabled):focus {
  background: var(--sv-bg-node-hover);
  color: var(--sv-text-primary);
}
.tb-config-popper .tb-dd-label {
  flex: 1;
}
.tb-config-popper .tb-dd-keys {
  color: var(--sv-text-muted);
  font-family: var(--sv-font-mono);
  font-size: 12px;
}
.tb-config-popper .el-popper__arrow::before {
  border-color: var(--sv-border-strong);
  background: var(--sv-bg-overlay);
}
</style>
