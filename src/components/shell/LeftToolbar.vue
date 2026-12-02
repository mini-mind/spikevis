<template>
  <!-- 左侧细图标工具栏（ComfyUI 风格，44px 宽）+ 贴着工具栏滑出的半透明抽屉。
       只管布局与事件上报，不直接引入任何功能模块文件（节点库经 #nodes 插槽传入）。 -->
  <div class="left-shell">
    <nav class="left-rail" :aria-label="t('shell.toolFile')">
      <!-- 分组 1：文件 -->
      <div class="rail-group">
        <button
          class="rail-btn"
          :class="{ active: activeDrawer === 'file' }"
          :title="t('shell.toolFile')"
          data-tool="file"
          @click="toggleDrawer('file')"
        >
          <FolderOpen :size="18" :stroke-width="1.9" />
        </button>
      </div>

      <div class="rail-sep" />

      <!-- 分组 2：编辑（撤销 / 重做 / 连线模式 / 子图与编辑抽屉） -->
      <div class="rail-group">
        <button
          class="rail-btn"
          :disabled="!canUndo"
          :title="t('shell.toolUndo')"
          data-tool="undo"
          @click="$emit('undo')"
        >
          <Undo2 :size="18" :stroke-width="1.9" />
        </button>
        <button
          class="rail-btn"
          :disabled="!canRedo"
          :title="t('shell.toolRedo')"
          data-tool="redo"
          @click="$emit('redo')"
        >
          <Redo2 :size="18" :stroke-width="1.9" />
        </button>
        <button
          class="rail-btn"
          :class="{ active: connectMode }"
          :disabled="!hasDoc"
          :title="connectMode ? t('shell.toolConnectOff') : t('shell.toolConnect')"
          data-tool="connect"
          @click="$emit('toggle-connect')"
        >
          <Cable :size="18" :stroke-width="1.9" />
        </button>
        <button
          class="rail-btn"
          :class="{ active: activeDrawer === 'edit' }"
          :title="t('shell.toolEdit')"
          data-tool="edit"
          @click="toggleDrawer('edit')"
        >
          <Layers :size="18" :stroke-width="1.9" />
        </button>
      </div>

      <div class="rail-sep" />

      <!-- 分组 3：添加节点（节点库抽屉） -->
      <div class="rail-group">
        <button
          class="rail-btn"
          :class="{ active: activeDrawer === 'nodes' }"
          :title="t('shell.toolNodes')"
          data-tool="nodes"
          @click="toggleDrawer('nodes')"
        >
          <PlusSquare :size="18" :stroke-width="1.9" />
        </button>
      </div>

      <div class="rail-sep" />

      <!-- 分组 4：仿真（切换右侧栏仿真标签） -->
      <div class="rail-group">
        <button
          class="rail-btn"
          :class="{ active: rightOpen && rightTab === 'sim' }"
          :title="t('shell.toolSim')"
          data-tool="sim"
          @click="$emit('toggle-right-tab', 'sim')"
        >
          <Activity :size="18" :stroke-width="1.9" />
        </button>
      </div>

      <div class="rail-sep" />

      <!-- 分组 5：兼容性 / 代码片段 -->
      <div class="rail-group">
        <button
          class="rail-btn"
          :class="{ active: rightOpen && rightTab === 'compat' }"
          :title="t('shell.toolCompat')"
          data-tool="compat"
          @click="$emit('toggle-right-tab', 'compat')"
        >
          <CheckCircle2 :size="18" :stroke-width="1.9" />
        </button>
        <button
          class="rail-btn"
          :disabled="!hasDoc"
          :title="t('shell.toolSnippet')"
          data-tool="snippet"
          @click="$emit('open-snippet')"
        >
          <Code2 :size="18" :stroke-width="1.9" />
        </button>
      </div>

      <!-- 底部：设置 -->
      <div class="rail-spacer" />
      <div class="rail-sep" />
      <div class="rail-group">
        <button
          class="rail-btn"
          :class="{ active: activeDrawer === 'settings' }"
          :title="t('shell.toolSettings')"
          data-tool="settings"
          @click="toggleDrawer('settings')"
        >
          <Settings :size="18" :stroke-width="1.9" />
        </button>
      </div>
    </nav>

    <!-- 贴着工具栏右侧滑出的抽屉（点击同一图标或关闭按钮收起） -->
    <aside v-if="activeDrawer" class="left-drawer" :data-drawer="activeDrawer">
      <div class="drawer-header">
        <span class="drawer-title">{{ drawerTitle }}</span>
        <button class="drawer-close" :title="t('common.close')" @click="closeDrawer">
          <X :size="15" :stroke-width="2" />
        </button>
      </div>

      <!-- 文件抽屉 -->
      <div v-if="activeDrawer === 'file'" class="drawer-body">
        <div class="drawer-meta">
          <div class="drawer-meta-label">{{ t('shell.currentFile') }}</div>
          <div class="drawer-meta-value">
            {{ fileName || t('shell.untitled') }}
            <span v-if="isDirty" class="dirty-dot" :title="t('shell.unsaved')" />
          </div>
          <span v-if="onnxSource" class="drawer-badge">{{ t('status.onnxSource') }}</span>
        </div>

        <div class="drawer-list">
          <button class="drawer-item" @click="runAndClose('new-model')">
            <FilePlus2 :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.newModel') }}</span>
          </button>
          <button class="drawer-item" @click="runAndClose('open-file')">
            <FolderOpen :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.openFile') }}</span>
            <span class="drawer-item-key">Ctrl+O</span>
          </button>
          <button class="drawer-item" :disabled="!hasDoc" @click="runAndClose('export-nir')">
            <Download :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.exportNir') }}</span>
            <span class="drawer-item-key">Ctrl+S</span>
          </button>
          <button class="drawer-item" :disabled="!hasDoc" @click="runAndClose('export-png')">
            <Image :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.exportPng') }}</span>
          </button>
        </div>
      </div>

      <!-- 编辑与子图抽屉 -->
      <div v-else-if="activeDrawer === 'edit'" class="drawer-body">
        <div class="drawer-list">
          <button class="drawer-item" :disabled="!canUndo" @click="$emit('undo')">
            <Undo2 :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.actionUndo') }}</span>
            <span class="drawer-item-key">Ctrl+Z</span>
          </button>
          <button class="drawer-item" :disabled="!canRedo" @click="$emit('redo')">
            <Redo2 :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.actionRedo') }}</span>
            <span class="drawer-item-key">Ctrl+Shift+Z</span>
          </button>
          <button class="drawer-item" :class="{ active: connectMode }" :disabled="!hasDoc" @click="$emit('toggle-connect')">
            <Cable :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ connectMode ? t('shell.toolConnectOff') : t('shell.toolConnect') }}</span>
          </button>
          <button class="drawer-item" :disabled="!hasDoc" @click="runAndClose('quick-add-node')">
            <Plus :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.actionQuickAdd') }}</span>
            <span class="drawer-item-key">N</span>
          </button>
          <button class="drawer-item" :disabled="!hasDoc" @click="runAndClose('open-search')">
            <Search :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.actionSearchNodes') }}</span>
            <span class="drawer-item-key">Ctrl+F</span>
          </button>
          <button class="drawer-item" :disabled="!hasDoc" @click="$emit('select-all')">
            <BoxSelect :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.actionSelectAll') }}</span>
            <span class="drawer-item-key">Ctrl+A</span>
          </button>
          <button class="drawer-item" :disabled="!hasDoc" @click="$emit('fit-all')">
            <Maximize2 :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.actionFitAll') }}</span>
            <span class="drawer-item-key">Shift+1</span>
          </button>
        </div>

        <div class="drawer-section-title">{{ t('shell.subgraphCurrent') }}</div>
        <div class="subgraph-box">
          <div class="subgraph-path">
            <button class="sg-crumb" :class="{ current: viewPath.length === 0 }" @click="$emit('navigate-subgraph', 0)">
              {{ t('subgraph.rootLevel') }}
            </button>
            <template v-for="(seg, idx) in viewPath" :key="idx">
              <span class="sg-sep">/</span>
              <button
                class="sg-crumb"
                :class="{ current: idx === viewPath.length - 1 }"
                @click="$emit('navigate-subgraph', idx + 1)"
              >{{ seg }}</button>
            </template>
          </div>
          <button
            class="drawer-item"
            :disabled="!hasDoc || selectedCount < 2"
            :title="selectedCount < 2 ? t('shell.actionGroupNeedTwo') : ''"
            @click="runAndClose('group-selected')"
          >
            <Layers :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.actionGroupSelected') }}</span>
          </button>
          <div class="drawer-hint">{{ t('shell.subgraphEnterHint') }}</div>
        </div>
      </div>

      <!-- 添加节点抽屉（由 App 传入 NodePalette 插槽） -->
      <div v-else-if="activeDrawer === 'nodes'" class="drawer-body drawer-body-flush">
        <slot name="nodes" />
      </div>

      <!-- 设置抽屉 -->
      <div v-else-if="activeDrawer === 'settings'" class="drawer-body">
        <div class="drawer-section-title">{{ t('shell.languageLabel') }}</div>
        <div class="drawer-list">
          <button class="drawer-item" @click="$emit('toggle-language')">
            <Languages :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.languageSwitch') }}</span>
          </button>
          <button class="drawer-item" @click="runAndClose('show-docs')">
            <BookOpen :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.docsAndKeys') }}</span>
            <span class="drawer-item-key">?</span>
          </button>
        </div>

        <div class="drawer-section-title">{{ t('shell.zoomControls') }}</div>
        <div class="zoom-grid">
          <button class="zoom-btn" :disabled="!hasDoc" @click="$emit('zoom-out')">{{ t('shell.zoomOut') }}</button>
          <button class="zoom-btn" :disabled="!hasDoc" @click="$emit('zoom-reset')">{{ t('shell.zoomReset') }}</button>
          <button class="zoom-btn" :disabled="!hasDoc" @click="$emit('zoom-in')">{{ t('shell.zoomIn') }}</button>
          <button class="zoom-btn" :disabled="!hasDoc" @click="$emit('fit-all')">{{ t('shell.fitView') }}</button>
        </div>

        <div class="drawer-divider" />
        <div class="drawer-list">
          <button class="drawer-item" @click="runAndClose('go-home')">
            <Home :size="15" :stroke-width="1.9" />
            <span class="drawer-item-label">{{ t('shell.backHome') }}</span>
          </button>
        </div>
      </div>
    </aside>
  </div>
</template>

<script>
import { computed } from 'vue'
import {
  FolderOpen,
  FilePlus2,
  Download,
  Image,
  Undo2,
  Redo2,
  Cable,
  Layers,
  PlusSquare,
  Plus,
  Activity,
  CheckCircle2,
  Code2,
  Settings,
  X,
  Search,
  BoxSelect,
  Maximize2,
  Languages,
  BookOpen,
  Home,
} from 'lucide-vue-next'
import { t } from '../../i18n/index.js'

export default {
  name: 'LeftToolbar',
  components: {
    FolderOpen,
    FilePlus2,
    Download,
    Image,
    Undo2,
    Redo2,
    Cable,
    Layers,
    PlusSquare,
    Plus,
    Activity,
    CheckCircle2,
    Code2,
    Settings,
    X,
    Search,
    BoxSelect,
    Maximize2,
    Languages,
    BookOpen,
    Home,
  },
  props: {
    activeDrawer: { type: String, default: '' },
    hasDoc: { type: Boolean, default: false },
    fileName: { type: String, default: '' },
    isDirty: { type: Boolean, default: false },
    onnxSource: { type: Boolean, default: false },
    canUndo: { type: Boolean, default: false },
    canRedo: { type: Boolean, default: false },
    connectMode: { type: Boolean, default: false },
    selectedCount: { type: Number, default: 0 },
    viewPath: { type: Array, default: () => [] },
    rightOpen: { type: Boolean, default: false },
    rightTab: { type: String, default: 'node' },
  },
  emits: [
    'update:activeDrawer',
    'new-model',
    'open-file',
    'export-nir',
    'export-png',
    'undo',
    'redo',
    'toggle-connect',
    'quick-add-node',
    'open-search',
    'select-all',
    'fit-all',
    'group-selected',
    'navigate-subgraph',
    'toggle-right-tab',
    'open-snippet',
    'toggle-language',
    'show-docs',
    'zoom-in',
    'zoom-out',
    'zoom-reset',
    'go-home',
  ],
  setup(props, { emit }) {
    const toggleDrawer = (name) => {
      emit('update:activeDrawer', props.activeDrawer === name ? '' : name)
    }
    const closeDrawer = () => emit('update:activeDrawer', '')
    const runAndClose = (eventName) => {
      emit(eventName)
      emit('update:activeDrawer', '')
    }

    const drawerTitle = computed(() => {
      if (props.activeDrawer === 'file') return t('shell.fileDrawerTitle')
      if (props.activeDrawer === 'edit') return t('shell.editDrawerTitle')
      if (props.activeDrawer === 'nodes') return t('palette.title')
      if (props.activeDrawer === 'settings') return t('shell.settingsDrawerTitle')
      return ''
    })

    return {
      toggleDrawer,
      closeDrawer,
      runAndClose,
      drawerTitle,
      t,
    }
  },
}
</script>

<style scoped>
.left-shell {
  position: absolute;
  top: 0;
  left: 0;
  bottom: 0;
  z-index: 1250;
  display: flex;
  pointer-events: none;
}

.left-rail {
  width: 44px;
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 8px 0;
  gap: 4px;
  background: var(--sv-bg-rail);
  backdrop-filter: blur(10px);
  border-right: 1px solid var(--sv-border);
  pointer-events: auto;
  user-select: none;
}

.rail-group {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 3px;
  width: 100%;
}

.rail-sep {
  width: 22px;
  height: 1px;
  background: var(--sv-border);
  margin: 4px 0;
  flex: none;
}

.rail-spacer {
  flex: 1 1 auto;
}

.rail-btn {
  position: relative;
  width: 34px;
  height: 34px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: 1px solid transparent;
  border-radius: 8px;
  background: transparent;
  color: var(--sv-text-secondary);
  cursor: pointer;
  transition: background-color 0.14s ease, color 0.14s ease, border-color 0.14s ease;
}

.rail-btn:hover:not(:disabled) {
  background: rgba(255, 255, 255, 0.08);
  color: var(--sv-text-primary);
}

.rail-btn.active {
  background: rgba(11, 140, 233, 0.18);
  border-color: rgba(49, 185, 244, 0.45);
  color: var(--sv-primary-hover);
}

.rail-btn.active::before {
  content: '';
  position: absolute;
  left: -5px;
  top: 7px;
  bottom: 7px;
  width: 3px;
  border-radius: 0 3px 3px 0;
  background: var(--sv-primary-hover);
}

.rail-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

/* 贴着工具栏滑出的抽屉 */
.left-drawer {
  width: 256px;
  max-width: calc(100vw - 60px);
  height: 100%;
  display: flex;
  flex-direction: column;
  background: var(--sv-bg-panel-glass);
  backdrop-filter: blur(12px);
  border-right: 1px solid var(--sv-border-strong);
  box-shadow: var(--sv-shadow-pop);
  pointer-events: auto;
}

.drawer-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 12px;
  border-bottom: 1px solid var(--sv-border);
  min-height: 40px;
}

.drawer-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

.drawer-close {
  width: 24px;
  height: 24px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: none;
  border-radius: 6px;
  background: transparent;
  color: var(--sv-text-secondary);
  cursor: pointer;
}

.drawer-close:hover {
  background: rgba(255, 255, 255, 0.08);
  color: var(--sv-text-primary);
}

.drawer-body {
  flex: 1;
  overflow-y: auto;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.drawer-body-flush {
  padding: 0;
}

.drawer-meta {
  padding: 8px 10px;
  border-radius: var(--sv-radius);
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid var(--sv-border-weak);
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.drawer-meta-label {
  font-size: 11px;
  color: var(--sv-text-muted);
}

.drawer-meta-value {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  font-weight: 600;
  color: var(--sv-text-primary);
  font-family: var(--sv-font-mono);
  word-break: break-all;
}

.dirty-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--sv-warning-bright);
  flex: none;
}

.drawer-badge {
  align-self: flex-start;
  font-size: 11px;
  padding: 1px 8px;
  border-radius: 999px;
  border: 1px solid var(--sv-primary);
  color: var(--sv-primary-hover);
}

.drawer-list {
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.drawer-item {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 10px;
  border: 1px solid transparent;
  border-radius: 7px;
  background: transparent;
  color: var(--sv-text-regular);
  font-family: var(--sv-font);
  font-size: 13px;
  cursor: pointer;
  text-align: left;
  transition: background-color 0.12s ease, color 0.12s ease;
}

.drawer-item:hover:not(:disabled) {
  background: rgba(255, 255, 255, 0.07);
  color: var(--sv-text-primary);
}

.drawer-item.active {
  background: rgba(11, 140, 233, 0.16);
  border-color: rgba(49, 185, 244, 0.45);
  color: var(--sv-primary-hover);
}

.drawer-item:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.drawer-item-label {
  flex: 1 1 auto;
  min-width: 0;
}

.drawer-item-key {
  font-family: var(--sv-font-mono);
  font-size: 11px;
  color: var(--sv-text-muted);
  flex: none;
}

.drawer-section-title {
  margin-top: 6px;
  font-size: 11px;
  font-weight: 600;
  color: var(--sv-text-muted);
  letter-spacing: 0.03em;
  padding: 0 2px;
}

.subgraph-box {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px;
  border: 1px solid var(--sv-border-weak);
  border-radius: var(--sv-radius);
  background: rgba(255, 255, 255, 0.02);
}

.subgraph-path {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px;
  font-size: 12px;
}

.sg-crumb {
  border: none;
  background: transparent;
  padding: 1px 4px;
  border-radius: 4px;
  color: var(--sv-primary-hover);
  font-family: var(--sv-font-mono);
  font-size: 12px;
  cursor: pointer;
}

.sg-crumb.current {
  color: var(--sv-text-primary);
  font-weight: 600;
  cursor: default;
}

.sg-sep {
  color: var(--sv-text-muted);
}

.drawer-hint {
  font-size: 12px;
  color: var(--sv-text-muted);
  line-height: 1.45;
  padding: 0 2px;
}

.zoom-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}

.zoom-btn {
  padding: 6px 8px;
  border: 1px solid var(--sv-border);
  border-radius: 7px;
  background: rgba(255, 255, 255, 0.04);
  color: var(--sv-text-regular);
  font-family: var(--sv-font);
  font-size: 12px;
  cursor: pointer;
}

.zoom-btn:hover:not(:disabled) {
  background: rgba(255, 255, 255, 0.09);
  color: var(--sv-text-primary);
  border-color: var(--sv-border-strong);
}

.zoom-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.drawer-divider {
  height: 1px;
  background: var(--sv-border);
  margin: 4px 0;
}
</style>
