<template>
  <!-- 右侧可折叠、可拖拽宽度的浮层侧栏：顶部分三标签（节点 / 仿真 / 兼容性），
       各标签页内容经具名插槽传入，本壳组件不依赖任何功能模块。 -->
  <aside
    class="right-dock"
    :class="{ collapsed: !open, resizing: isResizing }"
    :style="dockStyle"
    :data-dock-open="String(open)"
    :data-dock-tab="activeTab"
  >
    <!-- 收起态：右侧细条（展开按钮 + 三个标签图标，一键直达对应标签） -->
    <div v-show="!open" class="dock-rail">
      <button
        class="dock-rail-btn"
        :title="t('shell.dockExpand')"
        data-dock-action="expand"
        @click="$emit('update:open', true)"
      >
        <ChevronsLeft :size="16" :stroke-width="2" />
      </button>
      <div class="dock-rail-sep" />
      <button
        v-for="tab in tabs"
        :key="tab.id"
        class="dock-rail-btn"
        :class="{ active: activeTab === tab.id }"
        :title="t(tab.labelKey)"
        :data-dock-rail-tab="tab.id"
        @click="openTab(tab.id)"
      >
        <component :is="tab.icon" :size="17" :stroke-width="1.9" />
      </button>
    </div>

    <!-- 展开态容器：用 v-show 保活（不要 v-if 卸载插槽，保证 SimPanel 始终挂载以完成 URL 令牌自动连接与状态保持） -->
    <div v-show="open" class="dock-panel">
      <div
        class="dock-resize-handle"
        :title="t('shell.dockResize')"
        @pointerdown="startResize"
      />
      <div class="dock-header">
        <div class="dock-tabs" role="tablist">
          <button
            v-for="tab in tabs"
            :key="tab.id"
            role="tab"
            :aria-selected="activeTab === tab.id"
            class="dock-tab"
            :class="{ active: activeTab === tab.id }"
            :data-dock-tab-btn="tab.id"
            @click="$emit('update:activeTab', tab.id)"
          >
            <component :is="tab.icon" :size="14" :stroke-width="2" class="dock-tab-icon" />
            <span>{{ t(tab.labelKey) }}</span>
          </button>
        </div>
        <button
          class="dock-collapse-btn"
          :title="t('shell.dockCollapse')"
          data-dock-action="collapse"
          @click="$emit('update:open', false)"
        >
          <ChevronsRight :size="16" :stroke-width="2" />
        </button>
      </div>

      <div class="dock-body">
        <div v-show="activeTab === 'node'" class="dock-pane" data-dock-pane="node">
          <slot name="node" />
        </div>
        <div v-show="activeTab === 'sim'" class="dock-pane" data-dock-pane="sim">
          <slot name="sim" />
        </div>
        <div v-show="activeTab === 'compat'" class="dock-pane" data-dock-pane="compat">
          <slot name="compat" />
        </div>
      </div>
    </div>
  </aside>
</template>

<script>
import { ref, computed, onUnmounted } from 'vue'
import { SlidersHorizontal, Activity, CheckCircle2, ChevronsLeft, ChevronsRight } from 'lucide-vue-next'
import { t } from '../../i18n/index.js'

const MIN_WIDTH = 300
const MAX_WIDTH = 680

export default {
  name: 'RightDock',
  components: {
    ChevronsLeft,
    ChevronsRight,
  },
  props: {
    open: { type: Boolean, default: false },
    activeTab: { type: String, default: 'node' },
    width: { type: Number, default: 380 },
  },
  emits: ['update:open', 'update:activeTab', 'update:width'],
  setup(props, { emit }) {
    const tabs = [
      { id: 'node', labelKey: 'shell.tabNode', icon: SlidersHorizontal },
      { id: 'sim', labelKey: 'shell.tabSim', icon: Activity },
      { id: 'compat', labelKey: 'shell.tabCompat', icon: CheckCircle2 },
    ]

    const isResizing = ref(false)
    let cleanupResize = null

    const clampWidth = (w) => {
      const vwMax = typeof window !== 'undefined' ? Math.max(MIN_WIDTH, Math.floor(window.innerWidth * 0.52)) : MAX_WIDTH
      return Math.max(MIN_WIDTH, Math.min(Math.min(MAX_WIDTH, vwMax), Math.round(w)))
    }

    const dockStyle = computed(() => {
      if (!props.open) return {}
      return { width: `${clampWidth(props.width)}px` }
    })

    const openTab = (tabId) => {
      emit('update:activeTab', tabId)
      emit('update:open', true)
    }

    const startResize = (event) => {
      event.preventDefault()
      isResizing.value = true
      const startX = event.clientX
      const startW = clampWidth(props.width)
      const onMove = (ev) => {
        const nextW = clampWidth(startW + (startX - ev.clientX))
        emit('update:width', nextW)
      }
      const onUp = () => {
        isResizing.value = false
        window.removeEventListener('pointermove', onMove)
        window.removeEventListener('pointerup', onUp)
        cleanupResize = null
      }
      cleanupResize = onUp
      window.addEventListener('pointermove', onMove)
      window.addEventListener('pointerup', onUp)
    }

    onUnmounted(() => {
      if (cleanupResize) cleanupResize()
    })

    return {
      tabs,
      isResizing,
      dockStyle,
      openTab,
      startResize,
      t,
    }
  },
}
</script>

<style scoped>
.right-dock {
  position: absolute;
  top: 0;
  right: 0;
  bottom: 0;
  z-index: 1220;
  display: flex;
  flex-direction: column;
  background: var(--sv-bg-panel-glass);
  backdrop-filter: blur(12px);
  border-left: 1px solid var(--sv-border-strong);
  box-shadow: var(--sv-shadow-pop);
  max-width: calc(100vw - 56px);
}

.right-dock.collapsed {
  width: 38px;
  background: var(--sv-bg-rail);
  border-left-color: var(--sv-border);
  box-shadow: none;
}

.right-dock.resizing {
  user-select: none;
}

.dock-rail {
  width: 38px;
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 8px 0;
  gap: 4px;
}

.dock-rail-sep {
  width: 20px;
  height: 1px;
  background: var(--sv-border);
  margin: 4px 0;
}

.dock-rail-btn {
  width: 30px;
  height: 30px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: 1px solid transparent;
  border-radius: 7px;
  background: transparent;
  color: var(--sv-text-secondary);
  cursor: pointer;
  transition: background-color 0.14s ease, color 0.14s ease;
}

.dock-rail-btn:hover {
  background: rgba(255, 255, 255, 0.08);
  color: var(--sv-text-primary);
}

.dock-rail-btn.active {
  color: var(--sv-primary-hover);
  background: rgba(11, 140, 233, 0.14);
}

.dock-panel {
  position: relative;
  display: flex;
  flex-direction: column;
  width: 100%;
  height: 100%;
  min-height: 0;
}

/* 左侧拖拽调宽手柄 */
.dock-resize-handle {
  position: absolute;
  top: 0;
  left: -3px;
  bottom: 0;
  width: 6px;
  cursor: col-resize;
  z-index: 10;
  transition: background-color 0.14s ease;
}

.dock-resize-handle:hover,
.right-dock.resizing .dock-resize-handle {
  background: rgba(49, 185, 244, 0.45);
}

.dock-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  height: 40px;
  padding: 0 6px 0 8px;
  border-bottom: 1px solid var(--sv-border);
  flex: none;
  background: rgba(24, 25, 28, 0.65);
}

.dock-tabs {
  display: flex;
  align-items: center;
  gap: 2px;
  min-width: 0;
  flex: 1;
}

.dock-tab {
  position: relative;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 30px;
  padding: 0 10px;
  border: none;
  border-radius: 7px;
  background: transparent;
  color: var(--sv-text-secondary);
  font-family: var(--sv-font);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
  transition: background-color 0.14s ease, color 0.14s ease;
}

.dock-tab:hover {
  background: rgba(255, 255, 255, 0.06);
  color: var(--sv-text-primary);
}

.dock-tab.active {
  background: rgba(11, 140, 233, 0.18);
  color: var(--sv-primary-hover);
  font-weight: 600;
}

.dock-tab-icon {
  flex: none;
}

.dock-collapse-btn {
  width: 28px;
  height: 28px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: none;
  border-radius: 7px;
  background: transparent;
  color: var(--sv-text-secondary);
  cursor: pointer;
  flex: none;
}

.dock-collapse-btn:hover {
  background: rgba(255, 255, 255, 0.08);
  color: var(--sv-text-primary);
}

.dock-body {
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.dock-pane {
  flex: 1 1 auto;
  min-height: 0;
  height: 100%;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
}
</style>
