<template>
  <!-- 节点库面板：支持独立悬浮或嵌入左侧抽屉（embedded=true）；
       按 输入输出 / 神经元 / 突触 / 形状 分组列出 18 种可新建节点，支持拖拽落点或点击添加。 -->
  <div class="node-palette" :class="{ collapsed: !embedded && collapsed, 'is-embedded': embedded }">
    <div v-if="!embedded" class="palette-header">
      <span v-if="!collapsed" class="palette-title">{{ t('palette.title') }}</span>
      <button
        class="palette-toggle"
        :title="collapsed ? t('palette.expand') : t('palette.collapse')"
        @click="collapsed = !collapsed"
      >
        <ChevronRight v-if="collapsed" :size="16" :stroke-width="2" />
        <ChevronLeft v-else :size="16" :stroke-width="2" />
      </button>
    </div>

    <div v-if="embedded || !collapsed" class="palette-body">
      <button
        v-if="embedded"
        type="button"
        class="palette-search-btn"
        :disabled="disabled"
        @click="$emit('open-search')"
      >
        <Search :size="14" :stroke-width="2" />
        <span>{{ t('shell.quickSearchBtn') }}</span>
        <span class="palette-search-key">N</span>
      </button>
      <div class="palette-hint">{{ t('palette.hint') }}</div>
      <div v-for="group in groups" :key="group.key" class="palette-group">
        <div class="palette-group-title">
          <component :is="group.icon" :size="13" :stroke-width="2" class="group-icon" :class="`cat-${group.cat}`" />
          <span>{{ t(group.titleKey) }}</span>
        </div>
        <div class="palette-items">
          <div
            v-for="item in group.types"
            :key="item"
            class="palette-item"
            :class="`cat-${group.cat}`"
            :data-node-type="item"
            draggable="true"
            :title="`${item}（${tOp(item)}）`"
            @dragstart="onDragStart($event, item)"
            @click="onClickItem(item)"
          >
            <span class="item-dot" :class="`cat-${group.cat}`" />
            <span class="item-type">{{ item }}</span>
            <span class="item-label">{{ tOp(item) }}</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
import { ref } from 'vue'
import { ChevronLeft, ChevronRight, ArrowRightLeft, Zap, GitBranch, Shapes, Search } from 'lucide-vue-next'
import { t, tOp } from '../../i18n/index.js'

/** 拖拽载荷的自定义 MIME 类型，用于与外部文件拖入区分 */
export const PALETTE_DRAG_MIME = 'application/x-spikevis-node-type'

// 18 种可新建节点按 4 组排列，类别配色与 NetworkCanvas / ModelSidebar 一致
const PALETTE_GROUPS = [
  {
    key: 'io',
    cat: 'io',
    titleKey: 'palette.groupIo',
    icon: ArrowRightLeft,
    types: ['Input', 'Output'],
  },
  {
    key: 'neuron',
    cat: 'neuron',
    titleKey: 'palette.groupNeuron',
    icon: Zap,
    types: ['LIF', 'LI', 'IF', 'I', 'CubaLIF', 'CubaLI'],
  },
  {
    key: 'synapse',
    cat: 'synapse',
    titleKey: 'palette.groupSynapse',
    icon: GitBranch,
    types: ['Linear', 'Affine', 'Conv1d', 'Conv2d'],
  },
  {
    key: 'shape',
    cat: 'shape',
    titleKey: 'palette.groupShape',
    icon: Shapes,
    types: ['SumPool2d', 'AvgPool2d', 'Flatten', 'Scale', 'Threshold', 'Delay'],
  },
]

export default {
  name: 'NodePalette',
  components: {
    ChevronLeft,
    ChevronRight,
    Search,
  },
  props: {
    disabled: {
      type: Boolean,
      default: false,
    },
    embedded: {
      type: Boolean,
      default: false,
    },
  },
  emits: ['add-node', 'open-search'],
  setup(props, { emit }) {
    const collapsed = ref(false)

    const onDragStart = (event, type) => {
      if (props.disabled) {
        event.preventDefault()
        return
      }
      event.dataTransfer.setData(PALETTE_DRAG_MIME, type)
      event.dataTransfer.setData('text/plain', type)
      event.dataTransfer.effectAllowed = 'copy'
    }

    const onClickItem = (type) => {
      if (props.disabled) return
      emit('add-node', { type })
    }

    return {
      collapsed,
      groups: PALETTE_GROUPS,
      onDragStart,
      onClickItem,
      t,
      tOp,
    }
  },
}
</script>

<style scoped>
.node-palette {
  position: fixed;
  top: 48px;
  left: 0;
  width: 210px;
  height: calc(100vh - 48px);
  background: var(--sv-bg-panel);
  border-right: 1px solid var(--sv-border-strong);
  box-shadow: var(--sv-inset-highlight);
  z-index: 950;
  display: flex;
  flex-direction: column;
  transition: width 0.18s ease;
  user-select: none;
}

.node-palette.collapsed {
  width: 36px;
}

.node-palette.is-embedded {
  position: static;
  top: auto;
  left: auto;
  width: 100%;
  height: auto;
  background: transparent;
  border-right: none;
  box-shadow: none;
  z-index: auto;
}

.palette-search-btn {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 10px;
  margin-bottom: 10px;
  border: 1px solid var(--sv-border-strong);
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.04);
  color: var(--sv-text-regular);
  font-family: var(--sv-font);
  font-size: 12px;
  cursor: pointer;
  transition: border-color 0.14s, background-color 0.14s, color 0.14s;
}

.palette-search-btn:hover:not(:disabled) {
  border-color: var(--sv-primary);
  background: rgba(11, 140, 233, 0.12);
  color: var(--sv-text-primary);
}

.palette-search-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.palette-search-key {
  margin-left: auto;
  font-family: var(--sv-font-mono);
  font-size: 11px;
  color: var(--sv-text-muted);
}

.palette-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 10px;
  border-bottom: 1px solid var(--sv-border);
  min-height: 36px;
}

.node-palette.collapsed .palette-header {
  justify-content: center;
  padding: 8px 4px;
}

.palette-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

.palette-toggle {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  background: var(--sv-bg-input);
  color: var(--sv-text-regular);
  cursor: pointer;
}

.palette-toggle:hover {
  border-color: var(--sv-accent);
  color: var(--sv-accent);
}

.palette-body {
  flex: 1;
  overflow-y: auto;
  padding: 8px 10px 14px;
}

.palette-hint {
  font-size: 11px;
  color: var(--sv-text-secondary);
  margin-bottom: 10px;
  line-height: 1.4;
}

.palette-group {
  margin-bottom: 12px;
}

.palette-group-title {
  display: flex;
  align-items: center;
  gap: 5px;
  font-size: 11px;
  font-weight: 600;
  color: var(--sv-text-secondary);
  margin-bottom: 6px;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

.group-icon.cat-io { color: var(--sv-cat-io, #2f855a); }
.group-icon.cat-neuron { color: var(--sv-cat-neuron, #2b6cb0); }
.group-icon.cat-synapse { color: var(--sv-cat-synapse, #b7791f); }
.group-icon.cat-shape { color: var(--sv-cat-shape, #6b46c1); }

.palette-items {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.palette-item {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 5px 8px;
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  background: var(--sv-bg-input);
  cursor: grab;
  font-size: 12px;
  transition: border-color 0.12s, background-color 0.12s;
}

.palette-item:hover {
  border-color: var(--sv-accent);
  background: var(--sv-bg-hover, rgba(0, 0, 0, 0.03));
}

.palette-item:active {
  cursor: grabbing;
}

.item-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
}

.item-dot.cat-io { background: var(--sv-cat-io, #2f855a); }
.item-dot.cat-neuron { background: var(--sv-cat-neuron, #2b6cb0); }
.item-dot.cat-synapse { background: var(--sv-cat-synapse, #b7791f); }
.item-dot.cat-shape { background: var(--sv-cat-shape, #6b46c1); }

.item-type {
  font-family: var(--sv-font-mono);
  font-weight: 600;
  color: var(--sv-text-primary);
  font-size: 12px;
}

.item-label {
  margin-left: auto;
  color: var(--sv-text-secondary);
  font-size: 11px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
</style>
