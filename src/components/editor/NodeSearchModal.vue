<template>
  <!-- 居中节点搜索添加弹框（ComfyUI 风格，双击画布空白 / 右键“添加节点” / N 键弹出）：
       输入即过滤 18 种 NIR 节点，上下键选择、回车直接落点创建、Esc 关闭；
       底部可展开自定义名称与形状参数（并入原 NewNodeDialog 能力）。 -->
  <div
    v-if="visible"
    class="sv-modal-overlay node-search-backdrop"
    data-node-search-modal="true"
    @mousedown.self="$emit('close')"
  >
    <div class="node-search-card" @keydown.esc.stop.prevent="$emit('close')">
      <div class="ns-input-row">
        <Search :size="16" :stroke-width="2" class="ns-search-icon" />
        <input
          ref="inputRef"
          v-model="query"
          class="ns-input"
          type="text"
          autocomplete="off"
          :placeholder="t('nodeSearch.placeholder')"
          @keydown.down.prevent="moveSelection(1)"
          @keydown.up.prevent="moveSelection(-1)"
          @keydown.enter.prevent="submitActive"
          @keydown.esc.stop.prevent="$emit('close')"
        />
        <button v-if="query" class="ns-clear" :title="t('common.close')" @click="query = ''">
          <X :size="14" :stroke-width="2" />
        </button>
      </div>

      <!-- 类别筛选胶囊 -->
      <div class="ns-cats">
        <button
          v-for="cat in categories"
          :key="cat.id"
          class="ns-cat-pill"
          :class="{ active: selectedCat === cat.id }"
          @click="selectCategory(cat.id)"
        >
          <span v-if="cat.id !== 'all'" class="ns-dot" :class="`cat-${cat.id}`" />
          <span>{{ t(cat.labelKey) }}</span>
        </button>
      </div>

      <!-- 节点结果列表 -->
      <div ref="listRef" class="ns-list" role="listbox">
        <div v-if="filteredItems.length === 0" class="ns-empty">{{ t('nodeSearch.empty') }}</div>
        <button
          v-for="(item, idx) in filteredItems"
          :key="item.type"
          type="button"
          role="option"
          :aria-selected="idx === activeIndex"
          class="ns-item"
          :class="{ active: idx === activeIndex }"
          :data-node-option="item.type"
          @mouseenter="activeIndex = idx"
          @click="createItem(item)"
        >
          <span class="ns-bar" :class="`cat-${item.cat}`" />
          <div class="ns-item-main">
            <div class="ns-item-top">
              <span class="ns-item-type">{{ item.type }}</span>
              <span class="ns-item-label">{{ tOp(item.type) }}</span>
            </div>
            <div class="ns-item-note">{{ tNote(item.type) }}</div>
          </div>
          <span class="ns-item-cat" :class="`cat-text-${item.cat}`">{{ t(item.catLabelKey) }}</span>
        </button>
      </div>

      <!-- 可折叠参数配置区（并入原 NewNodeDialog 的名称与维度自定义能力） -->
      <div class="ns-custom-wrap">
        <button type="button" class="ns-custom-toggle" @click="showCustom = !showCustom">
          <SlidersHorizontal :size="13" :stroke-width="2" />
          <span>{{ t('nodeSearch.customToggle') }}</span>
          <span v-if="activeItem" class="ns-custom-target">({{ activeItem.type }})</span>
          <ChevronUp v-if="showCustom" :size="14" class="ns-chevron" />
          <ChevronDown v-else :size="14" class="ns-chevron" />
        </button>

        <div v-if="showCustom && activeItem" class="ns-custom-body">
          <div class="ns-field">
            <label>{{ t('newNode.name') }}</label>
            <el-input v-model="customName" size="small" :placeholder="t('newNode.namePlaceholder')" @keydown.enter.prevent="submitActive" />
          </div>

          <div v-if="needs(activeItem.type, 'channels')" class="ns-field">
            <label>{{ activeItem.type === 'Input' || activeItem.type === 'Output' ? t('newNode.shape') : t('newNode.channels') }}</label>
            <el-input
              v-if="activeItem.type === 'Input' || activeItem.type === 'Output'"
              v-model="shapeText"
              size="small"
              :placeholder="t('newNode.shapePlaceholder')"
              @keydown.enter.prevent="submitActive"
            />
            <el-input-number v-else v-model="channels" :min="1" :step="1" size="small" />
          </div>

          <div v-if="needs(activeItem.type, 'linear')" class="ns-field-row">
            <div class="ns-field">
              <label>{{ t('newNode.inSize') }}</label>
              <el-input-number v-model="inSize" :min="1" :step="1" size="small" />
            </div>
            <div class="ns-field">
              <label>{{ t('newNode.outSize') }}</label>
              <el-input-number v-model="outSize" :min="1" :step="1" size="small" />
            </div>
          </div>

          <div v-if="needs(activeItem.type, 'kernel')" class="ns-field">
            <label>{{ t('newNode.kernel') }}</label>
            <el-input-number v-model="kernel" :min="1" :step="1" size="small" />
          </div>

          <div class="ns-custom-actions">
            <el-button size="small" @click="$emit('close')">{{ t('common.cancel') }}</el-button>
            <el-button size="small" type="primary" @click="submitActive">{{ t('nodeSearch.addNow') }}</el-button>
          </div>
        </div>
      </div>

      <div class="ns-footer">
        <span class="ns-hint">{{ t('nodeSearch.hintKeys') }}</span>
      </div>
    </div>
  </div>
</template>

<script>
import { ref, computed, watch, nextTick } from 'vue'
import { Search, X, SlidersHorizontal, ChevronDown, ChevronUp } from 'lucide-vue-next'
import { t, tOp, tNote } from '../../i18n/index.js'

const NODE_CATALOG = [
  { type: 'Input', cat: 'io', catLabelKey: 'palette.groupIo' },
  { type: 'Output', cat: 'io', catLabelKey: 'palette.groupIo' },
  { type: 'LIF', cat: 'neuron', catLabelKey: 'palette.groupNeuron' },
  { type: 'LI', cat: 'neuron', catLabelKey: 'palette.groupNeuron' },
  { type: 'IF', cat: 'neuron', catLabelKey: 'palette.groupNeuron' },
  { type: 'I', cat: 'neuron', catLabelKey: 'palette.groupNeuron' },
  { type: 'CubaLIF', cat: 'neuron', catLabelKey: 'palette.groupNeuron' },
  { type: 'CubaLI', cat: 'neuron', catLabelKey: 'palette.groupNeuron' },
  { type: 'Linear', cat: 'synapse', catLabelKey: 'palette.groupSynapse' },
  { type: 'Affine', cat: 'synapse', catLabelKey: 'palette.groupSynapse' },
  { type: 'Conv1d', cat: 'synapse', catLabelKey: 'palette.groupSynapse' },
  { type: 'Conv2d', cat: 'synapse', catLabelKey: 'palette.groupSynapse' },
  { type: 'SumPool2d', cat: 'shape', catLabelKey: 'palette.groupShape' },
  { type: 'AvgPool2d', cat: 'shape', catLabelKey: 'palette.groupShape' },
  { type: 'Flatten', cat: 'shape', catLabelKey: 'palette.groupShape' },
  { type: 'Scale', cat: 'shape', catLabelKey: 'palette.groupShape' },
  { type: 'Threshold', cat: 'shape', catLabelKey: 'palette.groupShape' },
  { type: 'Delay', cat: 'shape', catLabelKey: 'palette.groupShape' },
]

const CATEGORIES = [
  { id: 'all', labelKey: 'nodeSearch.allCategories' },
  { id: 'io', labelKey: 'palette.groupIo' },
  { id: 'neuron', labelKey: 'palette.groupNeuron' },
  { id: 'synapse', labelKey: 'palette.groupSynapse' },
  { id: 'shape', labelKey: 'palette.groupShape' },
]

const CHANNEL_TYPES = new Set(['Input', 'Output', 'LIF', 'LI', 'IF', 'I', 'CubaLIF', 'CubaLI', 'Scale', 'Threshold', 'Delay'])
const LINEAR_TYPES = new Set(['Linear', 'Affine', 'Conv1d', 'Conv2d'])
const KERNEL_TYPES = new Set(['Conv1d', 'Conv2d', 'SumPool2d', 'AvgPool2d'])

export default {
  name: 'NodeSearchModal',
  components: { Search, X, SlidersHorizontal, ChevronDown, ChevronUp },
  props: {
    visible: { type: Boolean, default: false },
    defaultChannels: { type: Number, default: 8 },
  },
  emits: ['close', 'create'],
  setup(props, { emit }) {
    const inputRef = ref(null)
    const listRef = ref(null)
    const query = ref('')
    const selectedCat = ref('all')
    const activeIndex = ref(0)
    const showCustom = ref(false)

    // 自定义参数草稿（合并原 NewNodeDialog 字段）
    const customName = ref('')
    const shapeText = ref('8')
    const channels = ref(8)
    const inSize = ref(4)
    const outSize = ref(4)
    const kernel = ref(3)

    const needs = (nodeType, what) => {
      if (what === 'channels') return CHANNEL_TYPES.has(nodeType)
      if (what === 'linear') return LINEAR_TYPES.has(nodeType)
      if (what === 'kernel') return KERNEL_TYPES.has(nodeType)
      return false
    }

    const filteredItems = computed(() => {
      const q = query.value.trim().toLowerCase()
      return NODE_CATALOG.filter((item) => {
        if (selectedCat.value !== 'all' && item.cat !== selectedCat.value) return false
        if (!q) return true
        const hay = `${item.type} ${tOp(item.type)} ${t(item.catLabelKey)} ${tNote(item.type)}`.toLowerCase()
        return hay.includes(q)
      })
    })

    const activeItem = computed(() => filteredItems.value[activeIndex.value] || null)

    watch(filteredItems, (list) => {
      if (activeIndex.value >= list.length) activeIndex.value = Math.max(0, list.length - 1)
    })

    watch(activeItem, (item) => {
      if (!item) return
      if (item.type === 'SumPool2d' || item.type === 'AvgPool2d') kernel.value = 2
      else if (item.type === 'Conv1d' || item.type === 'Conv2d') kernel.value = 3
    })

    watch(() => props.visible, (v) => {
      if (v) {
        query.value = ''
        selectedCat.value = 'all'
        activeIndex.value = 0
        showCustom.value = false
        customName.value = ''
        const defCh = Math.max(1, Number(props.defaultChannels) || 8)
        channels.value = defCh
        shapeText.value = String(defCh)
        inSize.value = 4
        outSize.value = 4
        kernel.value = 3
        nextTick(() => {
          if (inputRef.value) inputRef.value.focus()
        })
      }
    })

    const scrollActiveIntoView = () => {
      nextTick(() => {
        if (!listRef.value) return
        const el = listRef.value.querySelector('.ns-item.active')
        if (el && typeof el.scrollIntoView === 'function') {
          el.scrollIntoView({ block: 'nearest' })
        }
      })
    }

    const moveSelection = (delta) => {
      const n = filteredItems.value.length
      if (n === 0) return
      activeIndex.value = (activeIndex.value + delta + n) % n
      scrollActiveIntoView()
    }

    const selectCategory = (catId) => {
      selectedCat.value = catId
      activeIndex.value = 0
      if (inputRef.value) inputRef.value.focus()
    }

    const buildPayload = (nodeType) => {
      const payload = { type: nodeType }
      if (showCustom.value && customName.value.trim()) {
        payload.name = customName.value.trim()
      }
      if (needs(nodeType, 'channels')) {
        if (nodeType === 'Input' || nodeType === 'Output') {
          const parsed = shapeText.value
            .split(/[,;\s]+/)
            .map((s) => Number(s.trim()))
            .filter((n) => Number.isInteger(n) && n > 0)
          payload.shape = parsed.length > 0 ? parsed : [Math.max(1, Number(channels.value) || 8)]
        } else {
          payload.shape = [Math.max(1, Number(channels.value) || 8)]
        }
      }
      if (needs(nodeType, 'linear')) {
        payload.inSize = Math.max(1, Number(inSize.value) || 4)
        payload.outSize = Math.max(1, Number(outSize.value) || 4)
      }
      if (needs(nodeType, 'kernel')) {
        const defaultK = nodeType === 'SumPool2d' || nodeType === 'AvgPool2d' ? 2 : 3
        payload.kernel = Math.max(1, Number(showCustom.value ? kernel.value : defaultK) || defaultK)
      }
      return payload
    }

    const createItem = (item) => {
      if (!item) return
      emit('create', buildPayload(item.type))
    }

    const submitActive = () => {
      if (!activeItem.value) return
      createItem(activeItem.value)
    }

    return {
      inputRef,
      listRef,
      query,
      selectedCat,
      categories: CATEGORIES,
      activeIndex,
      filteredItems,
      activeItem,
      showCustom,
      customName,
      shapeText,
      channels,
      inSize,
      outSize,
      kernel,
      needs,
      moveSelection,
      selectCategory,
      createItem,
      submitActive,
      t,
      tOp,
      tNote,
    }
  },
}
</script>

<style scoped>
.node-search-backdrop {
  position: fixed;
  inset: 0;
  z-index: 2100;
  display: flex;
  align-items: flex-start;
  justify-content: center;
  padding-top: min(14vh, 110px);
  background: rgba(0, 0, 0, 0.42);
  backdrop-filter: blur(2px);
}

.node-search-card {
  width: 500px;
  max-width: calc(100vw - 32px);
  max-height: 76vh;
  display: flex;
  flex-direction: column;
  background: rgba(28, 29, 33, 0.96);
  backdrop-filter: blur(14px);
  border: 1px solid var(--sv-border-strong);
  border-radius: var(--sv-radius-lg);
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.6);
  overflow: hidden;
}

.ns-input-row {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 12px 14px;
  border-bottom: 1px solid var(--sv-border);
  background: rgba(20, 21, 24, 0.6);
}

.ns-search-icon {
  color: var(--sv-primary-hover);
  flex: none;
}

.ns-input {
  flex: 1 1 auto;
  min-width: 0;
  background: transparent;
  border: none;
  outline: none;
  color: var(--sv-text-primary);
  font-family: var(--sv-font);
  font-size: 15px;
}

.ns-input::placeholder {
  color: var(--sv-text-muted);
}

.ns-clear {
  width: 22px;
  height: 22px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: none;
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.08);
  color: var(--sv-text-secondary);
  cursor: pointer;
}

.ns-clear:hover {
  color: var(--sv-text-primary);
  background: rgba(255, 255, 255, 0.14);
}

.ns-cats {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px 12px;
  border-bottom: 1px solid var(--sv-border-weak);
  flex-wrap: wrap;
}

.ns-cat-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 10px;
  border: 1px solid var(--sv-border);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.03);
  color: var(--sv-text-secondary);
  font-family: var(--sv-font);
  font-size: 12px;
  cursor: pointer;
  transition: background-color 0.12s, border-color 0.12s, color 0.12s;
}

.ns-cat-pill:hover {
  background: rgba(255, 255, 255, 0.08);
  color: var(--sv-text-primary);
}

.ns-cat-pill.active {
  background: rgba(11, 140, 233, 0.18);
  border-color: var(--sv-primary);
  color: var(--sv-primary-hover);
  font-weight: 600;
}

.ns-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
}

.ns-list {
  flex: 1 1 auto;
  min-height: 120px;
  max-height: 310px;
  overflow-y: auto;
  padding: 6px;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.ns-empty {
  padding: 28px 12px;
  text-align: center;
  color: var(--sv-text-muted);
  font-size: 13px;
}

.ns-item {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 10px;
  border: 1px solid transparent;
  border-radius: 8px;
  background: transparent;
  cursor: pointer;
  text-align: left;
  transition: background-color 0.1s ease, border-color 0.1s ease;
}

.ns-item.active {
  background: rgba(11, 140, 233, 0.16);
  border-color: rgba(49, 185, 244, 0.45);
}

.ns-bar {
  width: 4px;
  height: 28px;
  border-radius: 2px;
  flex: none;
}

.cat-io { background: var(--sv-cat-io); }
.cat-neuron { background: var(--sv-cat-neuron); }
.cat-synapse { background: var(--sv-cat-synapse); }
.cat-shape { background: var(--sv-cat-shape); }

.cat-text-io { color: var(--sv-cat-io); }
.cat-text-neuron { color: var(--sv-cat-neuron); }
.cat-text-synapse { color: var(--sv-cat-synapse); }
.cat-text-shape { color: var(--sv-cat-shape); }

.ns-item-main {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.ns-item-top {
  display: flex;
  align-items: baseline;
  gap: 8px;
}

.ns-item-type {
  font-family: var(--sv-font-mono);
  font-size: 14px;
  font-weight: 700;
  color: var(--sv-text-primary);
}

.ns-item-label {
  font-size: 13px;
  color: var(--sv-text-regular);
}

.ns-item-note {
  font-size: 12px;
  color: var(--sv-text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.ns-item-cat {
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
  flex: none;
  opacity: 0.9;
}

.ns-custom-wrap {
  border-top: 1px solid var(--sv-border);
  background: rgba(20, 21, 24, 0.55);
}

.ns-custom-toggle {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px 12px;
  border: none;
  background: transparent;
  color: var(--sv-text-secondary);
  font-family: var(--sv-font);
  font-size: 12px;
  cursor: pointer;
}

.ns-custom-toggle:hover {
  color: var(--sv-text-primary);
}

.ns-custom-target {
  font-family: var(--sv-font-mono);
  color: var(--sv-primary-hover);
}

.ns-chevron {
  margin-left: auto;
}

.ns-custom-body {
  padding: 4px 12px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.ns-field-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

.ns-field {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.ns-field label {
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.ns-custom-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 4px;
}

.ns-footer {
  padding: 7px 12px;
  border-top: 1px solid var(--sv-border-weak);
  background: rgba(18, 19, 22, 0.7);
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.ns-hint {
  font-size: 11px;
  color: var(--sv-text-muted);
  font-family: var(--sv-font-mono);
}
</style>
