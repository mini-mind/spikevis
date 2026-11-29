<template>
  <div class="unit-list">
    <!-- 表头（sticky，高度与光栅时间轴一致，行对齐的基准线） -->
    <div class="unit-list-head" :style="{ height: headH + 'px' }">
      <span class="unit-list-title">{{ t('data.listTitle') }} {{ n }}</span>
      <span class="unit-list-col-spikes">{{ t('data.colSpikes') }}</span>
    </div>
    <div
      v-for="r in n"
      :key="r"
      class="unit-row"
      :class="{ 'is-selected': selectedSet.has(r - 1) }"
      :style="{ height: rowHeight + 'px' }"
      :data-row="r - 1"
      @click="onRowClick($event, r - 1)"
    >
      <span class="unit-idx">{{ r - 1 }}</span>
      <span class="unit-dot" :title="dotTitle(r - 1)" :style="{ background: dotColor(r - 1) }" />
      <span class="unit-id">{{ ids[r - 1] }}</span>
      <span class="unit-count">{{ fmtCount(r - 1) }}</span>
    </div>
  </div>
</template>

<script>
/**
 * UnitList：单元列表（design-UX §1.1 左栏 260px）。
 * 行高与光栅行高一致（16px），放在与光栅同一个滚动容器里，天然同步滚动。
 * 标签色点：B3 接 labelStore 后由 labels prop 驱动；B2 全部未打标（灰点）。
 */
import { computed } from 'vue';
import { t } from '../../i18n/index.js';

// 标签 -> 主题色变量（与 design-UX §1.1 一致，颜色只在 theme.css 定义）
export const LABEL_VAR = {
  good: '--sv-success-bright',
  mua: '--sv-warning-bright',
  noise: '--sv-danger',
};

export default {
  name: 'UnitList',
  props: {
    n: { type: Number, default: 0 },
    ids: { type: Array, default: () => [] },
    // spikeOffsets: Int32Array(n+1)，行 r 放电数 = offsets[r+1]-offsets[r]
    spikeOffsets: { type: Object, default: null },
    // { 行号: 'good'|'mua'|'noise' }（B3 起有值；B2 传空对象）
    labels: { type: Object, default: () => ({}) },
    selected: { type: Array, default: () => [] },
    rowHeight: { type: Number, default: 16 },
    headH: { type: Number, default: 28 },
  },
  emits: ['row-click'],
  setup(props, { emit }) {
    const selectedSet = computed(() => new Set(props.selected));

    // 主题取色现读 CSS 变量（NetworkCanvas 同款模式；缓存到模块级 map 由调用方管理，
    // 这里行数少每次读也便宜——2000 行渲染一次共 2000 次 getComputedStyle 可接受？
    // 不行：v-for 每行渲染都会调用，缓存到组件内一次即可（B2 全灰、B3 标签变化整列重渲染）。
    const varCache = {};
    const cssVar = (name) => {
      if (!(name in varCache)) {
        varCache[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#808080';
      }
      return varCache[name];
    };

    const dotColor = (r) => {
      const lab = props.labels ? props.labels[r] : null;
      return lab && LABEL_VAR[lab] ? cssVar(LABEL_VAR[lab]) : cssVar('--sv-text-secondary');
    };
    const dotTitle = (r) => {
      const lab = props.labels ? props.labels[r] : null;
      return lab ? lab : t('data.labelNone');
    };

    const fmtCount = (r) => {
      if (!props.spikeOffsets) return '';
      const c = props.spikeOffsets[r + 1] - props.spikeOffsets[r];
      return Number(c).toLocaleString('en-US');
    };

    // 选法（design-UX §2.4）：单击单选 / Ctrl 加减选 / Shift 范围连选。
    // 修饰键判定在父组件做不了（事件到这就丢了修饰键），这里透传 event。
    const onRowClick = (event, row) => {
      emit('row-click', row, event);
    };

    return { t, selectedSet, dotColor, dotTitle, fmtCount, onRowClick };
  },
};
</script>

<style scoped>
.unit-list {
  width: 260px;
  flex: none;
  background: var(--sv-bg-panel);
  border-right: 1px solid var(--sv-border);
  font-size: 12px;
  user-select: none;
}

.unit-list-head {
  position: sticky;
  top: 0;
  z-index: 3;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 10px;
  background: var(--sv-bg-panel);
  border-bottom: 1px solid var(--sv-border);
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.unit-list-title {
  color: var(--sv-text-regular);
  font-weight: 600;
}

.unit-row {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 0 10px;
  cursor: pointer;
  color: var(--sv-text-regular);
  white-space: nowrap;
}

.unit-row:hover {
  background: var(--sv-bg-node-hover);
}

.unit-row.is-selected {
  background: var(--sv-bg-node-selected);
  color: var(--sv-text-primary);
}

.unit-idx {
  flex: none;
  width: 28px;
  text-align: right;
  color: var(--sv-text-secondary);
  font-family: var(--sv-font-mono);
}

.unit-dot {
  flex: none;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--sv-text-secondary);
}

.unit-id {
  flex: 1 1 auto;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  font-family: var(--sv-font-mono);
}

.unit-count {
  flex: none;
  color: var(--sv-text-secondary);
  font-family: var(--sv-font-mono);
}
</style>
