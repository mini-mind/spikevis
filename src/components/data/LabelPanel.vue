<template>
  <div class="label-panel">
    <div class="label-panel-head">{{ t('data.panelTitle') }}</div>
    <div class="label-panel-body">
      <!-- 已选单元：当前标签 + 打标按钮（无选中时只给提示，design-UX §2.5） -->
      <template v-if="selected.length > 0">
        <div class="label-panel-sel">{{ t('data.panelMulti', { n: selected.length }) }}</div>
        <div class="label-panel-current">
          <span class="label-panel-current-label">{{ t('data.panelCurrent') }}</span>
          <span class="label-panel-dot" :style="{ background: currentInfo.color }" />
          <span class="label-panel-current-text">{{ currentInfo.text }}</span>
        </div>
        <div class="label-panel-buttons">
          <button
            v-for="lab in LABELS"
            :key="lab"
            class="label-panel-btn"
            :data-label="lab"
            @click="emit('label', lab)"
          >
            <span class="label-panel-dot" :style="{ background: labelColor(lab) }" />
            <span class="label-panel-btn-name">{{ t(LABEL_I18N[lab]) }}</span>
            <span class="label-panel-key">{{ LABEL_KEYS[lab] }}</span>
          </button>
          <button class="label-panel-btn label-panel-clear" data-label="clear" @click="emit('clear')">
            <span class="label-panel-btn-name">{{ t('data.clearLabel') }}</span>
            <span class="label-panel-key">0</span>
          </button>
        </div>
      </template>
      <div v-else class="label-panel-empty">{{ t('data.panelEmpty') }}</div>

      <!-- 全文件计数（design-UX §1.1：good/mua/noise/未打标各多少） -->
      <div class="label-panel-counts">
        <div v-for="row in countRows" :key="row.name" class="label-panel-count-row">
          <span class="label-panel-dot" :style="{ background: row.color }" />
          <span class="label-panel-count-name">{{ row.name }}</span>
          <span class="label-panel-count-num">{{ row.count }}</span>
        </div>
      </div>

      <button class="label-panel-btn label-panel-next" @click="emit('next')">
        {{ t('data.nextUnlabeled') }}
      </button>

      <div class="label-panel-hint">{{ t('data.hotkeysHint') }}</div>

      <!-- 导出（B4 真实现）：生成 phy 会话包 zip 下载；打标为零时由 DataView 弹确认框 -->
      <button class="label-panel-btn label-panel-export" @click="emit('export')">
        {{ t('data.exportLabels') }}
      </button>
    </div>
  </div>
</template>

<script>
/**
 * LabelPanel：标签侧栏（design-UX §1.1 右栏 280px；B3 真实现，B4 起含真导出入口）。
 * 内容：已选单元的当前标签、[good][mua][noise][清除] 四按钮（等同按 1/2/3/0）、
 * [下一个未打标] 按钮、全文件计数、快捷键提示、[导出打标结果] 按钮（emit 给 DataView）。
 * 打标/导出动作一律 emit 给 DataView（labelStore 与导出组装都在那里），本组件无状态。
 */
import { computed } from 'vue';
import { t } from '../../i18n/index.js';

/** 标签 -> 主题色变量（与 UnitList/RasterView 同一张表；颜色只在 theme.css 定义） */
export const LABEL_VAR = {
  good: '--sv-success-bright',
  mua: '--sv-warning-bright',
  noise: '--sv-danger',
};
const LABELS = ['good', 'mua', 'noise'];
const LABEL_KEYS = { good: '1', mua: '2', noise: '3' };
/** 标签 -> i18n key（data.labelGood/Mua/Noise；不可用小写拼接，键是驼峰） */
const LABEL_I18N = { good: 'data.labelGood', mua: 'data.labelMua', noise: 'data.labelNoise' };

export default {
  name: 'LabelPanel',
  props: {
    /** 选中行号数组 */
    selected: { type: Array, default: () => [] },
    /** { 行号: 'good'|'mua'|'noise' }（frozen 快照镜像） */
    labels: { type: Object, default: () => ({}) },
    /** 全文件计数 { good, mua, noise, unlabeled } */
    counts: { type: Object, default: () => ({ good: 0, mua: 0, noise: 0, unlabeled: 0 }) },
  },
  emits: ['label', 'clear', 'next', 'export'],
  setup(props, { emit }) {
    const varCache = {};
    const cssVar = (name) => {
      if (!(name in varCache)) {
        varCache[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#808080';
      }
      return varCache[name];
    };
    const labelColor = (lab) => (lab && LABEL_VAR[lab] ? cssVar(LABEL_VAR[lab]) : cssVar('--sv-text-secondary'));
    const labelName = (lab) => (lab ? t(LABEL_I18N[lab]) : t('data.labelNone'));

    /** 已选单元的当前标签：单状态直接显示；混合状态按类计数（如 good ×2 · 未打标 ×1） */
    const currentInfo = computed(() => {
      const labs = props.selected.map((r) => props.labels[r] ?? null);
      const distinct = [...new Set(labs)];
      if (distinct.length === 1) {
        const lab = distinct[0];
        return { text: labelName(lab), color: labelColor(lab) };
      }
      const segs = distinct.map((lab) => {
        const n = labs.filter((x) => x === lab).length;
        return `${labelName(lab)} ×${n}`;
      });
      return { text: segs.join(' · '), color: cssVar('--sv-text-secondary') };
    });

    /** 侧栏计数行（含未打标灰点） */
    const countRows = computed(() => {
      const c = props.counts || {};
      return [
        ...LABELS.map((lab) => ({ name: labelName(lab), count: c[lab] ?? 0, color: labelColor(lab) })),
        { name: t('data.labelNone'), count: c.unlabeled ?? 0, color: cssVar('--sv-text-secondary') },
      ];
    });

    return { t, emit, LABELS, LABEL_KEYS, LABEL_I18N, labelColor, currentInfo, countRows };
  },
};
</script>

<style scoped>
.label-panel {
  width: 280px;
  flex: none;
  background: var(--sv-bg-panel);
  border-left: 1px solid var(--sv-border);
  display: flex;
  flex-direction: column;
  font-size: 14px;
  user-select: none;
}

.label-panel-head {
  padding: 8px 14px;
  border-bottom: 1px solid var(--sv-border);
  color: var(--sv-text-regular);
  font-weight: 600;
}

.label-panel-body {
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  overflow-y: auto;
}

.label-panel-sel {
  color: var(--sv-text-regular);
}

.label-panel-current {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--sv-text-regular);
}

.label-panel-current-label {
  color: var(--sv-text-secondary);
}

.label-panel-current-text {
  color: var(--sv-text-primary);
  font-weight: 600;
}

.label-panel-dot {
  flex: none;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--sv-text-secondary);
}

.label-panel-buttons {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.label-panel-btn {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  background: var(--sv-bg-base);
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  color: var(--sv-text-regular);
  font-size: 13px;
  cursor: pointer;
  text-align: left;
}

.label-panel-btn:hover {
  background: var(--sv-bg-node-hover);
  color: var(--sv-text-primary);
}

.label-panel-btn-name {
  flex: 1 1 auto;
}

.label-panel-key {
  flex: none;
  color: var(--sv-text-secondary);
  font-family: var(--sv-font-mono);
  font-size: 12px;
  border: 1px solid var(--sv-border);
  border-radius: 4px;
  padding: 0 5px;
}

.label-panel-clear:hover {
  color: var(--sv-danger);
}

.label-panel-empty {
  color: var(--sv-text-secondary);
  font-size: 13px;
}

.label-panel-counts {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px;
  background: var(--sv-bg-base);
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
}

.label-panel-count-row {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--sv-text-regular);
}

.label-panel-count-name {
  flex: 1 1 auto;
}

.label-panel-count-num {
  color: var(--sv-text-primary);
  font-family: var(--sv-font-mono);
  font-size: 13px;
}

.label-panel-next {
  justify-content: center;
}

.label-panel-hint {
  color: var(--sv-text-secondary);
  font-size: 12px;
  text-align: center;
}

/* 导出：侧栏常驻主按钮（design-UX §2.7：数据视图核心产出要在界面上看得见） */
.label-panel-export {
  justify-content: center;
  color: #0a1e30;
  background: var(--sv-primary);
  border-color: var(--sv-primary);
  font-weight: 600;
}

.label-panel-export:hover {
  background: var(--sv-primary-hover);
  border-color: var(--sv-primary-hover);
  color: #0a1e30;
}
</style>
