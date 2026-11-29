<template>
  <div class="event-panel">
    <!-- 固定区：标题、导出按钮、光标与用户事件计数都在顶部固定，
         EDF+ 注释再长也只让下面的列表区滚动，导出入口始终可见可达 -->
    <div class="event-panel-top">
      <div class="event-panel-head">{{ t('eeg.panelTitle') }}</div>
      <!-- 导出（页壳弹确认/组装/下载；零标注先确认） -->
      <button class="event-panel-export" @click="emit('export')">
        {{ t('eeg.exportEvents') }}
      </button>
      <!-- 光标位置（1/2/3 的插入点） -->
      <div class="event-panel-cursor">{{ t('eeg.cursorAt', { t: fmtS(cursorS) }) }}</div>
      <div v-if="events.length > 0" class="event-panel-counts">
        <span v-for="row in eventCountRows" :key="row.label" class="event-count-chip">
          <span class="event-dot" :style="{ background: row.color }" />{{ row.name }} ×{{ row.count }}
        </span>
      </div>
    </div>

    <!-- 列表区：独立滚动，与固定区分离 -->
    <div class="event-panel-scroll">
      <!-- 用户标注事件列表：时间 + 标签，点击跳转（跳转 emit 给页壳） -->
      <div class="event-panel-section">
        <div class="event-panel-section-title">{{ t('eeg.userEventsTitle') }}</div>
        <template v-if="events.length > 0">
          <button
            v-for="(ev, i) in shownEvents"
            :key="`e${i}`"
            class="event-panel-row"
            @click="emit('jump', ev.onsetS)"
          >
            <span class="event-dot" :style="{ background: labelColor(ev.label) }" />
            <span class="event-row-time">{{ fmtS(ev.onsetS) }}</span>
            <span class="event-row-label">{{ eventRowLabel(ev) }}</span>
          </button>
          <div v-if="events.length > SHOW_CAP" class="event-panel-more">
            {{ t('eeg.listMore', { n: events.length - SHOW_CAP }) }}
          </div>
        </template>
        <div v-else class="event-panel-empty">{{ t('eeg.userEventsEmpty') }}</div>
      </div>

      <!-- EDF+ 注释只读列表（与用户事件区分：灰色斜体样式、不可点） -->
      <div class="event-panel-section">
        <div class="event-panel-section-title">{{ t('eeg.annotationsTitle') }}</div>
        <template v-if="annotations.length > 0">
          <div v-for="(a, i) in shownAnnotations" :key="`a${i}`" class="event-panel-row event-panel-anno">
            <span class="event-dot event-dot-anno" />
            <span class="event-row-time">{{ fmtS(a.onsetS) }}</span>
            <span class="event-row-label">{{ annoText(a) }}</span>
          </div>
          <div v-if="annotations.length > SHOW_CAP" class="event-panel-more">
            {{ t('eeg.listMore', { n: annotations.length - SHOW_CAP }) }}
          </div>
        </template>
        <div v-else class="event-panel-empty">{{ t('eeg.annotationsEmpty') }}</div>
      </div>
    </div>

    <div class="event-panel-foot">{{ t('eeg.hotkeysHint') }}</div>
  </div>
</template>

<script>
/**
 * EventPanel：EDF 线事件侧栏（对齐 NwbView 的 LabelPanel 版式）。
 * 内容：顶部固定区（标题、导出标注 TSV 按钮、光标位置、按标签的用户事件计数）、
 * 独立滚动的列表区（用户标注事件列表，点击 emit('jump', t) 跳转 + EDF+ 注释只读
 * 列表，灰色样式与用户事件区分视觉）、底部固定快捷键提示。

 * 本组件无状态：事件与注释都是页壳传入的只读清单。
 */
import { computed } from 'vue';
import { t } from '../../i18n/index.js';

/** 每个清单最多渲染的条数（超出部分显示"还有 n 条"，防数千注释卡 DOM） */
const SHOW_CAP = 300;

/** 标签 -> 主题色变量（与 WaveView 事件轨同一张表） */
const LABEL_VAR = {
  artifact: '--sv-warning-bright',
  spike: '--sv-danger',
  mark: '--sv-primary-hover',
};
const LABEL_I18N = {
  artifact: 'eeg.labelArtifact',
  spike: 'eeg.labelSpike',
  mark: 'eeg.labelMark',
};

export default {
  name: 'EventPanel',
  props: {
    /** 用户标注事件（eventStore 冻结快照，onsetS 升序） */
    events: { type: Array, default: () => [] },
    /** EDF+ 注释（只读；[{onsetS, durationS, text}]） */
    annotations: { type: Array, default: () => [] },
    /** 光标时间（秒） */
    cursorS: { type: Number, default: 0 },
  },
  emits: ['jump', 'export'],
  setup(props, { emit }) {
    const varCache = {};
    const cssVar = (name) => {
      if (!(name in varCache)) {
        varCache[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#808080';
      }
      return varCache[name];
    };
    const labelColor = (lab) => (lab && LABEL_VAR[lab] ? cssVar(LABEL_VAR[lab]) : cssVar('--sv-text-secondary'));
    const labelName = (lab) => (lab && LABEL_I18N[lab] ? t(LABEL_I18N[lab]) : String(lab ?? ''));

    /** 事件行标签文本：标签名 + 时长（拖选打标产生的带时长事件） */
    const eventRowLabel = (ev) => {
      const name = labelName(ev.label);
      return ev.durationS != null && ev.durationS > 0 ? `${name} · ${fmtS(ev.durationS)}` : name;
    };

    /** 秒 -> 显示文本（自适应精度；1 位小数起步，>= 60s 转 m:ss.s） */
    const fmtS = (v) => {
      const x = Number(v) || 0;
      if (Math.abs(x) >= 60) {
        const m = Math.floor(x / 60);
        const s = x - m * 60;
        return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
      }
      return `${Math.round(x * 10) / 10}s`;
    };

    /** 注释显示文本：text 为主，无 text 时给时长占位 */
    const annoText = (a) => {
      const txt = (a.text ?? '').trim();
      if (txt) return txt;
      return a.durationS != null ? `${fmtS(a.durationS)}` : '—';
    };

    const shownEvents = computed(() => props.events.slice(0, SHOW_CAP));
    const shownAnnotations = computed(() => props.annotations.slice(0, SHOW_CAP));

    const eventCountRows = computed(() => Object.keys(LABEL_VAR).map((lab) => ({
      label: lab,
      name: labelName(lab),
      color: labelColor(lab),
      count: props.events.filter((e) => e.label === lab).length,
    })));

    return {
      t,
      emit,
      SHOW_CAP,
      fmtS,
      labelColor,
      labelName,
      eventRowLabel,
      annoText,
      shownEvents,
      shownAnnotations,
      eventCountRows,
    };
  },
};
</script>

<style scoped>
.event-panel {
  width: 280px;
  flex: none;
  background: var(--sv-bg-panel);
  border-left: 1px solid var(--sv-border);
  display: flex;
  flex-direction: column;
  font-size: 14px;
  user-select: none;
}

/* ---- 顶部固定区：标题 + 导出按钮 + 光标 + 事件计数，不随列表滚动 ---- */
.event-panel-top {
  flex: none;
  padding: 10px 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  border-bottom: 1px solid var(--sv-border);
}

.event-panel-head {
  color: var(--sv-text-regular);
  font-weight: 600;
}

/* ---- 列表区：独立滚动（长注释不把导出按钮顶出面板）---- */
.event-panel-scroll {
  flex: 1;
  min-height: 0;
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  overflow-y: auto;
}

.event-panel-cursor {
  color: var(--sv-text-primary);
  font-family: var(--sv-font-mono);
  font-size: 13px;
}

.event-panel-section {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.event-panel-section-title {
  color: var(--sv-text-secondary);
  font-size: 12px;
  font-weight: 600;
  margin-bottom: 2px;
}

.event-panel-row {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  padding: 4px 8px;
  background: var(--sv-bg-base);
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  color: var(--sv-text-regular);
  font-size: 13px;
  text-align: left;
}

/* 用户事件行是按钮（可点跳转）；EDF+ 注释行是纯展示 div（只读，样式区分：灰、斜体） */
button.event-panel-row {
  cursor: pointer;
}

button.event-panel-row:hover {
  background: var(--sv-bg-node-hover);
  color: var(--sv-text-primary);
}

.event-panel-anno {
  color: var(--sv-text-secondary);
  font-style: italic;
  cursor: default;
}

.event-dot {
  flex: none;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--sv-text-secondary);
}

.event-dot-anno {
  background: var(--sv-text-secondary);
  opacity: 0.5;
}

.event-row-time {
  flex: none;
  width: 64px;
  color: var(--sv-text-primary);
  font-family: var(--sv-font-mono);
  font-size: 12px;
}

.event-row-label {
  flex: 1 1 auto;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.event-panel-empty {
  color: var(--sv-text-secondary);
  font-size: 13px;
}

.event-panel-more {
  color: var(--sv-text-secondary);
  font-size: 12px;
}

.event-panel-counts {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 4px;
}

.event-count-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 1px 8px;
  border: 1px solid var(--sv-border);
  border-radius: 999px;
  font-size: 12px;
  color: var(--sv-text-regular);
}

/* ---- 底部固定区：快捷键提示 ---- */
.event-panel-foot {
  flex: none;
  padding: 10px 14px;
  border-top: 1px solid var(--sv-border);
  color: var(--sv-text-secondary);
  font-size: 12px;
  text-align: center;
}

/* 导出：固定区常驻主按钮（对齐 LabelPanel 的导出样式） */
.event-panel-export {
  width: 100%;
  padding: 8px 10px;
  color: #0a1e30;
  background: var(--sv-primary);
  border: 1px solid var(--sv-primary);
  border-radius: var(--sv-radius);
  font-weight: 600;
  font-size: 13px;
  cursor: pointer;
}

.event-panel-export:hover {
  background: var(--sv-primary-hover);
  border-color: var(--sv-primary-hover);
  color: #0a1e30;
}
</style>
