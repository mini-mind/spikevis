/**
 * 用户标注事件状态 + 自含快照撤销栈（EDF 线；模式对齐 src/core/nwb/labelStore.js）。
 *
 * 事件数据结构 { onsetS, label, durationS?, onsetExact?, durationExact? }：
 * 不绑通道，挂在全局时间轴上（EEG 没有逐通道打标语义）。
 * 快捷键/拖选打标生成的事件 label ∈ EVENT_LABELS（artifact / spike / mark）；
 * 经 importEvents 导入的外部/TSV 事件允许任意不含制表符与换行的字符串标签，且保留
 * onsetExact / durationExact（十进制定点精确值）与超出记录时长的事件，便于往返无损。
 * durationS（可选字段）：事件时长（秒）；点事件不携带该字段或为 0（读侧以
 * `durationS != null && durationS > 0` 判带时长事件）——波形区拖选打标创建的是带时长事件，
 * 1/2/3 快捷键插入的仍是点事件，老快照（无该字段）读回同样按点事件处理。
 *
 * 行为对齐 labelStore / nir history 的快照栈（不可变快照 + 历史标注 + 上限 200 +
 * 超限丢最旧），但**自含实现、不 import src/core 其他域**——src/core/edf/ 整目录
 * 搬迁时不得拖别的域依赖（对齐 labelStore 头注释的边界规则）。快照是按 onsetS
 * 升序的冻结数组（事件对象也冻结），订阅者整体换引用。
 *
 * 纯 JS 零依赖（不 import vue / worker），node --test 直接可测。
 * 历史标注用结构化 { code }（eeg.act.* 的 i18n key，逐标签一个 key，让菜单文案
 * 双语随语言切换即时重建；本模块不做翻译）。时间点用秒（浮点），与 EdfSession
 * 的 onsetS 同一口径。
 */

import { mergeEvents, replaceEvents, exactOnsetOf, exactDurationOf } from './eventsIo.js';

/** 合法标签值（artifact=伪迹 / spike=棘波 / mark=标记；显示名在 UI 层 i18n） */
export const EVENT_LABELS = Object.freeze(['artifact', 'spike', 'mark']);

/** 插入类操作的历史标注 code（逐标签一个 key，UI 按 key 出双语） */
const ADD_CODES = Object.freeze({
  artifact: 'eeg.act.addArtifact',
  spike: 'eeg.act.addSpike',
  mark: 'eeg.act.addMark',
});
/** 删除类操作的历史标注 code */
const REMOVE_CODES = Object.freeze({
  artifact: 'eeg.act.removeArtifact',
  spike: 'eeg.act.removeSpike',
  mark: 'eeg.act.removeMark',
});

/** 默认删除容差（秒）：0 键删"光标附近"最近事件的窗口半径 */
export const DEFAULT_REMOVE_TOLERANCE_S = 2;

/**
 * 建一个事件仓库。
 * @param initialEvents 初始事件数组（换文件恢复用；一般传 []）
 * @param opts.limit    历史栈上限（默认 200，超限丢最旧，与 labelStore 一致）
 * @param opts.maxOnsetS 事件时间上界（= 文件时长；null = 不设上界）
 */
export function createEventStore(initialEvents = [], opts = {}) {
  const { limit = 200, maxOnsetS = null } = opts;
  let current = deepFreezeEvents(normalizeAndSort(initialEvents, maxOnsetS));
  let past = []; // { events, label } 栈，栈顶 = 当前前一版
  let future = []; // undo 之后可 redo 的版本
  const listeners = new Set();

  const emit = () => {
    for (const fn of listeners) fn(current);
  };
  const commit = (next, historyLabel) => {
    past.push({ events: current, label: historyLabel });
    if (past.length > limit) past.shift();
    future = [];
    current = next;
    emit();
    return current;
  };

  const checkOnset = (onsetS) => {
    const t = Number(onsetS);
    if (!Number.isFinite(t) || t < 0) {
      throw new RangeError(`事件时间必须是 >= 0 的有限数，实际 ${onsetS}`);
    }
    if (maxOnsetS !== null && t > maxOnsetS) {
      throw new RangeError(`事件时间 ${t}s 超出文件时长 ${maxOnsetS}s`);
    }
    return t;
  };
  const checkLabel = (label) => {
    if (!EVENT_LABELS.includes(label)) {
      throw new Error(`未知事件标签：${String(label)}（可用：${EVENT_LABELS.join('/')}）`);
    }
    return label;
  };

  return {
    /** 当前快照（冻结数组，按 onsetS 升序；只读） */
    snapshot() {
      return current;
    },
    /**
     * 插入事件：按 onsetS 升序插入（同刻事件按插入序排在后面）；总是产生新版本。
     * durationS 缺省为 null（点事件）；拖选打标传时长（秒）。
     */
    add(onsetS, label, durationS = null) {
      const t = checkOnset(onsetS);
      const lab = checkLabel(label);
      const ev = makeEvent(t, lab, durationS);
      // 二分找插入位（第一个 onsetS > t 的位置：同刻保持先来在后，稳定）
      let lo = 0;
      let hi = current.length;
      while (lo < hi) {
        const m = (lo + hi) >> 1;
        if (current[m].onsetS <= t) lo = m + 1;
        else hi = m;
      }
      const next = current.slice();
      next.splice(lo, 0, ev);
      return commit(deepFreezeEvents(next), { code: ADD_CODES[lab], params: {} });
    },
    /**
     * 删除离 onsetS 最近（含容差内）的一个用户事件；返回被删事件，容差外没有
     * 可删事件时返回 null（不产生历史版本）。同刻并列取最早插入的那个。
     */
    removeNearest(onsetS, toleranceS = DEFAULT_REMOVE_TOLERANCE_S) {
      const t = checkOnset(onsetS);
      const tol = Number(toleranceS);
      if (!Number.isFinite(tol) || tol < 0) {
        throw new RangeError(`容差必须是 >= 0 的有限数，实际 ${toleranceS}`);
      }
      let bestIdx = -1;
      let bestDist = Infinity;
      for (let i = 0; i < current.length; i += 1) {
        const d = Math.abs(current[i].onsetS - t);
        if (d > tol) continue;
        // 距离并列时不替换：数组按 onsetS 升序遍历，先见者 = 同刻里插入最早的
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      if (bestIdx < 0) return null;
      const removed = current[bestIdx];
      const next = current.slice();
      next.splice(bestIdx, 1);
      const historyLabel = REMOVE_CODES[removed.label]
        ? { code: REMOVE_CODES[removed.label], params: {} }
        : { code: 'eeg.act.removeCustom', params: { label: removed.label } };
      commit(deepFreezeEvents(next), historyLabel);
      return removed;
    },
    /**
     * 导入外部/TSV 事件（支持合并或替换，均纳入撤销栈）：
     *  - mode = 'merge'：保留全部已有事件，按精确 onset/duration/label 去重后并入新事件；
     *    若无新增（全部重复）则不产生空历史条目。
     *  - mode = 'replace'：清空已有事件，替换为导入事件（按 onset 升序稳定排序）。
     * 导入路径允许任意不含制表符/换行的字符串标签，且保留 onset 超出 maxOnsetS 的事件。
     * 返回 { events, addedCount, skippedCount }。
     */
    importEvents(incomingEvents, importOpts = {}) {
      const { mode = 'merge' } = importOpts;
      if (mode !== 'merge' && mode !== 'replace') {
        throw new Error(`不支持的导入模式：${String(mode)}`);
      }
      if (!Array.isArray(incomingEvents)) {
        throw new Error('导入事件必须是数组');
      }
      const normalized = incomingEvents.map(normalizeImportedEvent);
      if (mode === 'merge') {
        const { events: next, addedCount, skippedCount } = mergeEvents(current, normalized);
        if (addedCount === 0) {
          return { events: current, addedCount: 0, skippedCount };
        }
        commit(deepFreezeEvents(next), { code: 'eeg.act.importMerge', params: { n: addedCount } });
        return { events: current, addedCount, skippedCount };
      }
      const next = replaceEvents(normalized);
      commit(deepFreezeEvents(next), { code: 'eeg.act.importReplace', params: { n: next.length } });
      return { events: current, addedCount: next.length, skippedCount: 0 };
    },
    /** 事件总数 */
    count() {
      return current.length;
    },
    /** 按标签计数：{ artifact, spike, mark } */
    counts() {
      const c = { artifact: 0, spike: 0, mark: 0 };
      for (const ev of current) {
        if (ev.label in c) c[ev.label] += 1;
      }
      return c;
    },
    canUndo() {
      return past.length > 0;
    },
    canRedo() {
      return future.length > 0;
    },
    undo() {
      if (past.length === 0) return null;
      const entry = past.pop();
      future.push({ events: current, label: entry.label });
      current = entry.events;
      emit();
      return current;
    },
    redo() {
      if (future.length === 0) return null;
      const entry = future.pop();
      past.push({ events: current, label: entry.label });
      current = entry.events;
      emit();
      return current;
    },
    /** 最近一次提交的历史标注（菜单显示"撤销标注：xxx"用） */
    lastLabel() {
      return past.length > 0 ? past[past.length - 1].label : '';
    },
    /** 下一次 redo 会重做的操作标注 */
    nextRedoLabel() {
      return future.length > 0 ? future[future.length - 1].label : '';
    },
    /** 清空历史并重置为给定事件清单（换文件时事件与历史一并清空） */
    reset(events = []) {
      current = deepFreezeEvents(normalizeAndSort(events, maxOnsetS));
      past = [];
      future = [];
      emit();
      return current;
    },
    /** 订阅快照变化；返回退订函数 */
    subscribe(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
  };
}

/** 时长归一（add 与 normalizeAndSort 共用）：null/undefined = 点事件（返回 null，事件对象不带该字段）；数值必须 >= 0 有限，否则拒绝（不静默吞） */
function normalizeDurationS(durationS) {
  if (durationS === null || durationS === undefined) return null;
  const d = Number(durationS);
  if (!Number.isFinite(d) || d < 0) {
    throw new RangeError(`事件时长必须是 >= 0 的有限数或 null，实际 ${durationS}`);
  }
  return d;
}

/** 事件对象构造：点事件不带 durationS 字段（与历史快照形状一致），带时长才挂 */
function makeEvent(onsetS, label, durationS) {
  const dur = normalizeDurationS(durationS);
  return dur === null
    ? Object.freeze({ onsetS, label })
    : Object.freeze({ onsetS, label, durationS: dur });
}

/** 归一 + 升序排序（初始/reset 路径：非法项直接拒绝，不静默吞） */
function normalizeAndSort(events, maxOnsetS) {
  const checked = events.map((ev) => {
    if (!ev || typeof ev !== 'object') {
      throw new Error(`事件必须是 { onsetS, label } 对象，实际 ${String(ev)}`);
    }
    const t = Number(ev.onsetS);
    if (!Number.isFinite(t) || t < 0 || (maxOnsetS !== null && t > maxOnsetS)) {
      throw new RangeError(`事件时间非法：${String(ev.onsetS)}`);
    }
    if (!EVENT_LABELS.includes(ev.label)) {
      throw new Error(`未知事件标签：${String(ev.label)}`);
    }
    return makeEvent(t, ev.label, ev.durationS);
  });
  checked.sort((a, b) => a.onsetS - b.onsetS);
  return checked;
}

/** 冻结事件数组与每个事件对象（对齐 labelStore 的"外部改不动历史"纪律） */
function deepFreezeEvents(events) {
  for (const ev of events) {
    Object.freeze(ev);
    if (ev.onsetExact) Object.freeze(ev.onsetExact);
    if (ev.durationExact) Object.freeze(ev.durationExact);
  }
  return Object.freeze(events);
}

/** 归一导入事件：允许自由字符串标签与超出记录时长的 onset，保留精确十进制表示 */
function normalizeImportedEvent(ev) {
  if (!ev || typeof ev !== 'object') {
    throw new Error(`导入事件必须是对象，实际 ${String(ev)}`);
  }
  const onsetExact = exactOnsetOf(ev);
  if (!onsetExact || onsetExact.numerator < 0n) {
    throw new RangeError(`导入事件时间非法：${String(ev.onsetS)}`);
  }
  const durationExact = exactDurationOf(ev);
  if (!durationExact || durationExact.numerator < 0n) {
    throw new RangeError(`导入事件时长非法：${String(ev.durationS)}`);
  }
  if (ev.label !== null && ev.label !== undefined && typeof ev.label !== 'string') {
    throw new Error(`导入事件标签必须是字符串，实际 ${String(ev.label)}`);
  }
  const label = ev.label === null || ev.label === undefined ? '' : ev.label;
  if (/[\t\r\n]/.test(label)) {
    throw new Error('导入事件标签不能包含制表符或换行符');
  }
  return Object.freeze({
    onsetS: onsetExact.seconds,
    label,
    durationS: durationExact.seconds,
    onsetExact: Object.freeze({
      numerator: onsetExact.numerator,
      denominator: onsetExact.denominator,
      seconds: onsetExact.seconds,
    }),
    durationExact: Object.freeze({
      numerator: durationExact.numerator,
      denominator: durationExact.denominator,
      seconds: durationExact.seconds,
    }),
  });
}
