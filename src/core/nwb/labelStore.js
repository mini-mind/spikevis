/**
 * 标签状态 + 自含撤销历史（CONSOLIDATION 裁定四）。
 *
 * 行为对齐 src/core/nir/history.js 的 createHistory（不可变快照 + 历史标注 +
 * 上限 200 + 超限丢最旧），但**自含实现、不 import src/core/**——
 * src/core/nwb/ 整目录搬迁时不得拖编辑器依赖（design-tech §1.1 边界规则）。
 * 快照栈本体（past/future/commit/undo/redo/reset）约 30 行。
 *
 * 状态 = { 行号: 'good'|'mua'|'noise' } 的普通对象；每次 apply/clearMany/undo/redo
 * 生成新快照（Object.freeze，调用方改不动历史），订阅者整体换引用。
 * 纯 JS 零依赖（不 import vue / h5wasm），node --test 直接可测；
 * 历史标注用结构化 { code, params }（data.act.* 的 i18n key），本模块不做翻译。
 */

/** 合法标签值（good/mua/noise；未打标 = 快照里没有该行键） */
export const LABEL_VALUES = Object.freeze(['good', 'mua', 'noise']);

/**
 * 建一个标签仓库。
 * @param initialLabels 初始快照（换文件恢复用；一般传 {}）
 * @param opts.limit    历史栈上限（默认 200，超限丢最旧，与 createHistory 一致）
 * @param opts.n        单元总数；给了才做行号上界检查与 unlabeled 计数（null = 不设上界）
 */
export function createLabelStore(initialLabels = {}, opts = {}) {
  const { limit = 200, n = null } = opts;
  let current = Object.freeze({ ...initialLabels });
  let past = []; // { labels, label } 栈，栈顶 = 当前前一版（对齐 createHistory）
  let future = []; // undo 之后可 redo 的版本
  const listeners = new Set();

  const checkRow = (row) => {
    const r = Number(row);
    if (!Number.isInteger(r) || r < 0 || (n !== null && r >= n)) {
      throw new RangeError(`unit 行号越界：${row}（n=${n}）`);
    }
    return r;
  };
  const checkRows = (rows) => [...new Set(rows.map(checkRow))].sort((a, b) => a - b);
  const emit = () => {
    for (const fn of listeners) fn(current);
  };
  const commit = (next, historyLabel) => {
    past.push({ labels: current, label: historyLabel });
    if (past.length > limit) past.shift();
    future = [];
    current = next;
    emit();
    return current;
  };

  return {
    /** 某行当前标签（未打标返回 undefined）；行号越界抛 RangeError */
    get(row) {
      return current[checkRow(row)];
    },
    /** 当前快照（冻结对象；只读） */
    snapshot() {
      return current;
    },
    /** 给一批行打同一标签；无实际变化时不产生历史版本 */
    apply(rows, label) {
      if (!LABEL_VALUES.includes(label)) {
        throw new Error(`未知标签：${String(label)}（可用：${LABEL_VALUES.join('/')}）`);
      }
      const rs = checkRows(rows);
      if (rs.length === 0) return current;
      const next = { ...current };
      for (const r of rs) next[r] = label;
      if (sameLabels(next, current)) return current;
      return commit(Object.freeze(next), { code: 'data.act.label', params: { n: rs.length, label } });
    },
    /** 清除一批行的标签；无实际变化时不产生历史版本 */
    clearMany(rows) {
      const rs = checkRows(rows);
      if (rs.length === 0) return current;
      const next = { ...current };
      for (const r of rs) delete next[r];
      if (sameLabels(next, current)) return current;
      return commit(Object.freeze(next), { code: 'data.act.clear', params: { n: rs.length } });
    },
    /** 全文件计数：{ good, mua, noise, unlabeled }（n 未设时 unlabeled 为 null） */
    counts() {
      const c = { good: 0, mua: 0, noise: 0 };
      for (const lab of Object.values(current)) {
        if (lab in c) c[lab] += 1;
      }
      c.unlabeled = n === null ? null : Math.max(0, n - (c.good + c.mua + c.noise));
      return c;
    },
    labeledCount() {
      return Object.keys(current).length;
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
      future.push({ labels: current, label: entry.label });
      current = entry.labels;
      emit();
      return current;
    },
    redo() {
      if (future.length === 0) return null;
      const entry = future.pop();
      past.push({ labels: current, label: entry.label });
      current = entry.labels;
      emit();
      return current;
    },
    /** 最近一次提交的历史标注（菜单显示"撤销打标：xxx"用） */
    lastLabel() {
      return past.length > 0 ? past[past.length - 1].label : '';
    },
    /** 下一次 redo 会重做的操作标注 */
    nextRedoLabel() {
      return future.length > 0 ? future[future.length - 1].label : '';
    },
    /** 清空历史并重置为给定快照（换文件时标签与历史一并清空，design-UX §2.6） */
    reset(labels = {}) {
      current = Object.freeze({ ...labels });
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

/** 两个快照是否内容相同（键集合与值都一致） */
function sameLabels(a, b) {
  const ka = Object.keys(a);
  const kb = Object.keys(b);
  if (ka.length !== kb.length) return false;
  for (const k of ka) {
    if (a[k] !== b[k]) return false;
  }
  return true;
}
