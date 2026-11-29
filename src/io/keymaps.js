/**
 * 快捷键键位表：三线 + 全局的唯一键位事实源（纯数据 + 纯函数，零依赖）。
 *
 * 结构：
 *  - KEY_GROUPS：展示/测试用的分组清单（全局 + editor + edf + nwb），每组
 *    { id, titleKey, combos }，combos = { 规范化组合键 -> action 语义 id }；
 *  - GLOBAL_KEYS / ROUTE_KEYS：分派用的查表对象（从 KEY_GROUPS 派生，App.vue 用）；
 *  - ACTION_IDS：语义 id 白名单（测试断言用）；
 *  - ACTION_DESC_KEYS：语义 id -> DocsDialog 快捷键总表的 i18n 文案 key；
 *  - normalizeCombo / keyComboOf / keyComboCandidates：键帽规范化与事件 -> 组合键
 *    候选（App.vue 分派用）；displayCombo：组合键 -> 展示键帽（顶栏 tooltip 与
 *    DocsDialog 总表用）。
 *
 * 键帽口径：按 e.key（键帽字符）匹配；修饰键规范化排序
 * [ctrl, alt, shift]，键帽小写。ctrl 与 meta 合并（Mac 的 Cmd 等价 Ctrl）。
 * 浏览器红线（永不绑定）：Ctrl+T / Ctrl+W / Ctrl+N——测试锁定。
 */

/** 修饰键规范化顺序 */
const MOD_ORDER = ['ctrl', 'alt', 'shift'];

/** 特殊键帽的展示名（displayCombo 用；值即展示串） */
const KEY_DISPLAY_NAMES = {
  arrowleft: '←',
  arrowright: '→',
  arrowup: '↑',
  arrowdown: '↓',
  enter: 'Enter',
  escape: 'Esc',
  delete: 'Del',
  backspace: '⌫',
  home: 'Home',
  end: 'End',
};

/**
 * 规范化一个手写组合键串（'Ctrl+S' / 'shift+ctrl+Z' / 'ArrowLeft'）：
 * 修饰键小写并按 [ctrl, alt, shift] 排序，主键帽小写。
 * 测试与查表都用规范化形态；键位表里的键必须是规范化形态。
 */
export function normalizeCombo(combo) {
  if (typeof combo !== 'string') return '';
  const parts = combo.split('+').map((p) => p.trim().toLowerCase()).filter((p) => p.length > 0);
  const mods = MOD_ORDER.filter((m) => parts.includes(m));
  const key = parts.filter((p) => !MOD_ORDER.includes(p)).join('+');
  if (!key) return '';
  return [...mods, key].join('+');
}

/**
 * 键盘事件 -> 规范化组合键（App.vue 分派用）。e.key 是键帽字符：
 * 单字符取小写（Ctrl+S 的 e.key 仍是 's'；Shift+N 的 e.key 是 'N' -> 'n'），
 * 多字符功能键取小写（'Escape' -> 'escape'、'ArrowLeft' -> 'arrowleft'）。
 * ctrl 与 meta 合并为 ctrl；不是可匹配事件时返回 null。
 */
export function keyComboOf(event) {
  if (!event || typeof event.key !== 'string' || event.key.length === 0) return null;
  const mods = [];
  if (event.ctrlKey || event.metaKey) mods.push('ctrl');
  if (event.altKey) mods.push('alt');
  if (event.shiftKey) mods.push('shift');
  return [...mods, event.key.toLowerCase()].join('+');
}

/**
 * Shift 组合的键帽回退（App.vue 分派用）：US 布局下 Shift+数字的 e.key 是移位
 * 字符（Shift+1 -> '!'），按 e.key 组不出 'shift+1'；用 e.code 推回主键帽。
 * 只对 Digit0-9 / KeyA-Z 生效，且只在按着 Shift 时有意义；返回 'shift+<键帽>' 或 null。
 */
export function shiftComboFromCode(event) {
  if (!event || !event.shiftKey || typeof event.code !== 'string') return null;
  const dm = /^Digit(\d)$/.exec(event.code);
  if (dm) return `shift+${dm[1]}`;
  const km = /^Key([A-Za-z])$/.exec(event.code);
  if (km) return `shift+${km[1].toLowerCase()}`;
  return null;
}

/**
 * 事件 -> 按序尝试的组合键候选（第一个命中查表项的生效）：
 *  1. 按 e.key 组出的规范化组合（主候选）；
 *  2. 按着 Shift 且主键是单字符时，去掉 shift 的同键帽组合——旧版 NwbView/EegView
 *     用裸 e.key 查表，Shift+N 也触发 n 的语义；这里保持该行为（只影响字母/符号，
 *     不影响 Shift+数字：US 布局 Shift+1 的 e.key 是 '!'，去 shift 后仍是 '!'，查不到表）；
 *  3. shiftComboFromCode 的 'shift+数字/字母'——兜住 US 布局 Shift+1 的键帽。
 * 候选顺序保证 Ctrl+Shift+Z 命中"重做"而不会落到"撤销"。
 */
export function keyComboCandidates(event) {
  const out = [];
  const primary = keyComboOf(event);
  if (primary) out.push(primary);
  if (event && event.shiftKey && primary && primary.split('+').pop().length === 1) {
    const noShift = primary.split('+').filter((m) => m !== 'shift').join('+');
    if (!out.includes(noShift)) out.push(noShift);
  }
  const fromCode = shiftComboFromCode(event);
  if (fromCode && !out.includes(fromCode)) out.push(fromCode);
  return out;
}

/** 组合键 -> 展示键帽（顶栏 tooltip / DocsDialog 总表）：'ctrl+s' -> 'Ctrl+S' */
export function displayCombo(combo) {
  const norm = normalizeCombo(combo);
  if (!norm) return '';
  const parts = norm.split('+');
  const key = parts[parts.length - 1];
  const keyLabel = KEY_DISPLAY_NAMES[key] || (key.length === 1 ? key.toUpperCase() : key);
  const modLabels = parts.slice(0, -1).map((m) => m.charAt(0).toUpperCase() + m.slice(1));
  return [...modLabels, keyLabel].join('+');
}

// ---- 语义 id 白名单（分派层 switch 的 case 全集；测试锁定） ----
export const ACTION_IDS = Object.freeze(new Set([
  // 全局（所有 route）
  'global.docs',
  'global.openFile',
  'global.export',
  'global.escape',
  // 撤销/重做（三线通用；home 线无历史，分派层兜底不动）
  'history.undo',
  'history.redo',
  // 编辑器（editor route）
  'editor.zoomIn',
  'editor.zoomOut',
  'editor.zoomReset',
  'editor.fitAll',
  'editor.fitSelection',
  'editor.selectAll',
  'editor.copy',
  'editor.paste',
  'editor.duplicate',
  'editor.deleteSelection',
  'editor.editSelected',
  'editor.search',
  'editor.newNode',
  // NWB 打标（nwb route）
  'nwb.labelGood',
  'nwb.labelMua',
  'nwb.labelNoise',
  'nwb.clearLabels',
  'nwb.nextUnlabeled',
  'nwb.unitPrev',
  'nwb.unitNext',
  'nwb.pagePrev',
  'nwb.pageNext',
  // EEG 波形（edf route）
  'edf.insertArtifact',
  'edf.insertSpike',
  'edf.insertMark',
  'edf.removeNearest',
  'edf.scrollLeft',
  'edf.scrollRight',
  'edf.pagePrev',
  'edf.pageNext',
  'edf.windowNarrow',
  'edf.windowWiden',
]));

/** 语义 id -> DocsDialog 快捷键总表文案 key（双语齐全由测试锁定） */
export const ACTION_DESC_KEYS = Object.freeze({
  'global.docs': 'docs.kGlobalDocs',
  'global.openFile': 'docs.kGlobalOpen',
  'global.export': 'docs.kGlobalExport',
  'global.escape': 'docs.kGlobalEscape',
  'history.undo': 'docs.keysUndo',
  'history.redo': 'docs.keysRedo',
  'editor.zoomIn': 'docs.kEditorZoomIn',
  'editor.zoomOut': 'docs.kEditorZoomOut',
  'editor.zoomReset': 'docs.kEditorZoomReset',
  'editor.fitAll': 'docs.kEditorFitAll',
  'editor.fitSelection': 'docs.kEditorFitSelection',
  'editor.selectAll': 'docs.kEditorSelectAll',
  'editor.copy': 'docs.kEditorCopy',
  'editor.paste': 'docs.kEditorPaste',
  'editor.duplicate': 'docs.kEditorDuplicate',
  'editor.deleteSelection': 'docs.kEditorDelete',
  'editor.editSelected': 'docs.kEditorEditSelected',
  'editor.search': 'docs.kEditorSearch',
  'editor.newNode': 'docs.kEditorNewNode',
  'nwb.labelGood': 'docs.keys1Nwb',
  'nwb.labelMua': 'docs.keys2Nwb',
  'nwb.labelNoise': 'docs.keys3Nwb',
  'nwb.clearLabels': 'docs.keys0Nwb',
  'nwb.nextUnlabeled': 'docs.keysNNwb',
  'nwb.unitPrev': 'docs.kNwbUnitPrev',
  'nwb.unitNext': 'docs.kNwbUnitNext',
  'nwb.pagePrev': 'docs.kNwbPagePrev',
  'nwb.pageNext': 'docs.kNwbPageNext',
  'edf.insertArtifact': 'docs.keys1Eeg',
  'edf.insertSpike': 'docs.keys2Eeg',
  'edf.insertMark': 'docs.keys3Eeg',
  'edf.removeNearest': 'docs.keys0Eeg',
  'edf.scrollLeft': 'docs.kEegScrollLeft',
  'edf.scrollRight': 'docs.kEegScrollRight',
  'edf.pagePrev': 'docs.kEegPagePrev',
  'edf.pageNext': 'docs.kEegPageNext',
  'edf.windowNarrow': 'docs.kEegWindowNarrow',
  'edf.windowWiden': 'docs.kEegWindowWiden',
});

// ---- 键位表本体（键 = 规范化组合键；值 = ACTION_IDS 内的语义 id）----
// 浏览器红线：Ctrl+T / Ctrl+W / Ctrl+N 永不出现（测试锁定）；
// Ctrl+S/F/D/O/A 接管（分派层对命中的键一律 preventDefault）。
export const KEY_GROUPS = Object.freeze([
  {
    id: 'global',
    titleKey: 'docs.keysGroupGlobal',
    combos: Object.freeze({
      '?': 'global.docs',
      'ctrl+o': 'global.openFile',
      'ctrl+s': 'global.export',
      'escape': 'global.escape',
    }),
  },
  {
    id: 'editor',
    titleKey: 'docs.keysGroupEditor',
    combos: Object.freeze({
      'ctrl+=': 'editor.zoomIn',
      'ctrl+-': 'editor.zoomOut',
      'ctrl+0': 'editor.zoomReset',
      'shift+1': 'editor.fitAll',
      'shift+2': 'editor.fitSelection',
      'ctrl+a': 'editor.selectAll',
      'ctrl+c': 'editor.copy',
      'ctrl+v': 'editor.paste',
      'ctrl+d': 'editor.duplicate',
      'delete': 'editor.deleteSelection',
      'backspace': 'editor.deleteSelection',
      'enter': 'editor.editSelected',
      'ctrl+f': 'editor.search',
      'n': 'editor.newNode',
      'ctrl+z': 'history.undo',
      'ctrl+shift+z': 'history.redo',
      'ctrl+y': 'history.redo',
    }),
  },
  {
    id: 'edf',
    titleKey: 'docs.keysGroupEeg',
    combos: Object.freeze({
      '1': 'edf.insertArtifact',
      '2': 'edf.insertSpike',
      '3': 'edf.insertMark',
      '0': 'edf.removeNearest',
      'arrowleft': 'edf.scrollLeft',
      'arrowright': 'edf.scrollRight',
      'shift+arrowleft': 'edf.pagePrev',
      'shift+arrowright': 'edf.pageNext',
      'home': 'edf.windowNarrow',
      'end': 'edf.windowWiden',
      'ctrl+z': 'history.undo',
      'ctrl+shift+z': 'history.redo',
    }),
  },
  {
    id: 'nwb',
    titleKey: 'docs.keysGroupNwb',
    combos: Object.freeze({
      '1': 'nwb.labelGood',
      '2': 'nwb.labelMua',
      '3': 'nwb.labelNoise',
      '0': 'nwb.clearLabels',
      'n': 'nwb.nextUnlabeled',
      'arrowup': 'nwb.unitPrev',
      'arrowdown': 'nwb.unitNext',
      'shift+arrowleft': 'nwb.pagePrev',
      'shift+arrowright': 'nwb.pageNext',
      'ctrl+z': 'history.undo',
      'ctrl+shift+z': 'history.redo',
    }),
  },
]);

/** 分派查表：全局键（所有 route 生效） */
export const GLOBAL_KEYS = Object.freeze(
  Object.fromEntries(Object.entries(KEY_GROUPS[0].combos))
);

/** 分派查表：route -> { 组合键 -> 语义 id }（键位表按 route 分组的视图） */
export const ROUTE_KEYS = Object.freeze(
  Object.fromEntries(KEY_GROUPS.filter((g) => g.id !== 'global').map((g) => [g.id, g.combos]))
);

/** 允许按键自动重复（长按连发）的语义 id：滚动/翻页/缩放/单元导航这类连续动作 */
export const REPEATABLE_ACTIONS = Object.freeze(new Set([
  'editor.zoomIn',
  'editor.zoomOut',
  'nwb.unitPrev',
  'nwb.unitNext',
  'nwb.pagePrev',
  'nwb.pageNext',
  'edf.scrollLeft',
  'edf.scrollRight',
  'edf.pagePrev',
  'edf.pageNext',
]));
