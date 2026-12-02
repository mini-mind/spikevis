/**
 * useKeymaps — 全局快捷键统一分派（从 App.vue 原样拆出；分层轮）。
 *
 * 键位与语义 id 的单一事实源在 src/io/keymaps.js（KEY_GROUPS/ROUTE_KEYS/GLOBAL_KEYS），
 * 这里只做守卫 + 组合键查表（全局优先、再查当前 route）+ 按语义 id 分派到既有函数。
 * 守卫顺序：IME 合成期 -> 输入控件聚焦 -> Element Plus 弹窗打开
 * （整段让位：Esc 关弹窗由弹窗自己处理，其余键不抢弹窗内焦点）。接管的组合键
 * 一律 preventDefault（Ctrl+S 不弹浏览器保存、Ctrl+F 不弹查找、Ctrl+D 不弹书签）。
 */

import { onMounted, onUnmounted } from 'vue';
import { ROUTE_EDITOR } from '../../io/fileRouter.js';
import { GLOBAL_KEYS, ROUTE_KEYS, REPEATABLE_ACTIONS, keyComboCandidates } from '../../io/keymaps.js';

/**
 * @param {{ route: import('vue').Ref<string>, canvasRef: import('vue').Ref<Object|null>,
 *           topBarRef: import('vue').Ref<Object|null>, activeViewRef: import('vue').Ref<Object|null>,
 *           editor: ReturnType<import('./useEditorDoc.js').useEditorDoc>,
 *           editing: ReturnType<import('./useEditorEditing.js').useEditorEditing>,
 *           router: ReturnType<import('./useViewRouter.js').useViewRouter>,
 *           openDocsQuick: ()=>void }} deps
 */
export function useKeymaps({ route, canvasRef, topBarRef, activeViewRef, editor, editing, router, openDocsQuick, onEscape }) {
  const { connectMode } = editor;
  const { canvasMethod, openNewNodeDialog, openNodeSearch, copySelectedNodes, pasteNodes, duplicateSelectedNodes,
    removeSelectedNodes, editSelectedNode } = editing;

  // 分派小工具：当前数据线页壳方法（不存在时静默跳过）
  const viewMethod = (name, ...args) => {
    const dv = activeViewRef.value;
    if (dv && typeof dv[name] === 'function') return dv[name](...args);
    return undefined;
  };

  // Ctrl+O：触发顶栏隐藏 input 的文件选择（与顶栏"打开文件…"同一管线）
  const openFileFromTopBar = () => {
    if (topBarRef.value && typeof topBarRef.value.openFileBrowser === 'function') {
      topBarRef.value.openFileBrowser();
    }
  };

  // Esc 分层：弹窗打开时上面整段让位（弹窗自己关）；否则恢复 route 内 Esc 语义——
  // 编辑器：先退连线模式，再收起左侧抽屉与右键菜单；数据线/主页无既有 Esc 语义。
  const escapeRoute = () => {
    if (route.value !== ROUTE_EDITOR) return;
    if (connectMode.value) {
      connectMode.value = false;
      return;
    }
    if (typeof onEscape === 'function' && onEscape()) return;
    canvasMethod('closeContextMenu');
  };

  // 语义 id -> 动作（分派表；id 全集见 keymaps.js 的 ACTION_IDS，测试锁定）
  const runAction = (actionId) => {
    switch (actionId) {
      // 全局
      case 'global.docs': openDocsQuick(); break
      case 'global.openFile': openFileFromTopBar(); break
      case 'global.export': router.exportCurrentView(); break
      case 'global.escape': escapeRoute(); break
      // 撤销/重做（三线通用；home 线没有 history，undo/redo 兜底不动）
      case 'history.undo': router.undo(); break
      case 'history.redo': router.redo(); break
      // 编辑器画布
      case 'editor.zoomIn': canvasMethod('zoomStep', 1.25); break
      case 'editor.zoomOut': canvasMethod('zoomStep', 1 / 1.25); break
      case 'editor.zoomReset': canvasMethod('zoomReset'); break
      case 'editor.fitAll': canvasMethod('fitAll'); break
      case 'editor.fitSelection': canvasMethod('fitSelection'); break
      case 'editor.selectAll': canvasMethod('selectAllNodes'); break
      case 'editor.search': openNodeSearch(); break
      // 编辑器文档编辑
      case 'editor.copy': copySelectedNodes(); break
      case 'editor.paste': pasteNodes(); break
      case 'editor.duplicate': duplicateSelectedNodes(); break
      case 'editor.deleteSelection': removeSelectedNodes(); break
      case 'editor.editSelected': editSelectedNode(); break
      case 'editor.newNode': openNewNodeDialog(null); break
      // NWB 打标
      case 'nwb.labelGood': viewMethod('applyLabel', 'good'); break
      case 'nwb.labelMua': viewMethod('applyLabel', 'mua'); break
      case 'nwb.labelNoise': viewMethod('applyLabel', 'noise'); break
      case 'nwb.clearLabels': viewMethod('clearSelectedLabels'); break
      case 'nwb.nextUnlabeled': viewMethod('gotoNextUnlabeled'); break
      case 'nwb.unitPrev': viewMethod('navigateUnits', -1); break
      case 'nwb.unitNext': viewMethod('navigateUnits', 1); break
      case 'nwb.pagePrev': viewMethod('pageRaster', -1); break
      case 'nwb.pageNext': viewMethod('pageRaster', 1); break
      // EEG 波形
      case 'edf.insertArtifact': viewMethod('insertEvent', 'artifact'); break
      case 'edf.insertSpike': viewMethod('insertEvent', 'spike'); break
      case 'edf.insertMark': viewMethod('insertEvent', 'mark'); break
      case 'edf.removeNearest': viewMethod('removeNearestEvent'); break
      case 'edf.scrollLeft': viewMethod('scrollWindow', -1); break
      case 'edf.scrollRight': viewMethod('scrollWindow', 1); break
      case 'edf.pagePrev': viewMethod('pagePrev'); break
      case 'edf.pageNext': viewMethod('pageNext'); break
      case 'edf.windowNarrow': viewMethod('windowNarrow'); break
      case 'edf.windowWiden': viewMethod('windowWiden'); break
      default: break // 白名单外不动作（理论不可达：查表只产白名单 id）
    }
  };

  const isDialogOpen = () => {
    if (typeof document === 'undefined') return false
    const overlays = document.querySelectorAll('.el-overlay, .sv-modal-overlay')
    for (const o of overlays) {
      if (o.style && o.style.display === 'none') continue
      return true
    }
    return false
  }
  const handleKeydown = (event) => {
    if (event.isComposing) return // IME 合成期不触发快捷键
    const el = document.activeElement
    if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) {
      return
    }
    if (isDialogOpen()) return
    const routeKeys = ROUTE_KEYS[route.value] || null
    let actionId = null
    for (const combo of keyComboCandidates(event)) {
      actionId = GLOBAL_KEYS[combo] || (routeKeys ? routeKeys[combo] : null) || null
      if (actionId) break
    }
    if (!actionId) return
    event.preventDefault()
    // 非连续动作不跟随按键自动重复（旧版 1/2/3 打标不连发的行为保留）
    if (event.repeat && !REPEATABLE_ACTIONS.has(actionId)) return
    runAction(actionId)
  }

  onMounted(() => {
    window.addEventListener('keydown', handleKeydown)
  });
  onUnmounted(() => {
    window.removeEventListener('keydown', handleKeydown)
  });

  return { runAction };
}
