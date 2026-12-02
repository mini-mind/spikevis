/**
 * useEditorDoc — 编辑器文档状态与历史栈（从 App.vue 原样拆出；分层轮）。
 *
 * 持有：核心文档（doc/fileName 是 documentService 的同一份 ref，服务只读消费、
 * 本层写）、视图模型、校验结论、脏标记、撤销/重做历史、子图视图路径，以及
 * 画布选中/侧栏/连线模式这些"换层要清掉"的文档伴随状态。
 * 职责入口：refreshView（编辑后重建视图）、dispatch（编辑动作统一入口：
 * 警告确认 -> 应用 -> 进历史栈 -> 刷新）、undoDoc/redoDoc、enterSubgraph/navigateTo、
 * handleExport（导出 .nir，先过校验）。
 */

import { ref, computed } from 'vue';
import { ElMessage, ElMessageBox } from 'element-plus';
import { createHistory, suggestGroupName, graphAt } from '../../core/nir/index.js';
import { applyEditAction } from '../../io/editorActions.js';
import { exportNirDocument, buildViewDataAt, clampViewPath } from '../../io/nirIO.js';
import { validateDocument, changedNodeNames, changedNamesAt } from '../../core/nir/validate.js';
import { t, tv, tvError, tLabel } from '../../i18n/index.js';

/**
 * @param {{ documentService: import('../services/documentService.js').DocumentService }} deps
 */
export function useEditorDoc({ documentService }) {
  // doc:核心文档模型(不可变);originalDoc:最近一次载入的文件,用来算"是否已修改"
  const doc = documentService.doc;
  const fileName = documentService.fileName;
  const originalDoc = ref(null);
  const viewData = ref(null);
  const validation = ref(null);
  const changedNames = ref([]);
  const selectedNode = ref(null);
  const sidebarVisible = ref(false);
  const connectMode = ref(false);
  // 画布当前多选的节点 id 清单(成组用)
  const selectedIds = ref([]);
  // 会话序号:每载入一次新文件 +1,画布据此整体重排;编辑不换号,画布只做差量更新
  const loadSeq = ref(0);
  // 历史栈:每次编辑 commit,undo/redo 直接回引用
  const history = createHistory(null);

  // ---- 进入子图:视图层状态 ----
  // viewPath 是从根图出发的子图名序列([] = 根层);它是"视图"状态,不进历史栈——
  // 文档由不可变历史管理,进出子图只是换一层看。撤销删掉所在子图时由
  // refreshView 里的 clampViewPath 夹回上层。
  const viewPath = ref([]);
  const viewKey = computed(() => viewPath.value.join('/'));
  const viewPrefix = computed(() => viewPath.value.join('.'));
  // 当前层局部名 -> 文档全路径键(类型/校验问题的键都是点号限定的全路径)
  const qualifyLocal = (name) => (viewPrefix.value ? `${viewPrefix.value}.${name}` : name);
  const localOfQualified = (q) => {
    if (viewPath.value.length === 0) return q;
    return q.startsWith(`${viewPrefix.value}.`) ? q.slice(viewPrefix.value.length + 1) : null;
  };
  // 校验问题映射到当前层(画布标红用局部名)
  const issueNodeNamesLocal = computed(() => {
    if (viewPath.value.length === 0) return issueNodeNames.value;
    const out = new Set();
    for (const q of issueNodeNames.value) {
      const local = localOfQualified(q);
      if (local) out.add(local);
    }
    return [...out];
  });
  const issueEdgeKeysLocal = computed(() => {
    if (viewPath.value.length === 0) return issueEdgeKeys.value;
    const out = [];
    for (const key of issueEdgeKeys.value) {
      const [a, b] = key.split('->');
      const la = localOfQualified(a);
      const lb = localOfQualified(b);
      if (la && lb) out.push(`${la}->${lb}`);
    }
    return out;
  });
  // 脏标记映射到当前层:根层用 changedNodeNames(子图内部改动会把组节点标脏),
  // 子图内部用 changedNamesAt 取该层的局部名
  const changedNamesLocal = computed(() => {
    if (viewPath.value.length === 0) return changedNames.value;
    if (!originalDoc.value || !doc.value) return [];
    return [...changedNamesAt(originalDoc.value, doc.value, viewPath.value)];
  });
  // 换层后清掉旧层的选中与连线模式(选中节点属于旧层,不跨层保留)
  const clearLayerState = () => {
    selectedNode.value = null;
    selectedIds.value = [];
    sidebarVisible.value = false;
    connectMode.value = false;
  };
  // 进入子图(双击/右键/侧栏按钮):目标必须是当前层里的子图节点
  const enterSubgraph = (name) => {
    if (!doc.value) return;
    let graph;
    try {
      graph = graphAt(doc.value, viewPath.value);
    } catch (e) {
      return;
    }
    if (!graph.children || !(name in graph.children)) return;
    if (graph.children[name].type !== 'NIRGraph') return;
    viewPath.value = [...viewPath.value, name];
    clearLayerState();
    // 视图数据是"路径 -> 视图"的派生:换层后重建(文档没变,只换看的那层)
    refreshView(doc.value);
  };
  // 面包屑/返回按钮:回到第 depth 层(0 = 根层)
  const navigateTo = (depth) => {
    const d = Math.max(0, Math.min(Number(depth) || 0, viewPath.value.length));
    if (d === viewPath.value.length) return;
    viewPath.value = viewPath.value.slice(0, d);
    clearLayerState();
    refreshView(doc.value);
  };

  const hasModel = computed(() => !!viewData.value);
  const isDirty = computed(() => !!doc.value && (changedNames.value.length > 0 || (originalDoc.value !== null && doc.value !== originalDoc.value)));
  const canUndo = computed(() => !!doc.value && history.canUndo());
  const canRedo = computed(() => !!doc.value && history.canRedo());
  // 历史栈标签是结构化对象 { label, code, params }：提示用它按当前语言显示
  const undoLabel = computed(() => history.lastLabel());
  const redoLabel = computed(() => history.nextRedoLabel());

  // 问题清单里的定位标签:边 / 节点 / 整体
  const issueWhere = (issue) => {
    if (issue.edge) return t('issue.whereEdge', { src: issue.edge[0], dst: issue.edge[1] });
    if (issue.path) return t('issue.whereNode', { node: issue.path });
    return t('issue.whereModel');
  };

  // 画布标红:有 path 的 issue 标节点,type-mismatch 的边标边
  const issueNodeNames = computed(() => {
    if (!validation.value) return [];
    const names = new Set();
    for (const issue of validation.value.issues) {
      if (issue.path) names.add(issue.path);
      if (issue.edge) {
        names.add(issue.edge[0]);
        names.add(issue.edge[1]);
      }
    }
    return [...names];
  });
  const issueEdgeKeys = computed(() => {
    if (!validation.value) return [];
    return validation.value.issues
      .filter((i) => i.kind === 'type-mismatch' && i.edge)
      .map((i) => `${i.edge[0]}->${i.edge[1]}`);
  });
  // 侧栏里显示当前节点的问题文字(校验问题的 path 是全路径键,要按当前层限定;
  // 显示走 tv():按当前语言出核心层结构化文案)
  const selectedNodeIssues = computed(() => {
    if (!validation.value || !selectedNode.value) return [];
    const qualifiedId = qualifyLocal(selectedNode.value.id);
    return validation.value.issues
      .filter((i) => i.path === qualifiedId)
      .map((i) => tv(i));
  });

  // 编辑后重建视图:校验 + 视图模型(按当前所在层) + 脏标记
  const refreshView = (docValue) => {
    doc.value = docValue;
    if (!docValue) {
      viewPath.value = [];
      viewData.value = null;
      validation.value = null;
      changedNames.value = [];
      return;
    }
    // 撤销可能把当前所在的子图删掉:先把视图路径夹回仍然存在的最深一层
    const clamped = clampViewPath(docValue, viewPath.value);
    if (clamped.length !== viewPath.value.length) {
      viewPath.value = clamped;
      clearLayerState();
      ElMessage.info(t('subgraph.undoDropped'));
    }
    const v = validateDocument(docValue);
    validation.value = v;
    viewData.value = buildViewDataAt(docValue, viewPath.value, v.types);
    changedNames.value = originalDoc.value ? [...changedNodeNames(originalDoc.value, docValue)] : [];
    // 侧栏选中的节点跟着刷新(编辑参数后数值要更新)
    if (selectedNode.value && viewData.value) {
      selectedNode.value = viewData.value.nodes[selectedNode.value.id] || null;
      if (!selectedNode.value) sidebarVisible.value = false;
    }
  };

  // 编辑动作统一入口:警告确认 -> 应用 -> 进历史栈 -> 刷新
  const dispatch = async (action) => {
    if (!doc.value) {
      ElMessage.warning(t('msg.loadFirst'));
      return;
    }
    try {
      let result = applyEditAction(doc.value, action);
      // 删除等动作带连通性预警:未确认就弹确认框(预警文字按当前语言显示)
      if (!result.applied && result.warnings.length > 0) {
        const warningText = (result.warningsX && result.warningsX.length > 0)
          ? result.warningsX.map((w) => tv(w)).join(';')
          : result.warnings.join(';');
        try {
          await ElMessageBox.confirm(
            t('msg.boxDisconnectBody', { warnings: warningText, label: tLabel(result) }),
            t('msg.boxDisconnectTitle'),
            {
              type: 'warning',
              confirmButtonText: t('msg.boxConfirmProceed'),
              cancelButtonText: t('common.cancel'),
            }
          );
        } catch (e) {
          return; // 用户取消
        }
        result = applyEditAction(doc.value, { ...action, confirmed: true });
      }
      if (!result.applied) {
        ElMessage.warning(t('msg.opNotApplied'));
        return;
      }
      // 历史栈存结构化标签 { label, code, params }:菜单与提示按当前语言显示
      history.commit(result.doc, { label: result.label, code: result.code, params: result.params });
      refreshView(result.doc);
      ElMessage.success(t('msg.done', { label: tLabel(result) }));
    } catch (error) {
      // 非法输入被核心拒绝:提示原因,文档不动(剪枝拒绝按当前语言重建)
      ElMessage.error(tvError(error));
    }
  };

  // ---- 编辑器线的撤销/重做（文档历史；无可撤销时提示；撤销后按历史回放视图）----
  const undoDoc = () => {
    const prev = history.undo();
    if (!prev) {
      ElMessage.info(t('msg.noUndo'));
      return;
    }
    refreshView(history.current);
    ElMessage.success(t('msg.undone', { label: tLabel(history.nextRedoLabel()) }));
  };
  const redoDoc = () => {
    const next = history.redo();
    if (!next) {
      ElMessage.info(t('msg.noRedo'));
      return;
    }
    refreshView(history.current);
    ElMessage.success(t('msg.redone', { label: tLabel(history.lastLabel()) }));
  };

  // 重置文档历史并按新文档重建视图（换文件时装载路径的收尾一步）
  const resetHistory = (docValue) => {
    history.reset(docValue || null);
    refreshView(docValue || null);
  };

  // 导出 .nir:必须先过校验(官方库默认读回时会做类型推断,不通过的文件读不回来)
  const handleExport = async () => {
    if (!doc.value) {
      ElMessage.warning(t('msg.noExportDoc'));
      return;
    }
    const v = validateDocument(doc.value);
    if (!v.ok) {
      const reasons = v.issues.slice(0, 3).map((i) => tv(i)).join(';');
      ElMessage.error(t('msg.exportBlocked', {
        n: v.issues.length,
        reasons,
        more: v.issues.length > 3 ? ' …' : '',
      }));
      return;
    }
    try {
      const blob = await exportNirDocument(doc.value);
      const base = (fileName.value || 'model.nir').replace(/\.nir$/i, '');
      const link = document.createElement('a');
      link.download = `${base}_exported.nir`;
      link.href = URL.createObjectURL(blob);
      link.click();
      URL.revokeObjectURL(link.href);
      ElMessage.success(t('msg.exported', { name: `${base}_exported.nir` }));
    } catch (error) {
      console.error('导出失败:', error);
      ElMessage.error(tvError(error) || t('msg.exportFailed'));
    }
  };

  return {
    doc,
    fileName,
    originalDoc,
    viewData,
    validation,
    changedNames,
    selectedNode,
    sidebarVisible,
    connectMode,
    selectedIds,
    loadSeq,
    history,
    viewPath,
    viewKey,
    qualifyLocal,
    localOfQualified,
    changedNamesLocal,
    issueNodeNamesLocal,
    issueEdgeKeysLocal,
    hasModel,
    isDirty,
    canUndo,
    canRedo,
    undoLabel,
    redoLabel,
    issueWhere,
    issueNodeNames,
    issueEdgeKeys,
    selectedNodeIssues,
    clearLayerState,
    enterSubgraph,
    navigateTo,
    refreshView,
    dispatch,
    undoDoc,
    redoDoc,
    resetHistory,
    handleExport,
  };
}
