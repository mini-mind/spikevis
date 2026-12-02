/**
 * useEditorEditing — 编辑器交互状态（从 App.vue 原样拆出；分层轮）。
 *
 * 收拢编辑器树里"画布/侧栏/面板 -> App 层"的交互 glue：画布选中与侧栏联动、
 * 连线模式开关、Ctrl+F 节点搜索条、内部剪贴板（复制/粘贴/副本）、新建节点
 * 对话框（含就地新建与节点面板落点）、通道剪枝对话框、画布/侧栏动作分派
 * （handleCanvasAction）。文档与历史的本体在 useEditorDoc，这里只经 deps 引用。
 */

import { ref, nextTick } from 'vue';
import { ElMessage, ElMessageBox } from 'element-plus';
import { suggestGroupName, suggestNodeName, graphAt } from '../../core/nir/index.js';
import { applyEditAction } from '../../io/editorActions.js';
import { t, tvError } from '../../i18n/index.js';

// 复制节点 -> 新建节点载荷的反推表：通道类节点从哪个字段读通道数
// （shapePayloadOf 用；Linear/Affine/Conv 从 weight 维度反推，池化从 kernel_size 反推）
const CHANNEL_SHAPE_FIELD = {
  LIF: 'tau', LI: 'tau', IF: 'r', I: 'r',
  CubaLIF: 'tau_syn', CubaLI: 'tau_syn',
  Scale: 'scale', Threshold: 'threshold', Delay: 'delay',
};

/**
 * 核心层节点记录 -> 新建节点动作的形状载荷（编辑器复制/粘贴用）。
 * 返回 { shape } / { inSize, outSize } / { kernel } / {} （Flatten）或
 * null（NIRGraph 等不可经新建管线复制的类型——粘贴会跳过）。
 * 权重/参数数据不随复制走：粘贴出的节点用新建管线的缺省参数（与新建节点对话框同口径）。
 */
function shapePayloadOf(rec) {
  const type = rec.type;
  const fieldDims = (key) => {
    const f = rec.fields ? rec.fields[key] : null;
    return f && Array.isArray(f.shape) ? f.shape.map(Number) : null;
  };
  const fieldNums = (key) => {
    const f = rec.fields ? rec.fields[key] : null;
    return f && f.data ? Array.from(f.data, (x) => Number(x)) : null;
  };
  if (type === 'Input' || type === 'Output') {
    const dims = fieldNums('shape');
    return dims && dims.length > 0 && dims.every((n) => Number.isInteger(n) && n > 0) ? { shape: dims } : null;
  }
  if (type in CHANNEL_SHAPE_FIELD) {
    const dims = fieldDims(CHANNEL_SHAPE_FIELD[type]);
    return dims && dims[0] > 0 ? { shape: [dims[0]] } : null;
  }
  if (type === 'Linear' || type === 'Affine') {
    const dims = fieldDims('weight');
    return dims && dims.length >= 2 ? { inSize: dims[1], outSize: dims[0] } : null;
  }
  if (type === 'Conv1d') {
    const dims = fieldDims('weight');
    return dims && dims.length >= 3 ? { inSize: dims[1], outSize: dims[0], kernel: dims[2] } : null;
  }
  if (type === 'Conv2d') {
    const dims = fieldDims('weight');
    return dims && dims.length >= 4 ? { inSize: dims[1], outSize: dims[0], kernel: dims[3] } : null;
  }
  if (type === 'SumPool2d' || type === 'AvgPool2d') {
    const ks = fieldNums('kernel_size');
    const k = ks && ks[0] > 0 ? ks[0] : 2;
    return { kernel: k };
  }
  if (type === 'Flatten') return {};
  return null;
}

/**
 * @param {{ editor: ReturnType<import('./useEditorDoc.js').useEditorDoc>,
 *           canvasRef: import('vue').Ref<Object|null> }} deps
 */
export function useEditorEditing({ editor, canvasRef }) {
  const { doc, viewData, viewPath, history, refreshView, dispatch, selectedNode, selectedIds, sidebarVisible, connectMode } = editor;

  // 分派小工具：编辑器画布方法（不存在时静默跳过）
  const canvasMethod = (name, ...args) => {
    const c = canvasRef.value;
    if (c && typeof c[name] === 'function') return c[name](...args);
    return undefined;
  };

  const newNodeDialogVisible = ref(false);
  // 通道剪枝对话框:{ visible, name }
  const pruneDialog = ref({ visible: false, name: '' });

  // ---- 处理节点选择 ----
  const handleNodeSelect = (node) => {
    selectedNode.value = node;
    sidebarVisible.value = true;
  };
  const handleNodeDeselect = () => {
    selectedNode.value = null;
    sidebarVisible.value = false;
  };
  // 多选清单变化(画布 select/deselect 事件都会走这里)
  const handleSelectionChange = (ids) => {
    selectedIds.value = ids;
    if (ids.length === 1) {
      selectedNode.value = viewData.value ? viewData.value.nodes[ids[0]] || null : null;
      sidebarVisible.value = !!selectedNode.value;
    } else {
      selectedNode.value = null;
      sidebarVisible.value = false;
    }
  };

  // ---- 编辑器快捷键的文档级动作（内部剪贴板 / Enter 编辑 / 就地新建）----
  // 复制当前层选中的节点 + 选中节点之间的内部边（子图节点跳过——新建节点管线
  // 造不出子图）；形状参数按核心层字段反推（与新建节点对话框同口径），权重数据
  // 不随复制走；粘贴落在当前所在层，位置整组 +24px 错开防重叠。
  const editorClipboard = ref(null);
  /** 复制当前选中；返回是否真的捕获到了内容（Ctrl+D 依此决定要不要粘贴） */
  const copySelectedNodes = () => {
    if (!doc.value) return false;
    const names = [...selectedIds.value];
    let graph;
    try {
      graph = graphAt(doc.value, viewPath.value);
    } catch (e) {
      return false;
    }
    const positions = names.length > 0 ? canvasMethod('getPositionsOf', names) : null;
    const nodesClip = [];
    for (const name of names) {
      const rec = graph.children ? graph.children[name] : null;
      if (!rec) continue;
      const payload = shapePayloadOf(rec);
      if (payload === null) continue;
      nodesClip.push({ name, type: rec.type, payload, pos: positions ? positions[name] || null : null });
    }
    if (nodesClip.length === 0) {
      ElMessage.info(t('canvas.copyNothing'));
      return false;
    }
    const nameSet = new Set(nodesClip.map((n) => n.name));
    const pairs = graph.edgePairs || [];
    const edgesClip = pairs.filter(([a, b]) => nameSet.has(a) && nameSet.has(b)).map(([a, b]) => [a, b]);
    editorClipboard.value = { nodes: nodesClip, edges: edgesClip, pasteCount: 0 };
    ElMessage.success(t('canvas.copied', { n: nodesClip.length }));
    return true;
  };
  const pasteNodes = () => {
    const clip = editorClipboard.value;
    if (!clip) {
      ElMessage.info(t('canvas.pasteEmpty'));
      return;
    }
    if (!doc.value) {
      ElMessage.warning(t('msg.loadFirst'));
      return;
    }
    let graph;
    try {
      graph = graphAt(doc.value, viewPath.value);
    } catch (e) {
      return;
    }
    const taken = new Set(Object.keys(graph.children || {}));
    const nameMap = {};
    clip.pasteCount += 1; // 第 n 次粘贴偏移 24n px：多次粘贴互相错开
    const offset = 24 * clip.pasteCount;
    const actions = [];
    for (const node of clip.nodes) {
      const base = node.type === 'Input' ? 'input' : node.type === 'Output' ? 'output' : node.type.toLowerCase();
      let candidate = base;
      let i = 1;
      while (taken.has(candidate)) candidate = `${base}_${i++}`;
      taken.add(candidate);
      nameMap[node.name] = candidate;
      if (node.pos && canvasRef.value) {
        canvasRef.value.stagePosition(candidate, node.pos.x + offset, node.pos.y + offset);
      }
      actions.push({ kind: 'addNode', path: [...viewPath.value], type: node.type, name: candidate, ...node.payload });
    }
    for (const [a, b] of clip.edges) {
      actions.push({ kind: 'connect', path: [...viewPath.value], src: nameMap[a], dst: nameMap[b] });
    }
    if (actions.length === 0) return;
    let d = doc.value;
    let last = null;
    try {
      for (const action of actions) {
        last = applyEditAction(d, action);
        d = last.doc;
      }
    } catch (error) {
      ElMessage.error(tvError(error));
      return;
    }
    // 粘贴整组合并为一条历史：一次 Ctrl+Z 回滚整组粘贴
    const count = clip.nodes.length;
    history.commit(d, { label: `粘贴 ${count} 个节点`, code: 'act.pasteNodes', params: { n: count } });
    refreshView(d);
    ElMessage.success(t('msg.done', { label: t('act.pasteNodes', { n: count }) }));
  };
  const duplicateSelectedNodes = () => {
    // 没有选中时不粘贴旧剪贴板（复制失败直接返回）
    if (!copySelectedNodes()) return;
    pasteNodes();
  };
  // Enter：编辑选中节点（打开/聚焦侧栏；多选取首个）
  const editSelectedNode = () => {
    if (!viewData.value || selectedIds.value.length === 0) return;
    const node = viewData.value.nodes[selectedIds.value[0]] || null;
    if (!node) return;
    selectedNode.value = node;
    sidebarVisible.value = true;
  };
  // 批量删除当前层选中的节点:走 dispatch 的预警确认流程(一次确认、一条历史)
  const removeSelectedNodes = async () => {
    const names = [...selectedIds.value];
    if (!doc.value || names.length === 0) return;
    await dispatch({ kind: 'removeNodes', path: [...viewPath.value], names });
  };

  // 就地新建节点：双击空白画布传点击处画布坐标，节点落该坐标（N 键/顶栏按钮 = 自动摆放）
  const pendingNodePos = ref(null);
  const openNewNodeDialog = (pos) => {
    pendingNodePos.value = pos;
    newNodeDialogVisible.value = true;
  };

  // ---- Ctrl+F 节点搜索条（top-overlay 轻量浮层）：输入实时高亮匹配节点，
  //      Enter 选中首个匹配并居中；Esc 在输入框内自处理关闭（全局守卫不触发）----
  const nodeSearchVisible = ref(false);
  const nodeSearchQuery = ref('');
  const nodeSearchMatches = ref([]);
  const nodeSearchInputRef = ref(null);
  const openNodeSearch = () => {
    if (!viewData.value) return; // 与原 hasModel 守卫同口径（hasModel = 有视图模型）
    nodeSearchVisible.value = true;
    nextTick(() => {
      if (nodeSearchInputRef.value) nodeSearchInputRef.value.focus();
    });
  };
  const onSearchInput = () => {
    const canvas = canvasRef.value;
    if (!canvas) return;
    nodeSearchMatches.value = canvas.searchNodes(nodeSearchQuery.value);
    canvas.highlightNodes(nodeSearchMatches.value);
  };
  const onSearchEnter = () => {
    if (nodeSearchMatches.value.length === 0) return;
    canvasMethod('focusNode', nodeSearchMatches.value[0]);
    closeNodeSearch();
  };
  const closeNodeSearch = () => {
    nodeSearchVisible.value = false;
    nodeSearchQuery.value = '';
    nodeSearchMatches.value = [];
  };

  // 画布/侧栏发来的编辑动作(界面只给局部名,这里统一补上当前层路径前缀)
  const handleCanvasAction = async (action) => {
    switch (action.kind) {
      case 'request-enter':
        editor.enterSubgraph(action.name);
        break;
      case 'request-remove':
        await dispatch({ kind: 'removeNode', path: [...viewPath.value], name: action.name });
        break;
      case 'request-rename': {
        if (!doc.value) {
          ElMessage.warning(t('msg.loadFirstShort'));
          return;
        }
        let graph;
        try {
          graph = graphAt(doc.value, viewPath.value);
        } catch (e) {
          graph = null;
        }
        if (!graph || !graph.children || !graph.children[action.name]) {
          ElMessage.warning(t('msg.loadFirstShort'));
          return;
        }
        try {
          const { value } = await ElMessageBox.prompt(
            t('msg.boxRenamePrompt', { name: action.name }),
            t('msg.boxRenameTitle'),
            { inputValue: action.name, inputPattern: /^[^./]+$/, inputErrorMessage: t('msg.boxNameRule') }
          );
          await dispatch({ kind: 'rename', path: [...viewPath.value], oldName: action.name, newName: value.trim() });
        } catch (e) {
          // 用户取消
        }
        break;
      }
      case 'request-disconnect':
        await dispatch({ kind: 'disconnect', path: [...viewPath.value], src: action.src, dst: action.dst });
        break;
      case 'request-connect-mode':
        connectMode.value = true;
        break;
      case 'request-connect-mode-off':
        connectMode.value = false;
        break;
      case 'request-add-node':
        openNewNodeDialog(null);
        break;
      case 'request-add-node-at':
        // 双击画布空白：就地新建，节点落点击处（画布坐标）
        openNewNodeDialog({ x: Number(action.x) || 0, y: Number(action.y) || 0 });
        break;
      case 'request-palette-drop':
        createNodeFromPalette(action.type, { x: Number(action.x) || 0, y: Number(action.y) || 0 });
        break;
      case 'request-prune':
        if (!doc.value) {
          ElMessage.warning(t('msg.loadFirstShort'));
          return;
        }
        pruneDialog.value = { visible: true, name: action.name };
        break;
      case 'request-group': {
        if (!doc.value) {
          ElMessage.warning(t('msg.loadFirstShort'));
          return;
        }
        const names = Array.isArray(action.names) ? action.names : [];
        if (names.length < 2) {
          ElMessage.warning(t('msg.boxGroupNeedMore'));
          return;
        }
        try {
          const suggested = suggestGroupName(doc.value, viewPath.value);
          const { value } = await ElMessageBox.prompt(
            t('msg.boxGroupPrompt', { count: names.length, names: names.join(', ') }),
            t('msg.boxGroupTitle'),
            { inputValue: suggested, inputPattern: /^[^./]+$/, inputErrorMessage: t('msg.boxNameRule') }
          );
          await dispatch({ kind: 'group', path: [...viewPath.value], names, name: value.trim() });
        } catch (e) {
          // 用户取消
        }
        break;
      }
      case 'request-ungroup':
        await dispatch({ kind: 'ungroup', path: [...viewPath.value, action.name] });
        break;
      case 'connect':
        await dispatch({ ...action, path: [...viewPath.value] });
        break;
      default:
        await dispatch(action);
    }
  };

  // 节点面板新建节点：神经元默认通道数取画布上最近一次用过的值或 8；
  // Linear/Affine 默认 4->4；池化 2x2；Conv 3x3 1->1 通道
  const lastNeuronChannels = ref(8);
  const defaultPalettePayload = (type) => {
    if (type === 'Input' || type === 'Output') return { shape: [lastNeuronChannels.value] };
    if (['LIF', 'LI', 'IF', 'I', 'CubaLIF', 'CubaLI', 'Scale', 'Threshold', 'Delay'].includes(type)) {
      return { shape: [lastNeuronChannels.value] };
    }
    if (type === 'Linear' || type === 'Affine') return { inSize: 4, outSize: 4 };
    if (type === 'Conv1d' || type === 'Conv2d') return { inSize: 1, outSize: 1, kernel: 3 };
    if (type === 'SumPool2d' || type === 'AvgPool2d') return { kernel: 2 };
    return {};
  };
  const createNodeFromPalette = (type, pos) => {
    if (!doc.value) {
      ElMessage.warning(t('msg.loadFirst'));
      return;
    }
    const payload = { type, ...defaultPalettePayload(type) };
    pendingNodePos.value = pos || (canvasRef.value ? canvasRef.value.getViewCenter() : { x: 0, y: 0 });
    handleCreateNode(payload);
  };
  const onPaletteAddNode = ({ type }) => {
    createNodeFromPalette(type, null);
  };

  // 新建节点:名字留空时按当前层自动建议;加到当前所在层(可能是子图内部)
  const handleCreateNode = (payload) => {
    if (!doc.value) {
      ElMessage.warning(t('msg.loadFirst'));
      return;
    }
    if (Array.isArray(payload.shape) && payload.shape.length === 1 && payload.shape[0] > 0) {
      lastNeuronChannels.value = payload.shape[0];
    }
    const withName = { kind: 'addNode', ...payload, path: [...viewPath.value] };
    if (!withName.name) withName.name = suggestNodeName(doc.value, viewPath.value, payload.type);
    // 双击空白新建：把点击处画布坐标预写进画布位置存储（差量更新时 pickPositions
    // 优先取会话位置，新节点就落在点击处）
    if (pendingNodePos.value && canvasRef.value) {
      canvasRef.value.stagePosition(withName.name, pendingNodePos.value.x, pendingNodePos.value.y);
    }
    pendingNodePos.value = null;
    newNodeDialogVisible.value = false;
    dispatch(withName);
  };

  // 剪枝对话框确认:按预览过的 keep 清单执行(路径带当前层前缀)
  const onPruneConfirm = async ({ axis, keep }) => {
    const name = pruneDialog.value.name;
    pruneDialog.value.visible = false;
    await dispatch({ kind: 'pruneChannels', path: [...viewPath.value, name], axis, keep });
  };

  const toggleConnectMode = () => {
    if (!doc.value) {
      ElMessage.warning(t('msg.loadFirstModel'));
      return;
    }
    connectMode.value = !connectMode.value;
  };

  return {
    canvasMethod,
    newNodeDialogVisible,
    pruneDialog,
    handleNodeSelect,
    handleNodeDeselect,
    handleSelectionChange,
    copySelectedNodes,
    pasteNodes,
    duplicateSelectedNodes,
    editSelectedNode,
    removeSelectedNodes,
    pendingNodePos,
    openNewNodeDialog,
    nodeSearchVisible,
    nodeSearchQuery,
    nodeSearchMatches,
    nodeSearchInputRef,
    openNodeSearch,
    onSearchInput,
    onSearchEnter,
    closeNodeSearch,
    handleCanvasAction,
    onPaletteAddNode,
    handleCreateNode,
    lastNeuronChannels,
    onPruneConfirm,
    toggleConnectMode,
  };
}
