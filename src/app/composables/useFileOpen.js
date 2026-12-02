/**
 * useFileOpen — 每条线的文件装载适配（从 App.vue 原样拆出；分层轮）。
 *
 * route 泛化轮起装载按 ROUTE_CONFIGS 查表分派（表本体与统一入口 openFileAuto 在
 * useViewRouter）；本文件提供各线的装载实现：
 *  - 编辑器线 openEditorFile：.onnx 走导入对话框（parse -> 选项 -> convert），
 *    其余按 NIR 读入；装载成功经 handleFileDrop 落地（重置选中/搜索/仿真结果，
    文档进历史栈，画布整体重排）；
 *  - NWB/EDF 线：先切 route（KeepAlive 里挂载页壳要等一拍才有 ref），再交页壳
 *    openFile（守卫/打点/报错都在页壳既有路径）。
 */

import { ref, nextTick } from 'vue';
import { ElMessage, ElMessageBox } from 'element-plus';
import { openNirFile, computeTypes, buildViewData } from '../../io/nirIO.js';
import { onnxErrorLines } from '../../io/onnxImport.js';
import { parseOnnxModel, convertOnnxToNir } from '../../core/onnx/index.js';
import { createDocument, makeNodeRecord, buildNodeRecord } from '../../core/nir/index.js';
import { ROUTE_EDITOR, ROUTE_NWB, ROUTE_EDF } from '../../io/fileRouter.js';
import { t } from '../../i18n/index.js';

/**
 * @param {{ route: import('vue').Ref<string>, activeViewRef: import('vue').Ref<Object|null>,
 *           editor: ReturnType<import('./useEditorDoc.js').useEditorDoc>,
 *           editing: ReturnType<import('./useEditorEditing.js').useEditorEditing>,
 *           sim: ReturnType<import('./useSimResults.js').useSimResults> }} deps
 */
export function useFileOpen({ route, activeViewRef, editor, editing, sim }) {
  const { fileName, originalDoc, connectMode, selectedNode, selectedIds, sidebarVisible, viewPath, loadSeq } = editor;
  const { pendingNodePos, closeNodeSearch } = editing;

  // ONNX 导入：pending = { graph, fileName }（parseOnnxModel 成功后挂起，
  // 用户在对话框确认才转换）；error = 转换失败对象（对话框内联展示）；sourceOnnx =
  // 顶栏编辑器工具区"由 ONNX 转换"来源徽标
  const onnxPending = ref(null);
  const onnxDialogVisible = ref(false);
  const onnxError = ref(null);
  const sourceOnnx = ref(false);
  const onnxWarnings = ref([]);
  const formatOnnxWarning = (w) => {
    if (w && w.code === 'maxpool-as-avg') {
      return t('onnx.warnMaxPoolAsAvg', { node: w.node || '-', nir: w.nir || 'AvgPool2d' });
    }
    return (w && (w.message || w.code)) ? String(w.message || w.code) : String(w);
  };

  // 编辑器侧载入的落地(原来由菜单/画布解析后 emit fileDrop 走这里;
  // 自动识别轮起改为 openEditorFile 装载成功后直接调用,行为不变)
  const handleFileDrop = ({ file, data }) => {
    if (!data || !data.view) {
      ElMessage.error(t('msg.emptyParse'));
      return;
    }
    originalDoc.value = data.doc || null;
    fileName.value = data.fileName || (file ? file.name : '');
    connectMode.value = false;
    selectedNode.value = null;
    selectedIds.value = [];
    sidebarVisible.value = false;
    viewPath.value = []; // 换了文件:回到根层
    loadSeq.value += 1; // 换了文件:画布整体重排
    pendingNodePos.value = null;
    closeNodeSearch(); // 换了文件:搜索条连同高亮一并收起
    // 换了文件:旧文件的仿真结果与新图对不上,一并清掉(着色/探针/对比从零开始)
    sim.resetSimResults();
    onnxWarnings.value = [];
    editor.resetHistory(data.doc || null);
    const s = data.view.summary;
    const typeNote = data.typeCheckOk === false
      ? t('msg.loadNoteBad', { reason: data.typeCheckError || '-' })
      : '';
    ElMessage.success(t('msg.loaded', { name: fileName.value, nodes: s.nodeCount, edges: s.edgeCount, note: typeNote }));
  };

  // ---- ONNX 导入：parse -> 对话框 -> convert -> 编辑器管线 ----
  // 解析阶段失败（not-onnx/bad-proto 等）弹结构化错误框；转换阶段失败
  // （unsupported-ops 等）留在对话框内联展示，用户可改选项重试或取消（取消不载入）。
  const openOnnxFile = async (file) => {
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const { graph } = parseOnnxModel(bytes);
      onnxPending.value = { graph, fileName: file.name };
      onnxError.value = null;
      onnxDialogVisible.value = true;
    } catch (e) {
      console.error('ONNX 解析失败:', e);
      const { title, lines } = onnxErrorLines(e);
      ElMessageBox.alert(lines.join('；'), title, { type: 'error', confirmButtonText: t('common.ok') });
    }
  };
  const onOnnxImportConfirm = async (opts) => {
    const pending = onnxPending.value;
    if (!pending) return;
    try {
      const doc = convertOnnxToNir(pending.graph, opts);
      const { types, ok, error } = computeTypes(doc);
      const view = buildViewData(doc, types);
      onnxError.value = null;
      onnxDialogVisible.value = false;
      // 进编辑器既有管线（与 .nir 同路径）：handleFileDrop 负责装载 + 成功提示
      handleFileDrop({ file: null, data: { doc, view, types, typeCheckOk: ok, typeCheckError: error, fileName: pending.fileName } });
      sourceOnnx.value = true; // 顶栏来源徽标点亮
      onnxWarnings.value = Array.isArray(doc.warnings) ? [...doc.warnings] : [];
    } catch (e) {
      console.error('ONNX 转换失败:', e);
      onnxError.value = e instanceof Error ? e : new Error(String(e)); // 对话框内联展示，保持打开
    }
  };
  const onOnnxDialogClose = () => {
    // 取消 = 不载入：清挂起的图与错误展示
    onnxDialogVisible.value = false;
    onnxPending.value = null;
    onnxError.value = null;
  };

  // 编辑器线：.onnx 走导入对话框（parse -> 选项 -> convert），其余（.nir 与嗅探
  // 判来的）按 NIR 读入。json 扩展名
  // 不在 fileRouter 定向路由表里，拖入后走嗅探兜底 -> 非 HDF5 进本线按 NIR 试读，
  // 读不开统一报"无法识别的文件类型"，不再进编辑器。
  const openEditorFile = async (file, { bySniff } = {}) => {
    route.value = ROUTE_EDITOR;
    if (file.name.toLowerCase().endsWith('.onnx') && !bySniff) {
      return openOnnxFile(file);
    }
    sourceOnnx.value = false; // 载入 .nir：清除"由 ONNX 转换"来源徽标
    try {
      const data = await openNirFile(file);
      handleFileDrop({ file, data });
    } catch (error) {
      console.error('文件解析失败:', error);
      // 本线入口直接选中的 .nir 沿用原有"解析失败"文案；嗅探路由来的
      // （NWB 试过不行/不是 HDF5，NIR 也读不开）报"无法识别的文件类型"
      ElMessage.error(bySniff ? t('msg.unrecognizedFile') : (error.message || t('msg.parseFailed')));
    }
  };

  // NWB 线：先切 route（KeepAlive 里挂载页壳要等一拍才有 ref），再交页壳 openFile
  // （守卫/打点/报错都在 NwbView.openFile 既有路径）
  const openNwbFile = async (file) => {
    route.value = ROUTE_NWB;
    await nextTick();
    const dv = activeViewRef.value;
    if (!dv || typeof dv.openFile !== 'function') {
      ElMessage.error(t('msg.parseFailed'));
      return;
    }
    await dv.openFile(file);
  };
  // EDF 线：同款两步（切 route -> 页壳 openFile；守卫/打点/报错都在 EegView.openFile）
  const openEdfFile = async (file) => {
    route.value = ROUTE_EDF;
    await nextTick();
    const dv = activeViewRef.value;
    if (!dv || typeof dv.openFile !== 'function') {
      ElMessage.error(t('msg.parseFailed'));
      return;
    }
    await dv.openFile(file);
  };

  // 新建空白模型（Input[4] -> LIF[4] -> Output[4]）：可直接仿真、编辑与导出
  const createNewModel = () => {
    route.value = ROUTE_EDITOR;
    sourceOnnx.value = false;
    const root = makeNodeRecord('NIRGraph');
    root.children = {
      input: buildNodeRecord('Input', { shape: [4] }),
      lif: buildNodeRecord('LIF', { shape: [4] }),
      output: buildNodeRecord('Output', { shape: [4] }),
    };
    root.edgePairs = [
      ['input', 'lif'],
      ['lif', 'output'],
    ];
    const doc = createDocument('0.4.0', root);
    const { types, ok, error } = computeTypes(doc);
    const view = buildViewData(doc, types);
    handleFileDrop({
      file: null,
      data: { doc, view, types, typeCheckOk: ok, typeCheckError: error, fileName: 'untitled.nir' },
    });
  };

  return {
    onnxPending,
    onnxDialogVisible,
    onnxError,
    sourceOnnx,
    onnxWarnings,
    formatOnnxWarning,
    handleFileDrop,
    openOnnxFile,
    onOnnxImportConfirm,
    onOnnxDialogClose,
    openEditorFile,
    openNwbFile,
    openEdfFile,
    createNewModel,
  };
}
