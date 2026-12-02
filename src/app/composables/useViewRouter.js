/**
 * useViewRouter — route -> 页壳/历史/装载 的配置表与统一打开入口（从 App.vue 原样拆出；分层轮）。
 *
 * route 泛化轮核心表的承接：新增一条数据线只动三处——
 *   1) src/io/fileRouter.js 的 EXTENSION_ROUTES 加一行（嗅探类格式在 routeBySniff 加判定）；
 *   2) 新页壳组件（src/components/<线名>/；页壳统一契约：openFile(file) 打开本线
 *      文件、exportLabels()/exportEvents() 导出；撤销/重做动作由各线 history 适配闭包指定）；
 *   3) 本表加一个条目，AppTopBar 的 ROUTE_TOOLBARS 与 DocsDialog 各加一个条目组；
 *      键位另在 src/io/keymaps.js 的 KEY_GROUPS 加该 route 的组合键组。
 * 不新增任何硬编码 route 分支。editor 线刻意不抽页壳组件（App.vue 模板内嵌片段，
 * 见模板 B5 注释），view 为空；undo/redo/快捷键/文件装载的每线差异全部收在本表。
 * home 线：只有页壳（HomeView），无历史/快捷键/装载——主页不接文件、不参与路由。
 *
 * 分层轮补充：每线的装载实现（openFile 条目）由 useFileOpen 构造后经 bindOpeners
 * 注入——本表只做"route -> 实现指针"的查表分派，不重写加载器。
 */

import { ref, computed, onMounted, onUnmounted } from 'vue';
import { ElMessage } from 'element-plus';
import { ROUTE_HOME, ROUTE_EDITOR, ROUTE_NWB, ROUTE_EDF, ROUTE_SNIFF, resolveTarget } from '../../io/fileRouter.js';
import { sniffFileHdf5 } from '../../core/nwb/sniff.js';
import { t } from '../../i18n/index.js';
import { NwbView } from '../../components/nwb/index.js';
import { EegView } from '../../components/eeg/index.js';
import { HomeView } from '../../components/home/index.js';

/**
 * @param {{ route: import('vue').Ref<string>, activeViewRef: import('vue').Ref<Object|null>,
 *           label: ReturnType<import('./useLabelState.js').useLabelState>,
 *           editor: ReturnType<import('./useEditorDoc.js').useEditorDoc>,
 *           openers: Record<string, (file:File, opts?:Object)=>Promise<void>>,
 *           exportNir: ()=>void, exportData: ()=>void }} deps
 */
export function useViewRouter({ route, activeViewRef, label, editor, openers, exportNir, exportData }) {
  const { dataLabelStates } = label;

  // ---- 各 route 的撤销/重做适配（route 泛化轮：每线差异收进 ROUTE_CONFIGS 的
  //      history 条目，undo/redo 本体只做查表分派）----
  // NWB 线：打标历史（labelStore），动作转交页壳暴露的 undoLabelAction/redoLabelAction
  const undoNwbView = () => {
    if (activeViewRef.value) activeViewRef.value.undoLabelAction();
  };
  const redoNwbView = () => {
    if (activeViewRef.value) activeViewRef.value.redoLabelAction();
  };
  // EDF 线：标注历史（eventStore），动作转交页壳暴露的 undoEventAction/redoEventAction
  const undoEegView = () => {
    if (activeViewRef.value) activeViewRef.value.undoEventAction();
  };
  const redoEegView = () => {
    if (activeViewRef.value) activeViewRef.value.redoEventAction();
  };

  // ---- route -> 配置 映射表（route 泛化轮核心）----
  const ROUTE_CONFIGS = {
    [ROUTE_HOME]: {
      view: HomeView,
      viewListeners: {},
      history: null,
      exportCurrent: null,
      openFile: null,
    },
    [ROUTE_EDITOR]: {
      view: null,
      viewListeners: {},
      // 历史适配：编辑器线读 App 层文档历史（undo/redo 带"无可撤销"提示与视图回放）
      history: {
        undo: editor.undoDoc,
        redo: editor.redoDoc,
        state: () => ({
          canUndo: editor.canUndo.value,
          canRedo: editor.canRedo.value,
          undoLabel: editor.undoLabel.value,
          redoLabel: editor.redoLabel.value,
        }),
      },
      exportCurrent: () => exportNir(),
      openFile: (file, opts) => openers[ROUTE_EDITOR](file, opts),
    },
    [ROUTE_NWB]: {
      // 页壳组件经模块入口引入（分层轮约定）；App 模板的 KeepAlive 按本表挂载
      view: NwbView,
      // 页壳事件：label-state 上报打标撤销/重做/有无文件状态（写 NWB 线自己的槽）
      viewListeners: { 'label-state': label.handleNwbLabelState },
      // 历史适配：NWB 线读本线槽里的打标历史（labelStore），动作转交页壳方法
      history: {
        undo: undoNwbView,
        redo: redoNwbView,
        state: () => ({
          canUndo: dataLabelStates[ROUTE_NWB].canUndo,
          canRedo: dataLabelStates[ROUTE_NWB].canRedo,
          undoLabel: dataLabelStates[ROUTE_NWB].undoLabel,
          redoLabel: dataLabelStates[ROUTE_NWB].redoLabel,
        }),
      },
      exportCurrent: () => exportData(),
      openFile: (file, opts) => openers[ROUTE_NWB](file, opts),
    },
    // EDF 线：页壳事件与历史适配与 NWB 线同构（EegView 上报同一 label-state
    // 形状，写入 EDF 线自己的槽；读数来自 eventStore），键位在 keymaps.js 的 edf 组
    [ROUTE_EDF]: {
      view: EegView,
      viewListeners: { 'label-state': label.handleEegLabelState },
      history: {
        undo: undoEegView,
        redo: redoEegView,
        state: () => ({
          canUndo: dataLabelStates[ROUTE_EDF].canUndo,
          canRedo: dataLabelStates[ROUTE_EDF].canRedo,
          undoLabel: dataLabelStates[ROUTE_EDF].undoLabel,
          redoLabel: dataLabelStates[ROUTE_EDF].redoLabel,
        }),
      },
      exportCurrent: () => exportData(),
      openFile: (file, opts) => openers[ROUTE_EDF](file, opts),
    },
  };

  // 当前 route 的配置行（配置表没有的 route = 该线尚未接入，所有分派点不做动作）
  const routeConfig = computed(() => ROUTE_CONFIGS[route.value] || null);
  // 前景数据线页壳（view 非空的配置；编辑器线为 null -> 模板显示内嵌编辑器树）
  const activeView = computed(() => {
    const cfg = routeConfig.value;
    if (!cfg || !cfg.view) return null;
    return { component: cfg.view, listeners: cfg.viewListeners || {} };
  });

  // 撤销/重做：查表分派（每线实现见 ROUTE_CONFIGS.*.history；home 线没有 history，
  // 守卫为空不动——菜单入口删除后 undo/redo 只由快捷键触发，快捷键分派本身已按
  // route 查 keydown，这里再兜一层）
  const undo = () => {
    const cfg = routeConfig.value;
    if (cfg && cfg.history) cfg.history.undo();
  };
  const redo = () => {
    const cfg = routeConfig.value;
    if (cfg && cfg.history) cfg.history.redo();
  };

  // Ctrl+S：当前视图导出——editor 导出 .nir；nwb/edf 导出打标/标注结果；home 无动作
  const exportCurrentView = () => {
    const cfg = routeConfig.value;
    if (cfg && typeof cfg.exportCurrent === 'function') cfg.exportCurrent();
  };

  // ---- 统一打开入口（自动识别轮；route 泛化轮：装载按 ROUTE_CONFIGS 查表）----
  // 任意入口（顶栏"打开文件…"、编辑器/数据视图的空态按钮、拖进任一视图）选中的
  // 原始 File 都到这里：先按类型路由决定目标 route，再查配置表走该线的装载路径
  // （每线实现见 ROUTE_CONFIGS.*.openFile）。路由规则是纯函数（src/io/fileRouter.js）：
  // .nwb->nwb；.nir->editor；.edf/.bdf/.rec->edf；.onnx->editor；.h5/.hdf5/未知扩展名
  // 先内容嗅探（src/core/nwb/sniff.js，worker 里 h5wasm 查 /units 或 /general 组），
  // 带 NWB 结构走 nwb，否则按 NIR 试 editor（.json 与其他未支持扩展名同样走嗅探
  // 兜底：非 HDF5 进 editor 试读失败后报"无法识别的文件类型"）。
  const routingFile = ref(false); // 路由+加载防重入（连点/连拖只处理第一个）
  const openFileAuto = async (file) => {
    if (!file || routingFile.value) return;
    routingFile.value = true;
    try {
      let { target, bySniff } = resolveTarget(file.name);
      if (target === ROUTE_SNIFF) {
        const sniff = await sniffFileHdf5(file);
        ;({ target, bySniff } = resolveTarget(file.name, sniff));
      }
      const cfg = ROUTE_CONFIGS[target];
      if (!cfg || typeof cfg.openFile !== 'function') {
        // 尚未接入的线（配置表还没有该 route 条目）：按"无法识别的文件类型"处理
        ElMessage.error(t('msg.unrecognizedFile'));
        return;
      }
      await cfg.openFile(file, { bySniff });
    } finally {
      routingFile.value = false;
    }
  };

  // 拖拽统一路由：拖进任一视图（编辑器空态/已载模型画布/数据空态/已打开数据）
  // 都在这里拦下，按同一套规则选路。旧版组件级 drop 各自为政且"已载模型后拖
  // 文件到画布"会触发浏览器默认行为（页面跳走），窗口级拦截顺带修掉该问题。
  const dragHasFiles = (e) => !!(e.dataTransfer && [...(e.dataTransfer.types || [])].includes('Files'));
  const handleWindowDragOver = (e) => {
    if (dragHasFiles(e)) e.preventDefault(); // 允许 drop（浏览器默认不允许）
  };
  const handleWindowDrop = (e) => {
    if (!dragHasFiles(e)) return;
    e.preventDefault();
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) openFileAuto(f);
  };

  // 窗口级拖拽路由自注册（原 App.vue onMounted 的 dragover/drop 两行）
  onMounted(() => {
    window.addEventListener('dragover', handleWindowDragOver);
    window.addEventListener('drop', handleWindowDrop);
  });
  onUnmounted(() => {
    window.removeEventListener('dragover', handleWindowDragOver);
    window.removeEventListener('drop', handleWindowDrop);
  });

  return {
    routeConfig,
    activeView,
    undo,
    redo,
    exportCurrentView,
    openFileAuto,
    handleWindowDragOver,
    handleWindowDrop,
  };
}
