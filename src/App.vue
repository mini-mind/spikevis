<template>
  <!-- el-config-provider:Element Plus 内置文案的 locale 跟随界面语言切换 -->
  <el-config-provider :locale="elLocale">
    <div id="app">
      <!-- 顶栏：editor 线精简为品牌+文件名 + 两个主运行按钮（ComfyUI 风格）；
           NWB/EEG/主页保持既有工具区与配置菜单不变。 -->
      <AppTopBar
        ref="topBarRef"
        :route="route"
        :has-doc="!!doc"
        :file-name="fileName"
        :is-dirty="isDirty"
        :has-data-file="!!currentLabelState.hasFile"
        :onnx-source="sourceOnnx"
        :sim-status="simStatus"
        :sim-online="simStatus === 'online'"
        :sim-selected-backends="simControl.selectedBackendsCount"
        :sim-running-local="simControl.runningLocal"
        :sim-running-backend="simControl.runningBackend"
        @open-file="openFileAuto"
        @switch-route="route = $event"
        @show-docs="showDocs"
        @export-data="handleExportData"
        @run-local="onTopRunLocal"
        @cancel-local="onTopCancelLocal"
        @run-backends="onTopRunBackends"
        @cancel-backends="onTopCancelBackends"
        @open-sim-panel="openRightTab('sim')"
      />

      <!-- 主内容区：顶栏 fixed 不占文档流，内容整体让位（top: 48px） -->
      <div class="app-main">
        <!-- 数据线页壳（NWB / EEG / 主页，KeepAlive 保活，按 ROUTE_CONFIGS 分派） -->
        <KeepAlive>
          <component
            :is="activeView.component"
            v-if="activeView"
            :key="route"
            ref="activeViewRef"
            v-on="activeView.listeners"
            @request-open="openFileAuto"
          />
        </KeepAlive>

        <!-- 编辑器树（route='editor'，v-show 常驻保活）：
             画布铺满整个 .app-main，左侧细图标工具栏/滑出抽屉与右侧折叠多标签栏均浮于画布之上。 -->
        <div v-show="!activeView" class="editor-tree">
          <!-- 顶部浮层：Ctrl+F 查找条 / 校验问题清单 / ONNX 警告 / 子图面包屑 -->
          <div class="top-overlay">
            <div v-if="nodeSearchVisible" class="node-search">
              <Search :size="14" :stroke-width="2" class="node-search-icon" />
              <input
                ref="nodeSearchInputRef"
                v-model="nodeSearchQuery"
                class="node-search-input"
                :placeholder="t('canvas.searchPlaceholder')"
                @input="onSearchInput"
                @keydown.enter.prevent="onSearchEnter"
                @keydown.esc.stop.prevent="closeNodeSearch"
                @keydown.stop
              />
              <span class="node-search-count">{{ t('canvas.searchMatches', { n: nodeSearchMatches.length }) }}</span>
            </div>

            <div v-if="hasModel && validation && !validation.ok" class="issue-list">
              <div v-for="(issue, i) in validation.issues" :key="i" class="issue-entry">
                <span class="issue-where">{{ issueWhere(issue) }}</span>
                <span class="issue-msg">{{ tv(issue) }}</span>
              </div>
            </div>

            <div v-if="onnxWarnings.length > 0" class="onnx-warning-list">
              <el-alert
                v-for="(w, i) in onnxWarnings"
                :key="i"
                type="warning"
                :title="formatOnnxWarning(w)"
                show-icon
                @close="onnxWarnings.splice(i, 1)"
              />
            </div>

            <SubgraphBar
              :path="viewPath"
              @navigate="navigateTo"
            />
          </div>

          <!-- 主画布：铺满整个窗口，不被侧栏挤压 -->
          <div class="main-view">
            <NetworkCanvas
              ref="networkCanvasRef"
              :model-data="viewData"
              :has-model="hasModel"
              :changed-names="changedNamesLocal"
              :issue-nodes="issueNodeNamesLocal"
              :issue-edges="issueEdgeKeysLocal"
              :sim-rates="simRatesView"
              :sim-diff="simDiffView"
              :sim-diff-threshold="simDiffThreshold"
              :connect-mode="connectMode"
              :session-key="loadSeq"
              :view-key="viewKey"
              :viewport-inset="canvasViewportInset"
              @node-select="onNodeSelect"
              @node-deselect="handleNodeDeselect"
              @selection-change="onSelectionChange"
              @request-open="openFileAuto"
              @action="handleCanvasAction"
            />
          </div>

          <!-- 左侧细图标工具栏 + 贴边滑出抽屉（经 shell 模块入口引入） -->
          <LeftToolbar
            v-model:active-drawer="leftDrawer"
            :has-doc="!!doc"
            :file-name="fileName"
            :is-dirty="isDirty"
            :onnx-source="sourceOnnx"
            :can-undo="canUndo"
            :can-redo="canRedo"
            :connect-mode="connectMode"
            :selected-count="selectedIds.length"
            :view-path="viewPath"
            :right-open="rightDockOpen"
            :right-tab="rightDockTab"
            @new-model="createNewModel"
            @open-file="openFileFromTopBar"
            @export-nir="handleExport"
            @export-png="exportCanvasPng"
            @undo="undoDoc"
            @redo="redoDoc"
            @toggle-connect="toggleConnectMode"
            @quick-add-node="openNewNodeDialog(null)"
            @open-search="openNodeSearch"
            @select-all="selectAllCanvasNodes"
            @fit-all="fitAllCanvas"
            @group-selected="groupSelectedNodes"
            @navigate-subgraph="navigateTo"
            @toggle-right-tab="toggleRightTab"
            @open-snippet="onOpenSnippet('norse')"
            @toggle-language="toggleLanguage"
            @show-docs="showDocs"
            @zoom-in="zoomCanvas(1.25)"
            @zoom-out="zoomCanvas(0.8)"
            @zoom-reset="resetCanvasZoom"
            @go-home="route = ROUTE_HOME"
          >
            <template #nodes>
              <NodePalette
                embedded
                :disabled="!doc"
                @add-node="onPaletteAddNode"
                @open-search="onOpenNodeSearchFromDrawer"
              />
            </template>
          </LeftToolbar>

          <!-- 右侧可折叠、可拖拽宽度的多标签侧栏：节点 / 仿真 / 兼容性 -->
          <RightDock
            v-model:open="rightDockOpen"
            v-model:active-tab="rightDockTab"
            v-model:width="rightDockWidth"
          >
            <template #node>
              <ModelSidebar
                embedded
                :is-visible="true"
                :selected-node="selectedNode"
                :node-issues="selectedNodeIssues"
                :base-path="viewPath"
                @action="handleCanvasAction"
              />
            </template>

            <template #sim>
              <SimPanel
                ref="simPanelRef"
                embedded
                :local-result="simLocalResult"
                :backend-runs="simBackendRuns"
                :selected-name="simProbeName"
                :threshold="simDiffThreshold"
                @local-result="onSimLocalResult"
                @backend-run="onSimBackendRun"
                @update:threshold="simDiffThreshold = $event"
                @control-state="onSimControlState"
              />
            </template>

            <template #compat>
              <CompatPanel
                :active="rightDockOpen && rightDockTab === 'compat'"
                @open-snippet="onOpenSnippet"
              />
            </template>
          </RightDock>

          <!-- 居中节点搜索添加框（双击空白 / 右键“添加节点” / N 键弹出，并入原 NewNodeDialog 能力） -->
          <NodeSearchModal
            :visible="newNodeDialogVisible"
            :default-channels="lastNeuronChannels"
            @close="newNodeDialogVisible = false"
            @create="handleCreateNode"
          />

          <!-- 通道剪枝对话框 -->
          <PruneDialog
            :visible="pruneDialog.visible"
            :node-name="pruneDialog.name"
            :base-path="viewPath"
            @close="pruneDialog.visible = false"
            @confirm="onPruneConfirm"
          />

          <!-- ONNX 导入对话框 -->
          <OnnxImportDialog
            :visible="onnxDialogVisible"
            :file-name="onnxPending ? onnxPending.fileName : ''"
            :error="onnxError"
            @close="onOnnxDialogClose"
            @confirm="onOnnxImportConfirm"
          />

          <!-- 加载代码片段对话框 -->
          <SnippetDialog
            :visible="snippetDialogVisible"
            :initial-target="snippetTarget"
            :file-name="fileName"
            @close="snippetDialogVisible = false"
          />
        </div>
      </div>

      <!-- 文档弹窗（六标签，含快捷键总表与关于/许可） -->
      <DocsDialog
        :visible="docsVisible"
        :default-tab="docsDefaultTab"
        @close="docsVisible = false"
      />
    </div>
  </el-config-provider>
</template>

<script>
// App.vue：唯一装配点（分层约定：只经各模块入口 index.js 引用模块，不钻内部文件）。
import { ref, reactive, computed, watch } from 'vue'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import enLocale from 'element-plus/es/locale/lang/en'
import { Search } from 'lucide-vue-next'
import AppTopBar from './components/AppTopBar.vue'
import DocsDialog from './components/DocsDialog.vue'
import { LeftToolbar, RightDock } from './components/shell/index.js'
import {
  NetworkCanvas,
  ModelSidebar,
  NodePalette,
  NodeSearchModal,
  PruneDialog,
  SubgraphBar,
  CompatPanel,
  SnippetDialog,
  OnnxImportDialog,
} from './components/editor/index.js'
import { SimPanel } from './components/sim/index.js'
import { ROUTE_HOME, ROUTE_EDITOR, ROUTE_NWB, ROUTE_EDF } from './io/fileRouter.js'
import { t, tv, locale, setLocale } from './i18n/index.js'
import { provideAppContext } from './app/context.js'
import { createDocumentService } from './app/services/documentService.js'
import { createSimulationService } from './app/services/simulationService.js'
import { createNwbService } from './app/services/nwbService.js'
import { createStimulusService } from './app/bridges/nwbToStimulus.js'
import { useLabelState } from './app/composables/useLabelState.js'
import { useEditorDoc } from './app/composables/useEditorDoc.js'
import { useEditorEditing } from './app/composables/useEditorEditing.js'
import { useSimResults } from './app/composables/useSimResults.js'
import { useFileOpen } from './app/composables/useFileOpen.js'
import { useViewRouter } from './app/composables/useViewRouter.js'
import { useKeymaps } from './app/composables/useKeymaps.js'

export default {
  name: 'App',
  components: {
    AppTopBar,
    DocsDialog,
    LeftToolbar,
    RightDock,
    NetworkCanvas,
    ModelSidebar,
    NodePalette,
    NodeSearchModal,
    PruneDialog,
    OnnxImportDialog,
    SubgraphBar,
    CompatPanel,
    SnippetDialog,
    SimPanel,
  },
  setup() {
    // ---- 应用服务装配 ----
    const documentService = createDocumentService()
    const simulationService = createSimulationService()
    const nwbService = createNwbService()
    const stimulusService = createStimulusService({ nwb: nwbService })
    provideAppContext({
      document: documentService,
      simulation: simulationService,
      nwb: nwbService,
      stimulus: stimulusService,
    })

    const networkCanvasRef = ref(null)
    const topBarRef = ref(null)
    const activeViewRef = ref(null)
    const simPanelRef = ref(null)
    const route = ref(ROUTE_HOME)

    // ---- 壳层浮层状态（左侧滑出抽屉 + 右侧折叠多标签栏）----
    const leftDrawer = ref('')
    const rightDockOpen = ref(false)
    const rightDockTab = ref('node')
    const rightDockWidth = ref(360)
    const canvasViewportInset = computed(() => ({
      left: leftDrawer.value ? 300 : 44,
      right: rightDockOpen.value ? rightDockWidth.value : 38,
    }))

    // 顶栏运行按钮同步状态（来自 SimPanel control-state 上报）
    const simControl = reactive({
      runningLocal: false,
      runningBackend: false,
      selectedBackendsCount: 0,
      online: false,
    })
    const onSimControlState = (state) => {
      if (!state) return
      simControl.runningLocal = !!state.runningLocal
      simControl.runningBackend = !!state.runningBackend
      simControl.selectedBackendsCount = Number(state.selectedBackendsCount) || 0
      simControl.online = !!state.online
    }

    // ---- 装配 composable ----
    const label = useLabelState({ route, activeViewRef })
    const editor = useEditorDoc({ documentService })
    const editing = useEditorEditing({ editor, canvasRef: networkCanvasRef })
    const sim = useSimResults({
      selectedNode: editor.selectedNode,
      qualifyLocal: editor.qualifyLocal,
      localOfQualified: editor.localOfQualified,
    })

    const DOCS_TAB_BY_ROUTE = {
      [ROUTE_EDITOR]: 'nir',
      [ROUTE_NWB]: 'nwb',
      [ROUTE_EDF]: 'eeg',
      [ROUTE_HOME]: 'quick',
    }
    const docsVisible = ref(false)
    const docsDefaultTab = ref('quick')
    const showDocs = () => {
      docsDefaultTab.value = DOCS_TAB_BY_ROUTE[route.value] || 'quick'
      docsVisible.value = true
    }
    const openDocsQuick = () => {
      docsDefaultTab.value = 'quick'
      docsVisible.value = true
    }

    const fileOpen = useFileOpen({ route, activeViewRef, editor, editing, sim })
    const router = useViewRouter({
      route,
      activeViewRef,
      label,
      editor,
      openers: {
        [ROUTE_EDITOR]: fileOpen.openEditorFile,
        [ROUTE_NWB]: fileOpen.openNwbFile,
        [ROUTE_EDF]: fileOpen.openEdfFile,
      },
      exportNir: editor.handleExport,
      exportData: label.handleExportData,
    })
    useKeymaps({
      route,
      canvasRef: networkCanvasRef,
      topBarRef,
      activeViewRef,
      editor,
      editing,
      router,
      openDocsQuick,
      onEscape: () => {
        if (leftDrawer.value) {
          leftDrawer.value = ''
          return true
        }
        return false
      },
    })

    // 换文件时收起左侧抽屉，保持画布清爽
    watch(editor.loadSeq, () => {
      leftDrawer.value = ''
    })

    // 选中节点：若当前正停在展开的「仿真」标签，保持停在仿真（同步更新探针图）；
    // 否则展开右侧栏并切到「节点」标签查看与编辑参数
    const openRightTab = (tab) => {
      rightDockTab.value = tab
      rightDockOpen.value = true
    }
    const toggleRightTab = (tab) => {
      if (rightDockOpen.value && rightDockTab.value === tab) {
        rightDockOpen.value = false
      } else {
        openRightTab(tab)
      }
    }
    const onNodeSelect = (node) => {
      editing.handleNodeSelect(node)
      if (!(rightDockOpen.value && rightDockTab.value === 'sim')) {
        openRightTab('node')
      }
    }
    const onSelectionChange = (ids) => {
      editing.handleSelectionChange(ids)
      if (ids.length === 1 && !(rightDockOpen.value && rightDockTab.value === 'sim')) {
        openRightTab('node')
      }
    }
    // Enter 键编辑选中节点（useEditorEditing 置 sidebarVisible=true）联动展开节点标签
    watch(editor.sidebarVisible, (vis) => {
      if (vis && editor.selectedNode.value && !(rightDockOpen.value && rightDockTab.value === 'sim')) {
        openRightTab('node')
      }
    })

    // 顶栏主运行按钮动作转发到 SimPanel，并自动切到「仿真」标签查看结果
    const onTopRunLocal = () => {
      openRightTab('sim')
      if (simPanelRef.value && typeof simPanelRef.value.onRunLocal === 'function') {
        simPanelRef.value.onRunLocal()
      }
    }
    const onTopCancelLocal = () => {
      if (simPanelRef.value && typeof simPanelRef.value.onCancelLocal === 'function') {
        simPanelRef.value.onCancelLocal()
      }
    }
    const onTopRunBackends = () => {
      openRightTab('sim')
      if (simPanelRef.value && typeof simPanelRef.value.onRunBackends === 'function') {
        simPanelRef.value.onRunBackends()
      }
    }
    const onTopCancelBackends = () => {
      if (simPanelRef.value && typeof simPanelRef.value.onCancelBackends === 'function') {
        simPanelRef.value.onCancelBackends()
      }
    }

    // 左侧工具栏动作
    const openFileFromTopBar = () => {
      if (topBarRef.value && typeof topBarRef.value.openFileBrowser === 'function') {
        topBarRef.value.openFileBrowser()
      }
    }
    const exportCanvasPng = () => editing.canvasMethod('exportImage')
    const selectAllCanvasNodes = () => editing.canvasMethod('selectAllNodes')
    const fitAllCanvas = () => editing.canvasMethod('fitAll')
    const zoomCanvas = (factor) => editing.canvasMethod('zoomStep', factor)
    const resetCanvasZoom = () => editing.canvasMethod('zoomReset')
    const groupSelectedNodes = () => {
      editing.handleCanvasAction({ kind: 'request-group', names: [...editor.selectedIds.value] })
    }
    const onOpenNodeSearchFromDrawer = () => {
      leftDrawer.value = ''
      editing.openNewNodeDialog(null)
    }
    const toggleLanguage = () => {
      setLocale(locale.value === 'zh' ? 'en' : 'zh')
    }

    // 代码片段弹窗
    const snippetDialogVisible = ref(false)
    const snippetTarget = ref('norse')
    const onOpenSnippet = (target) => {
      snippetTarget.value = target || 'norse'
      snippetDialogVisible.value = true
    }

    const elLocale = computed(() => (locale.value === 'en' ? enLocale : zhCn))

    return {
      networkCanvasRef,
      topBarRef,
      activeViewRef,
      simPanelRef,
      leftDrawer,
      rightDockOpen,
      rightDockTab,
      rightDockWidth,
      canvasViewportInset,
      simControl,
      simStatus: simulationService.status,
      onSimControlState,
      openRightTab,
      toggleRightTab,
      onTopRunLocal,
      onTopCancelLocal,
      onTopRunBackends,
      onTopCancelBackends,
      openFileFromTopBar,
      exportCanvasPng,
      selectAllCanvasNodes,
      fitAllCanvas,
      zoomCanvas,
      resetCanvasZoom,
      groupSelectedNodes,
      onOpenNodeSearchFromDrawer,
      toggleLanguage,
      // 编辑器 Ctrl+F 节点查找
      nodeSearchVisible: editing.nodeSearchVisible,
      nodeSearchQuery: editing.nodeSearchQuery,
      nodeSearchMatches: editing.nodeSearchMatches,
      nodeSearchInputRef: editing.nodeSearchInputRef,
      openNodeSearch: editing.openNodeSearch,
      onSearchInput: editing.onSearchInput,
      onSearchEnter: editing.onSearchEnter,
      closeNodeSearch: editing.closeNodeSearch,
      Search,
      route,
      ROUTE_HOME,
      ROUTE_EDITOR,
      activeView: router.activeView,
      currentLabelState: label.currentLabelState,
      openFileAuto: router.openFileAuto,
      handleExportData: label.handleExportData,
      createNewModel: fileOpen.createNewModel,
      docsVisible,
      docsDefaultTab,
      showDocs,
      newNodeDialogVisible: editing.newNodeDialogVisible,
      lastNeuronChannels: editing.lastNeuronChannels,
      openNewNodeDialog: editing.openNewNodeDialog,
      pruneDialog: editing.pruneDialog,
      onnxPending: fileOpen.onnxPending,
      onnxDialogVisible: fileOpen.onnxDialogVisible,
      onnxError: fileOpen.onnxError,
      sourceOnnx: fileOpen.sourceOnnx,
      onnxWarnings: fileOpen.onnxWarnings,
      formatOnnxWarning: fileOpen.formatOnnxWarning,
      snippetDialogVisible,
      snippetTarget,
      onOpenSnippet,
      onPaletteAddNode: editing.onPaletteAddNode,
      fileName: editor.fileName,
      isDirty: editor.isDirty,
      canUndo: editor.canUndo,
      canRedo: editor.canRedo,
      undoDoc: editor.undoDoc,
      redoDoc: editor.redoDoc,
      selectedIds: editor.selectedIds,
      onOnnxDialogClose: fileOpen.onOnnxDialogClose,
      onOnnxImportConfirm: fileOpen.onOnnxImportConfirm,
      // 仿真结果与着色
      simLocalResult: sim.simLocalResult,
      simBackendRuns: sim.simBackendRuns,
      simDiffThreshold: sim.simDiffThreshold,
      simProbeName: sim.simProbeName,
      simRatesView: sim.simRatesView,
      simDiffView: sim.simDiffView,
      onSimLocalResult: sim.onSimLocalResult,
      onSimBackendRun: sim.onSimBackendRun,
      doc: editor.doc,
      viewData: editor.viewData,
      validation: editor.validation,
      selectedNode: editor.selectedNode,
      connectMode: editor.connectMode,
      loadSeq: editor.loadSeq,
      hasModel: editor.hasModel,
      issueWhere: editor.issueWhere,
      changedNamesLocal: editor.changedNamesLocal,
      issueNodeNamesLocal: editor.issueNodeNamesLocal,
      issueEdgeKeysLocal: editor.issueEdgeKeysLocal,
      selectedNodeIssues: editor.selectedNodeIssues,
      viewPath: editor.viewPath,
      viewKey: editor.viewKey,
      navigateTo: editor.navigateTo,
      elLocale,
      onNodeSelect,
      onSelectionChange,
      handleNodeDeselect: editing.handleNodeDeselect,
      handleCanvasAction: editing.handleCanvasAction,
      handleCreateNode: editing.handleCreateNode,
      onPruneConfirm: editing.onPruneConfirm,
      toggleConnectMode: editing.toggleConnectMode,
      handleExport: editor.handleExport,
      tv,
      t,
    }
  },
}
</script>

<style>
#app {
  height: 100vh;
  width: 100vw;
  font-family: var(--sv-font);
  position: relative;
  overflow: hidden;
  margin: 0;
  padding: 0;
  background-color: var(--sv-bg-base);
  color: var(--sv-text-regular);
}

/* 主内容区：顶栏 fixed 不占文档流，统一让出顶栏高度（48px） */
.app-main {
  position: absolute;
  top: 48px;
  left: 0;
  right: 0;
  bottom: 0;
}

.editor-tree {
  position: relative;
  width: 100%;
  height: 100%;
  overflow: hidden;
}

/* 画布铺满整个工作区，侧栏与抽屉浮于其上不挤压画布 */
.main-view {
  position: absolute;
  inset: 0;
  background-color: var(--sv-bg-canvas);
  width: 100%;
  height: 100%;
}

/* 顶部浮层容器：Ctrl+F 查找条 / 校验问题清单 / 子图面包屑 */
.top-overlay {
  position: fixed;
  top: 60px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 1400;
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 8px;
  max-width: min(860px, calc(100vw - 140px));
}

.node-search {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  background: var(--sv-bg-panel-glass);
  backdrop-filter: blur(10px);
  border: 1px solid var(--sv-primary);
  border-radius: var(--sv-radius);
  box-shadow: var(--sv-shadow-pop);
}

.node-search-icon {
  flex: none;
  color: var(--sv-text-secondary);
}

.node-search-input {
  flex: 1 1 auto;
  min-width: 240px;
  background: transparent;
  border: none;
  outline: none;
  color: var(--sv-text-primary);
  font-family: var(--sv-font);
  font-size: 14px;
}

.node-search-input::placeholder {
  color: var(--sv-text-muted, var(--sv-text-secondary));
}

.node-search-count {
  flex: none;
  color: var(--sv-text-secondary);
  font-size: 12px;
  white-space: nowrap;
}

.issue-list {
  max-height: 30vh;
  overflow-y: auto;
  background: var(--sv-bg-panel-glass);
  backdrop-filter: blur(10px);
  border: 1px solid var(--sv-node-border-issue);
  border-radius: var(--sv-radius);
  padding: 10px 14px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  box-shadow: var(--sv-shadow-pop);
  min-width: 0;
}

.issue-entry {
  display: flex;
  align-items: baseline;
  gap: 10px;
  font-size: 13px;
  line-height: 1.5;
}

.issue-where {
  flex: none;
  color: var(--sv-danger);
  font-weight: 600;
  font-family: var(--sv-font-mono);
  font-size: 13px;
}

.issue-msg {
  color: var(--sv-text-regular);
  word-break: break-all;
  min-width: 0;
}
</style>
