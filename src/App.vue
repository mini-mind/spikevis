<template>
  <!-- el-config-provider:Element Plus 内置文案的 locale 跟随界面语言切换 -->
  <el-config-provider :locale="elLocale">
    <div id="app">
      <!-- 功能菜单（两种模式共用，按 mode 出条目） -->
      <FunctionMenu
        :mode="mode"
        :has-doc="!!doc"
        :has-data-file="!!dataLabelState.hasFile"
        :can-undo="mode === 'data' ? dataLabelState.canUndo : canUndo"
        :can-redo="mode === 'data' ? dataLabelState.canRedo : canRedo"
        :undo-label="mode === 'data' ? dataLabelState.undoLabel : undoLabel"
        :redo-label="mode === 'data' ? dataLabelState.redoLabel : redoLabel"
        :connect-mode="connectMode"
        @open-file="openFileAuto"
        @show-about="showAbout"
        @export-nir="handleExport"
        @export-json="handleExportJson"
        @new-node="newNodeDialogVisible = true"
        @undo="undo"
        @redo="redo"
        @toggle-connect="toggleConnectMode"
        @to-data="mode = 'data'"
        @to-editor="mode = 'editor'"
        @export-data="handleExportData"
        @show-help="showHelp"
      />

      <!-- 数据打标视图（mode='data'；KeepAlive 保活，切回编辑器不丢会话；
           request-open：空态"打开文件…"按钮选中的原始 File 交 App 统一路由） -->
      <KeepAlive>
        <DataView v-if="mode === 'data'" ref="dataViewRef" @label-state="handleDataLabelState" @request-open="openFileAuto" />
      </KeepAlive>

      <!-- 编辑器树（mode='editor'）：B5 双树保活收尾（B2 偏离 1）。
           原先 v-if 每次互切都卸载重建整棵编辑器树；改为 v-show 常驻保活后，
           画布视口（缩放/平移）与组件内部状态在切模式期间原地保留，文档状态
           （doc/viewData/validation 等）本就在 App 层 refs，切换天然不丢。
           等效保活的取舍：design-UX §4.1 倾向 KeepAlive，但编辑器树是 App.vue
           模板的多根片段（浮层+画布+侧栏+对话框共用大量 App 层状态），抽成单组件
           再挂 KeepAlive 需要穿几十个 props/事件，风险远大于收益；v-show 同样
           不卸载组件（DOM 常驻、仅 display 切换），保活语义等价。两棵树同时常驻
           DOM 的内存代价与 KeepAlive 缓存方案相同。 -->
      <div v-show="mode === 'editor'" class="editor-tree">
      <!-- 顶部浮层:状态条 / 校验问题清单 / 子图面包屑统一收进一个居中限宽容器,
           内部按行排列,任何窗口宽度下都互不重叠、不被左上角菜单按钮压住 -->
      <div class="top-overlay">
        <!-- 顶部状态条 -->
        <div v-if="hasModel" class="status-bar">
          <span :class="modified ? 'status-modified' : 'status-clean'">
            {{ modified ? t('status.modified') : t('status.clean') }}
          </span>
          <span :class="validation && validation.ok ? 'status-ok' : 'status-bad'">
            {{ validationText }}
          </span>
          <span>{{ statusCounts }}</span>
          <span class="status-hint">{{ t('status.hint') }}</span>
        </div>

        <!-- 校验未过时的具体问题清单(紧跟状态条下方,一眼看到每个原因) -->
        <div v-if="hasModel && validation && !validation.ok" class="issue-list">
          <div v-for="(issue, i) in validation.issues" :key="i" class="issue-entry">
            <span class="issue-where">{{ issueWhere(issue) }}</span>
            <span class="issue-msg">{{ tv(issue) }}</span>
          </div>
        </div>

        <!-- 子图导航条:进入子图后显示层级面包屑与返回按钮(状态条正下方的第二行) -->
        <SubgraphBar
          :path="viewPath"
          @navigate="navigateTo"
        />
      </div>

      <!-- 主视图 - 充满整个页面 -->
      <div class="main-view">
        <NetworkCanvas
          :model-data="viewData"
          :has-model="hasModel"
          :changed-names="changedNamesLocal"
          :issue-nodes="issueNodeNamesLocal"
          :issue-edges="issueEdgeKeysLocal"
          :connect-mode="connectMode"
          :session-key="loadSeq"
          :view-key="viewKey"
          @node-select="handleNodeSelect"
          @node-deselect="handleNodeDeselect"
          @selection-change="handleSelectionChange"
          @request-open="openFileAuto"
          @action="handleCanvasAction"
          ref="networkCanvasRef"
        />
      </div>

      <!-- 右侧悬浮侧边栏 -->
      <ModelSidebar
        :is-visible="sidebarVisible"
        :selected-node="selectedNode"
        :node-issues="selectedNodeIssues"
        :base-path="viewPath"
        @action="handleCanvasAction"
      />

      <!-- 新建节点对话框 -->
      <NewNodeDialog
        :visible="newNodeDialogVisible"
        @close="newNodeDialogVisible = false"
        @create="handleCreateNode"
      />

      <!-- 通道剪枝对话框 -->
      <PruneDialog
        :visible="pruneDialog.visible"
        :doc="doc"
        :node-name="pruneDialog.name"
        :base-path="viewPath"
        @close="pruneDialog.visible = false"
        @confirm="onPruneConfirm"
      />

      <!-- 关于对话框 -->
      <AboutDialog
        :visible="aboutDialogVisible"
        @close="aboutDialogVisible = false"
      />
      </div>

      <!-- 帮助对话框（两种模式都可用；放 editor-tree 外面，数据模式下不被 v-show 隐藏；
           按 mode 显示对应模式段 + 通用段） -->
      <HelpDialog
        :visible="helpDialogVisible"
        :mode="mode"
        @close="helpDialogVisible = false"
      />
    </div>
  </el-config-provider>
</template>

<script>
import { ref, computed, nextTick, onMounted, onUnmounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import enLocale from 'element-plus/es/locale/lang/en'
import NetworkCanvas from './components/NetworkCanvas.vue'
import ModelSidebar from './components/ModelSidebar.vue'
import FunctionMenu from './components/FunctionMenu.vue'
import AboutDialog from './components/AboutDialog.vue'
import HelpDialog from './components/HelpDialog.vue'
import NewNodeDialog from './components/NewNodeDialog.vue'
import PruneDialog from './components/PruneDialog.vue'
import SubgraphBar from './components/SubgraphBar.vue'
import DataView from './components/data/DataView.vue'
import { createHistory, suggestGroupName, suggestNodeName, graphAt } from './core/nir/index.js'
import { applyEditAction } from './io/editorActions.js'
import { exportNirDocument, exportViewJson, buildViewDataAt, clampViewPath, openNirFile } from './io/nirIO.js'
import { loadJsonModel } from './io/jsonLoader.js'
import { ROUTE_DATA, ROUTE_SNIFF, resolveTarget } from './io/fileRouter.js'
import { sniffFileHdf5 } from './nwb/sniff.js'
import { validateDocument, changedNodeNames, changedNamesAt } from './core/nir/validate.js'
import { t, tv, tvError, tLabel, locale } from './i18n/index.js'

export default {
  name: 'App',
  components: {
    NetworkCanvas,
    ModelSidebar,
    FunctionMenu,
    AboutDialog,
    HelpDialog,
    NewNodeDialog,
    PruneDialog,
    SubgraphBar,
    DataView
  },
  setup() {
    const networkCanvasRef = ref(null)

    // ---- 顶层模式（design-UX §1.4：'editor' | 'data' 双模式互切，不引路由）----
    // 完整的菜单/i18n/主题整合在 B5；B2 只做能切换、能打开文件的最小壳。
    const mode = ref('editor')
    const dataViewRef = ref(null)
    // 数据打标视图的撤销/重做入口状态（DataView 的 labelStore 经 label-state 事件上报；
    // 编辑器的 canUndo/undoLabel 来自它自己的 history，菜单 props 按 mode 切换数据源）
    const dataLabelState = ref({ canUndo: false, canRedo: false, undoLabel: '', redoLabel: '' })
    const handleDataLabelState = (state) => {
      dataLabelState.value = state
    }
    // 菜单"导出打标结果"：交给数据视图（确认框、组装、下载都在 DataView.exportLabels）
    const handleExportData = () => {
      if (dataViewRef.value && typeof dataViewRef.value.exportLabels === 'function') {
        dataViewRef.value.exportLabels()
      }
    }

    const aboutDialogVisible = ref(false)
    // 帮助弹窗（品牌统一轮新增）：两种模式共用一个弹窗，内容按当前 mode 分段
    const helpDialogVisible = ref(false)
    const newNodeDialogVisible = ref(false)
    // 通道剪枝对话框:{ visible, name }
    const pruneDialog = ref({ visible: false, name: '' })
    // doc:核心文档模型(不可变);originalDoc:最近一次载入的文件,用来算"是否已修改"
    const doc = ref(null)
    const originalDoc = ref(null)
    const fileName = ref('')
    const viewData = ref(null)
    const validation = ref(null)
    const changedNames = ref([])
    const selectedNode = ref(null)
    const sidebarVisible = ref(false)
    const connectMode = ref(false)
    // 画布当前多选的节点 id 清单(成组用)
    const selectedIds = ref([])
    // 会话序号:每载入一次新文件 +1,画布据此整体重排;编辑不换号,画布只做差量更新
    const loadSeq = ref(0)
    // 历史栈:每次编辑 commit,undo/redo 直接回引用
    const history = createHistory(null)

    // Element Plus 语言包跟随界面语言(组件内置文案:空状态、日期选择器等)
    const elLocale = computed(() => (locale.value === 'en' ? enLocale : zhCn))

    // ---- 进入子图:视图层状态 ----
    // viewPath 是从根图出发的子图名序列([] = 根层);它是"视图"状态,不进历史栈——
    // 文档由不可变历史管理,进出子图只是换一层看。撤销删掉所在子图时由
    // refreshView 里的 clampViewPath 夹回上层。
    const viewPath = ref([])
    const viewKey = computed(() => viewPath.value.join('/'))
    const viewPrefix = computed(() => viewPath.value.join('.'))
    // 当前层局部名 -> 文档全路径键(类型/校验问题的键都是点号限定的全路径)
    const qualifyLocal = (name) => (viewPrefix.value ? `${viewPrefix.value}.${name}` : name)
    const localOfQualified = (q) => {
      if (viewPath.value.length === 0) return q
      return q.startsWith(`${viewPrefix.value}.`) ? q.slice(viewPrefix.value.length + 1) : null
    }
    // 校验问题映射到当前层(画布标红用局部名)
    const issueNodeNamesLocal = computed(() => {
      if (viewPath.value.length === 0) return issueNodeNames.value
      const out = new Set()
      for (const q of issueNodeNames.value) {
        const local = localOfQualified(q)
        if (local) out.add(local)
      }
      return [...out]
    })
    const issueEdgeKeysLocal = computed(() => {
      if (viewPath.value.length === 0) return issueEdgeKeys.value
      const out = []
      for (const key of issueEdgeKeys.value) {
        const [a, b] = key.split('->')
        const la = localOfQualified(a)
        const lb = localOfQualified(b)
        if (la && lb) out.push(`${la}->${lb}`)
      }
      return out
    })
    // 脏标记映射到当前层:根层用 changedNodeNames(子图内部改动会把组节点标脏),
    // 子图内部用 changedNamesAt 取该层的局部名
    const changedNamesLocal = computed(() => {
      if (viewPath.value.length === 0) return changedNames.value
      if (!originalDoc.value || !doc.value) return []
      return [...changedNamesAt(originalDoc.value, doc.value, viewPath.value)]
    })
    // 换层后清掉旧层的选中与连线模式(选中节点属于旧层,不跨层保留)
    const clearLayerState = () => {
      selectedNode.value = null
      selectedIds.value = []
      sidebarVisible.value = false
      connectMode.value = false
    }
    // 进入子图(双击/右键/侧栏按钮):目标必须是当前层里的子图节点
    const enterSubgraph = (name) => {
      if (!doc.value) return
      let graph
      try {
        graph = graphAt(doc.value, viewPath.value)
      } catch (e) {
        return
      }
      if (!graph.children || !(name in graph.children)) return
      if (graph.children[name].type !== 'NIRGraph') return
      viewPath.value = [...viewPath.value, name]
      clearLayerState()
      // 视图数据是"路径 -> 视图"的派生:换层后重建(文档没变,只换看的那层)
      refreshView(doc.value)
    }
    // 面包屑/返回按钮:回到第 depth 层(0 = 根层)
    const navigateTo = (depth) => {
      const d = Math.max(0, Math.min(Number(depth) || 0, viewPath.value.length))
      if (d === viewPath.value.length) return
      viewPath.value = viewPath.value.slice(0, d)
      clearLayerState()
      refreshView(doc.value)
    }

    const hasModel = computed(() => !!viewData.value)
    const modified = computed(() => !!doc.value && doc.value !== originalDoc.value)
    const canUndo = computed(() => !!doc.value && history.canUndo())
    const canRedo = computed(() => !!doc.value && history.canRedo())
    // 历史栈标签是结构化对象 { label, code, params }:菜单/提示用它按当前语言显示
    const undoLabel = computed(() => history.lastLabel())
    const redoLabel = computed(() => history.nextRedoLabel())

    const validationText = computed(() => {
      if (!validation.value) return t('status.unvalidated')
      if (validation.value.ok) return t('status.validated')
      const n = validation.value.issues.length
      return t('status.invalid', { n })
    })
    // 问题清单里的定位标签:边 / 节点 / 整体
    const issueWhere = (issue) => {
      if (issue.edge) return t('issue.whereEdge', { src: issue.edge[0], dst: issue.edge[1] })
      if (issue.path) return t('issue.whereNode', { node: issue.path })
      return t('issue.whereModel')
    }
    const statusCounts = computed(() => {
      if (!viewData.value) return ''
      const s = viewData.value.summary
      return t('status.counts', { nodes: s.nodeCount, edges: s.edgeCount })
    })

    // 画布标红:有 path 的 issue 标节点,type-mismatch 的边标边
    const issueNodeNames = computed(() => {
      if (!validation.value) return []
      const names = new Set()
      for (const issue of validation.value.issues) {
        if (issue.path) names.add(issue.path)
        if (issue.edge) {
          names.add(issue.edge[0])
          names.add(issue.edge[1])
        }
      }
      return [...names]
    })
    const issueEdgeKeys = computed(() => {
      if (!validation.value) return []
      return validation.value.issues
        .filter((i) => i.kind === 'type-mismatch' && i.edge)
        .map((i) => `${i.edge[0]}->${i.edge[1]}`)
    })
    // 侧栏里显示当前节点的问题文字(校验问题的 path 是全路径键,要按当前层限定;
    // 显示走 tv():按当前语言出核心层结构化文案)
    const selectedNodeIssues = computed(() => {
      if (!validation.value || !selectedNode.value) return []
      const qualifiedId = qualifyLocal(selectedNode.value.id)
      return validation.value.issues
        .filter((i) => i.path === qualifiedId)
        .map((i) => tv(i))
    })

    // 编辑后重建视图:校验 + 视图模型(按当前所在层) + 脏标记
    const refreshView = (docValue) => {
      doc.value = docValue
      if (!docValue) {
        viewPath.value = []
        viewData.value = null
        validation.value = null
        changedNames.value = []
        return
      }
      // 撤销可能把当前所在的子图删掉:先把视图路径夹回仍然存在的最深一层
      const clamped = clampViewPath(docValue, viewPath.value)
      if (clamped.length !== viewPath.value.length) {
        viewPath.value = clamped
        clearLayerState()
        ElMessage.info(t('subgraph.undoDropped'))
      }
      const v = validateDocument(docValue)
      validation.value = v
      viewData.value = buildViewDataAt(docValue, viewPath.value, v.types)
      changedNames.value = originalDoc.value ? [...changedNodeNames(originalDoc.value, docValue)] : []
      // 侧栏选中的节点跟着刷新(编辑参数后数值要更新)
      if (selectedNode.value && viewData.value) {
        selectedNode.value = viewData.value.nodes[selectedNode.value.id] || null
        if (!selectedNode.value) sidebarVisible.value = false
      }
    }

    // 编辑动作统一入口:警告确认 -> 应用 -> 进历史栈 -> 刷新
    const dispatch = async (action) => {
      if (!doc.value) {
        ElMessage.warning(t('msg.loadFirst'))
        return
      }
      try {
        let result = applyEditAction(doc.value, action)
        // 删除等动作带连通性预警:未确认就弹确认框(预警文字按当前语言显示)
        if (!result.applied && result.warnings.length > 0) {
          const warningText = (result.warningsX && result.warningsX.length > 0)
            ? result.warningsX.map((w) => tv(w)).join(';')
            : result.warnings.join(';')
          try {
            await ElMessageBox.confirm(
              t('msg.boxDisconnectBody', { warnings: warningText, label: tLabel(result) }),
              t('msg.boxDisconnectTitle'),
              {
                type: 'warning',
                confirmButtonText: t('msg.boxConfirmProceed'),
                cancelButtonText: t('common.cancel'),
              }
            )
          } catch (e) {
            return // 用户取消
          }
          result = applyEditAction(doc.value, { ...action, confirmed: true })
        }
        if (!result.applied) {
          ElMessage.warning(t('msg.opNotApplied'))
          return
        }
        // 历史栈存结构化标签 { label, code, params }:菜单与提示按当前语言显示
        history.commit(result.doc, { label: result.label, code: result.code, params: result.params })
        refreshView(result.doc)
        ElMessage.success(t('msg.done', { label: tLabel(result) }))
      } catch (error) {
        // 非法输入被核心拒绝:提示原因,文档不动(剪枝拒绝按当前语言重建)
        ElMessage.error(tvError(error))
      }
    }

    // 撤销/重做按 mode 分派：数据模式走打标历史（labelStore），编辑器走文档历史
    const undo = () => {
      if (mode.value === 'data') {
        if (dataViewRef.value) dataViewRef.value.undoLabelAction()
        return
      }
      const prev = history.undo()
      if (!prev) {
        ElMessage.info(t('msg.noUndo'))
        return
      }
      refreshView(history.current)
      ElMessage.success(t('msg.undone', { label: tLabel(history.nextRedoLabel()) }))
    }

    const redo = () => {
      if (mode.value === 'data') {
        if (dataViewRef.value) dataViewRef.value.redoLabelAction()
        return
      }
      const next = history.redo()
      if (!next) {
        ElMessage.info(t('msg.noRedo'))
        return
      }
      refreshView(history.current)
      ElMessage.success(t('msg.redone', { label: tLabel(history.lastLabel()) }))
    }

    // 批量删除当前层选中的节点:走 dispatch 的预警确认流程(一次确认、一条历史)
    const removeSelectedNodes = async () => {
      const names = [...selectedIds.value]
      if (!doc.value || names.length === 0) return
      await dispatch({ kind: 'removeNodes', path: [...viewPath.value], names })
    }

    // 全局快捷键:输入框聚焦时不触发;按 mode 分派（design-UX §4.1 键盘冲突对策）
    // 数据打标模式：1/2/3 打标、0 清除、N 下一个未打标、Ctrl+Z/Ctrl+Shift+Z 撤销重做
    // （design-UX §2.5/§2.6；编辑器的 Delete/连线逻辑在数据模式不挂）
    const DATA_MODE_KEYS = {
      1: (dv) => dv.applyLabel('good'),
      2: (dv) => dv.applyLabel('mua'),
      3: (dv) => dv.applyLabel('noise'),
      0: (dv) => dv.clearSelectedLabels(),
      n: (dv) => dv.gotoNextUnlabeled(),
      N: (dv) => dv.gotoNextUnlabeled(),
    }
    const handleKeydown = (event) => {
      const el = document.activeElement
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable)) {
        return
      }
      if (mode.value === 'data') {
        const dv = dataViewRef.value
        if (!dv) return
        if (event.ctrlKey || event.metaKey) {
          if (event.key.toLowerCase() === 'z') {
            event.preventDefault()
            if (event.shiftKey) {
              dv.redoLabelAction()
            } else {
              dv.undoLabelAction()
            }
          }
          return // 其余组合键不抢
        }
        if (event.altKey || event.repeat) return
        const act = DATA_MODE_KEYS[event.key]
        if (act) {
          event.preventDefault()
          act(dv)
        }
        return
      }
      if (mode.value !== 'editor') {
        return
      }
      if (event.key === 'Delete' || event.key === 'Backspace') {
        if (selectedIds.value.length > 0 && doc.value) {
          event.preventDefault()
          removeSelectedNodes()
        }
        return
      }
      if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== 'z') {
        return
      }
      event.preventDefault()
      if (event.shiftKey) {
        redo()
      } else {
        undo()
      }
    }
    onMounted(() => {
      window.addEventListener('keydown', handleKeydown)
      window.addEventListener('dragover', handleWindowDragOver)
      window.addEventListener('drop', handleWindowDrop)
    })
    onUnmounted(() => {
      window.removeEventListener('keydown', handleKeydown)
      window.removeEventListener('dragover', handleWindowDragOver)
      window.removeEventListener('drop', handleWindowDrop)
    })

    // 处理节点选择
    const handleNodeSelect = (node) => {
      selectedNode.value = node
      sidebarVisible.value = true
    }
    const handleNodeDeselect = () => {
      selectedNode.value = null
      sidebarVisible.value = false
    }
    // 多选清单变化(画布 select/deselect 事件都会走这里)
    const handleSelectionChange = (ids) => {
      selectedIds.value = ids
      if (ids.length === 1) {
        selectedNode.value = viewData.value ? viewData.value.nodes[ids[0]] || null : null
        sidebarVisible.value = !!selectedNode.value
      } else {
        selectedNode.value = null
        sidebarVisible.value = false
      }
    }

    // 画布/侧栏发来的编辑动作(界面只给局部名,这里统一补上当前层路径前缀)
    const handleCanvasAction = async (action) => {
      switch (action.kind) {
        case 'request-enter':
          enterSubgraph(action.name)
          break
        case 'request-remove':
          await dispatch({ kind: 'removeNode', path: [...viewPath.value], name: action.name })
          break
        case 'request-rename': {
          if (!doc.value) {
            ElMessage.warning(t('msg.loadFirstShort'))
            return
          }
          let graph
          try {
            graph = graphAt(doc.value, viewPath.value)
          } catch (e) {
            graph = null
          }
          if (!graph || !graph.children || !graph.children[action.name]) {
            ElMessage.warning(t('msg.loadFirstShort'))
            return
          }
          try {
            const { value } = await ElMessageBox.prompt(
              t('msg.boxRenamePrompt', { name: action.name }),
              t('msg.boxRenameTitle'),
              { inputValue: action.name, inputPattern: /^[^./]+$/, inputErrorMessage: t('msg.boxNameRule') }
            )
            await dispatch({ kind: 'rename', path: [...viewPath.value], oldName: action.name, newName: value.trim() })
          } catch (e) {
            // 用户取消
          }
          break
        }
        case 'request-disconnect':
          await dispatch({ kind: 'disconnect', path: [...viewPath.value], src: action.src, dst: action.dst })
          break
        case 'request-connect-mode':
          connectMode.value = true
          break
        case 'request-connect-mode-off':
          connectMode.value = false
          break
        case 'request-add-node':
          newNodeDialogVisible.value = true
          break
        case 'request-prune':
          if (!doc.value) {
            ElMessage.warning(t('msg.loadFirstShort'))
            return
          }
          pruneDialog.value = { visible: true, name: action.name }
          break
        case 'request-group': {
          if (!doc.value) {
            ElMessage.warning(t('msg.loadFirstShort'))
            return
          }
          const names = Array.isArray(action.names) ? action.names : []
          if (names.length < 2) {
            ElMessage.warning(t('msg.boxGroupNeedMore'))
            return
          }
          try {
            const suggested = suggestGroupName(doc.value, viewPath.value)
            const { value } = await ElMessageBox.prompt(
              t('msg.boxGroupPrompt', { count: names.length, names: names.join(', ') }),
              t('msg.boxGroupTitle'),
              { inputValue: suggested, inputPattern: /^[^./]+$/, inputErrorMessage: t('msg.boxNameRule') }
            )
            await dispatch({ kind: 'group', path: [...viewPath.value], names, name: value.trim() })
          } catch (e) {
            // 用户取消
          }
          break
        }
        case 'request-ungroup':
          await dispatch({ kind: 'ungroup', path: [...viewPath.value, action.name] })
          break
        case 'connect':
          await dispatch({ ...action, path: [...viewPath.value] })
          break
        default:
          await dispatch(action)
      }
    }

    // 新建节点:名字留空时按当前层自动建议;加到当前所在层(可能是子图内部)
    const handleCreateNode = (payload) => {
      if (!doc.value) {
        ElMessage.warning(t('msg.loadFirst'))
        return
      }
      const withName = { kind: 'addNode', ...payload, path: [...viewPath.value] }
      if (!withName.name) withName.name = suggestNodeName(doc.value, viewPath.value, payload.type)
      newNodeDialogVisible.value = false
      dispatch(withName)
    }

    // 剪枝对话框确认:按预览过的 keep 清单执行(路径带当前层前缀)
    const onPruneConfirm = async ({ axis, keep }) => {
      const name = pruneDialog.value.name
      pruneDialog.value.visible = false
      await dispatch({ kind: 'pruneChannels', path: [...viewPath.value, name], axis, keep })
    }

    const toggleConnectMode = () => {
      if (!doc.value) {
        ElMessage.warning(t('msg.loadFirstModel'))
        return
      }
      connectMode.value = !connectMode.value
    }

    // 编辑器侧载入的落地(原来由菜单/画布解析后 emit fileDrop 走这里;
    // 自动识别轮起改为 openFileAuto 的 editor 分支直接调用,行为不变)
    const handleFileDrop = ({ file, data }) => {
      if (!data || !data.view) {
        ElMessage.error(t('msg.emptyParse'))
        return
      }
      originalDoc.value = data.doc || null
      fileName.value = data.fileName || (file ? file.name : '')
      connectMode.value = false
      selectedNode.value = null
      selectedIds.value = []
      sidebarVisible.value = false
      viewPath.value = [] // 换了文件:回到根层
      loadSeq.value += 1 // 换了文件:画布整体重排
      history.reset(data.doc || null)
      refreshView(data.doc || null)
      const s = data.view.summary
      const typeNote = data.typeCheckOk === false
        ? t('msg.loadNoteBad', { reason: data.typeCheckError || '-' })
        : ''
      ElMessage.success(t('msg.loaded', { name: fileName.value, nodes: s.nodeCount, edges: s.edgeCount, note: typeNote }))
    }

    // ---- 统一打开入口（自动识别轮）：任意入口（菜单"打开文件…"、编辑器/数据
    // 视图的空态按钮、拖进任一视图）选中的原始 File 都到这里：先按类型路由决定
    // 目标 mode，切过去，再走该模式现有的加载路径（不重写加载器）。
    // 路由规则是纯函数（src/io/fileRouter.js）：.nwb->data；.nir/.json->editor；
    // .h5/.hdf5/未知扩展名先内容嗅探（src/nwb/sniff.js，worker 里 h5wasm 查
    // /units 或 /general 组），带 NWB 结构走 data，否则按 NIR 试 editor。
    const routingFile = ref(false) // 路由+加载防重入（连点/连拖只处理第一个）
    const openFileAuto = async (file) => {
      if (!file || routingFile.value) return
      routingFile.value = true
      try {
        let { target, bySniff } = resolveTarget(file.name)
        if (target === ROUTE_SNIFF) {
          const sniff = await sniffFileHdf5(file)
          ;({ target, bySniff } = resolveTarget(file.name, sniff))
        }
        if (target === ROUTE_DATA) {
          // 数据打标视图：先切 mode，再交 DataView.openFile（守卫/打点/报错都在既有路径）
          mode.value = 'data'
          await nextTick() // KeepAlive 里 v-if 的 DataView 要等一拍才有 ref
          const dv = dataViewRef.value
          if (!dv || typeof dv.openFile !== 'function') {
            ElMessage.error(t('msg.parseFailed'))
            return
          }
          await dv.openFile(file)
        } else {
          // 编辑器视图：.json 走旧版只读查看，其余（.nir 与嗅探判来的）按 NIR 读入
          mode.value = 'editor'
          try {
            const lower = file.name.toLowerCase()
            const data = lower.endsWith('.json') && !bySniff
              ? loadJsonModel(await file.text(), file.name)
              : await openNirFile(file)
            handleFileDrop({ file, data })
          } catch (error) {
            console.error('文件解析失败:', error)
            // 扩展名点明是 .nir/.json 的沿用原有"解析失败"文案；嗅探路由来的
            // （NWB 试过不行/不是 HDF5，NIR 也读不开）报"无法识别的文件类型"
            ElMessage.error(bySniff ? t('msg.unrecognizedFile') : (error.message || t('msg.parseFailed')))
          }
        }
      } finally {
        routingFile.value = false
      }
    }

    // 拖拽统一路由：拖进任一视图（编辑器空态/已载模型画布/数据空态/已打开数据）
    // 都在这里拦下，按同一套规则选路。旧版组件级 drop 各自为政且"已载模型后拖
    // 文件到画布"会触发浏览器默认行为（页面跳走），窗口级拦截顺带修掉该问题。
    const dragHasFiles = (e) => !!(e.dataTransfer && [...(e.dataTransfer.types || [])].includes('Files'))
    const handleWindowDragOver = (e) => {
      if (dragHasFiles(e)) e.preventDefault() // 允许 drop（浏览器默认不允许）
    }
    const handleWindowDrop = (e) => {
      if (!dragHasFiles(e)) return
      e.preventDefault()
      const f = e.dataTransfer.files && e.dataTransfer.files[0]
      if (f) openFileAuto(f)
    }

    // 导出 .nir:必须先过校验(官方库默认读回时会做类型推断,不通过的文件读不回来)
    const handleExport = async () => {
      if (!doc.value) {
        ElMessage.warning(t('msg.noExportDoc'))
        return
      }
      const v = validateDocument(doc.value)
      if (!v.ok) {
        const reasons = v.issues.slice(0, 3).map((i) => tv(i)).join(';')
        ElMessage.error(t('msg.exportBlocked', {
          n: v.issues.length,
          reasons,
          more: v.issues.length > 3 ? ' …' : '',
        }))
        return
      }
      try {
        const blob = await exportNirDocument(doc.value)
        const base = (fileName.value || 'model.nir').replace(/\.(nir|json)$/i, '')
        const link = document.createElement('a')
        link.download = `${base}_exported.nir`
        link.href = URL.createObjectURL(blob)
        link.click()
        URL.revokeObjectURL(link.href)
        ElMessage.success(t('msg.exported', { name: `${base}_exported.nir` }))
      } catch (error) {
        console.error('导出失败:', error)
        ElMessage.error(tvError(error) || t('msg.exportFailed'))
      }
    }

    // 导出"仅查看用"JSON(明确标注不可往返)
    const handleExportJson = () => {
      if (!doc.value || !viewData.value) {
        ElMessage.warning(t('msg.noExportJson'))
        return
      }
      const blob = exportViewJson(doc.value, viewData.value, fileName.value)
      const base = (fileName.value || 'model.nir').replace(/\.(nir|json)$/i, '')
      const link = document.createElement('a')
      link.download = `${base}_view.json`
      link.href = URL.createObjectURL(blob)
      link.click()
      URL.revokeObjectURL(link.href)
      ElMessage.success(t('msg.exportedJson', { name: `${base}_view.json` }))
    }

    const showAbout = () => {
      aboutDialogVisible.value = true
    }

    const showHelp = () => {
      helpDialogVisible.value = true
    }

    return {
      networkCanvasRef,
      mode,
      dataViewRef,
      dataLabelState,
      handleDataLabelState,
      openFileAuto,
      handleExportData,
      aboutDialogVisible,
      helpDialogVisible,
      newNodeDialogVisible,
      pruneDialog,
      doc,
      viewData,
      validation,
      changedNames,
      selectedNode,
      selectedIds,
      sidebarVisible,
      connectMode,
      loadSeq,
      hasModel,
      modified,
      canUndo,
      canRedo,
      undoLabel,
      redoLabel,
      validationText,
      issueWhere,
      statusCounts,
      issueNodeNames,
      issueEdgeKeys,
      // B5 补：这三个"当前层"映射 computed 一直没进 return 清单（B2 notes 记录的
      // 预存问题），模板里取到的是 undefined、画布的脏标记/问题标红走 props 默认值；
      // 补上后编辑器画布的已修改/校验问题高亮恢复设计行为。
      changedNamesLocal,
      issueNodeNamesLocal,
      issueEdgeKeysLocal,
      selectedNodeIssues,
      viewPath,
      viewKey,
      navigateTo,
      elLocale,
      handleNodeSelect,
      handleNodeDeselect,
      handleSelectionChange,
      handleFileDrop,
      handleCanvasAction,
      handleCreateNode,
      onPruneConfirm,
      toggleConnectMode,
      handleExport,
      handleExportJson,
      undo,
      redo,
      showAbout,
      showHelp,
      t
    }
  }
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

.main-view {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background-color: var(--sv-bg-canvas);
  width: 100%;
  height: 100%;
}

/* 顶部浮层容器:状态条/问题清单/面包屑按列排布,居中且限宽——
 * 限宽算入左上角菜单按钮(约 68px)的安全距离,任何窗口宽度都不重叠不截断。
 * 内容多时条内换行、容器内加行,高度自然增长。 */
.top-overlay {
  position: fixed;
  top: 16px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 1400;
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 8px;
  max-width: min(960px, calc(100vw - 200px));
}

.status-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: center;
  gap: 6px 16px;
  background: var(--sv-bg-panel);
  border: 1px solid var(--sv-border-strong);
  border-radius: var(--sv-radius);
  padding: 8px 16px;
  font-size: 14px;
  color: var(--sv-text-regular);
  /* ComfyUI floating-panel 质感:顶缘 1px 高光 + 面板投影 */
  box-shadow: var(--sv-inset-highlight), var(--sv-shadow-panel);
  min-width: 0;
}

.status-bar > span {
  white-space: nowrap;
}

/* 中英文提示较长:窄屏下收进无障碍折衷——直接隐藏(快捷键与右键能力仍在),
 * >=1380px 恢复显示,保证单行放得下、与校验文字不挤压 */
@media (max-width: 1379px) {
  .status-hint {
    display: none;
  }
}

.status-clean {
  color: var(--sv-success-bright);
}

.status-modified {
  color: var(--sv-warning-bright);
  font-weight: 600;
}

.status-ok {
  color: var(--sv-success-bright);
}

.status-bad {
  color: var(--sv-danger);
  font-weight: 600;
}

.status-hint {
  color: var(--sv-text-secondary);
  font-size: 14px;
}

/* 校验问题清单:top-overlay 容器内第二行,与状态条同宽,每条给定位标签 + 原因 */
.issue-list {
  max-height: 34vh;
  overflow-y: auto;
  background: var(--sv-bg-panel);
  border: 1px solid var(--sv-node-border-issue);
  border-radius: var(--sv-radius);
  padding: 10px 14px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  box-shadow: var(--sv-shadow-panel);
  min-width: 0;
}

.issue-entry {
  display: flex;
  align-items: baseline;
  gap: 10px;
  font-size: 14px;
  line-height: 1.5;
}

.issue-where {
  flex: none;
  color: var(--sv-danger);
  font-weight: 600;
  font-family: var(--sv-font-mono);
  font-size: 14px;
}

.issue-msg {
  color: var(--sv-text-regular);
  word-break: break-all;
  min-width: 0;
}
</style>
