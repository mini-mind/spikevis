<template>
  <!-- el-config-provider:Element Plus 内置文案的 locale 跟随界面语言切换 -->
  <el-config-provider :locale="elLocale">
    <div id="app">
      <!-- 顶栏：左区 = 品牌按钮（回主页，汉堡菜单已删）；
           右区 = route 工具区（ROUTE_TOOLBARS 查表，开头挂"由 ONNX 转换"来源徽标）
           + 打开/语言/文档（常驻）。
           undo/redo 不进顶栏：三线撤销重做走全局快捷键（keydown 按 route 分派）。 -->
      <AppTopBar
        ref="topBarRef"
        :route="route"
        :has-doc="!!doc"
        :has-data-file="!!currentLabelState.hasFile"
        :connect-mode="connectMode"
        :onnx-source="sourceOnnx"
        @open-file="openFileAuto"
        @switch-route="route = $event"
        @show-docs="showDocs"
        @new-node="openNewNodeDialog(null)"
        @toggle-connect="toggleConnectMode"
        @export-nir="handleExport"
        @export-data="handleExportData"
      />

      <!-- 主内容区：顶栏 fixed 不占文档流，内容整体让位（top: 48px）——
           数据页壳（absolute inset:0）与编辑器树都以本容器为定位父级，不被顶栏遮挡 -->
      <div class="app-main">
      <!-- 数据线页壳（route -> 组件走 App.vue 的 ROUTE_CONFIGS 映射表；KeepAlive 保活，
           切走不丢会话；request-open：空态"打开文件…"按钮选中的原始 File 交 App 统一路由；
           其余监听按各线配置的 viewListeners 挂载）。
           :key="route" 必须显式给：动态组件挂在 v-if 分支上时编译器会自动塞 key:0，
           所有线的 vnode 都拿到同一个 key，KeepAlive 缓存键撞车（cache key 回退组件
           对象的前提是 vnode.key == null），切换时命中别线缓存 → activate 内跨类型
           patch → "parentComponent.ctx.deactivate is not a function"。显式按 route
           取键后每线一个缓存槽。 -->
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

      <!-- 编辑器树（route='editor'；配置表里 view 为空的线显示这段内嵌树——编辑器
           刻意不抽页壳组件，原因见下）：B5 双树保活收尾（B2 偏离 1）。
           原先 v-if 每次互切都卸载重建整棵编辑器树；改为 v-show 常驻保活后，
           画布视口（缩放/平移）与组件内部状态在切模式期间原地保留，文档状态
           （doc/viewData/validation 等）本就在 App 层 refs，切换天然不丢。
           等效保活的取舍：design-UX §4.1 倾向 KeepAlive，但编辑器树是 App.vue
           模板的多根片段（浮层+画布+侧栏+对话框共用大量 App 层状态），抽成单组件
           再挂 KeepAlive 需要穿几十个 props/事件，风险远大于收益；v-show 同样
           不卸载组件（DOM 常驻、仅 display 切换），保活语义等价。两棵树同时常驻
           DOM 的内存代价与 KeepAlive 缓存方案相同。 -->
      <div v-show="!activeView" class="editor-tree">
      <!-- 顶部浮层:校验问题清单 / 子图面包屑统一收进一个居中限宽容器,
           内部按行排列,任何窗口宽度下都互不重叠。原顶部状态条（一致/已修改、校验结论、
           节点边数、快捷键提示）按用户裁定整块删除——打开文件后的常驻通知没有价值,
           来源标注迁到顶栏编辑器工具区的徽标 -->
      <div class="top-overlay">
        <!-- Ctrl+F 节点搜索条：输入实时高亮名字含关键词的节点，Enter 选中首个
             匹配并居中；Esc 关闭。输入框内自处理键位（全局守卫对聚焦的 input 不触发） -->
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

        <!-- 校验未过时的具体问题清单(浮层第一行,一眼看到每个原因;actionable 明细,
             与状态条不同,保留) -->
        <div v-if="hasModel && validation && !validation.ok" class="issue-list">
          <div v-for="(issue, i) in validation.issues" :key="i" class="issue-entry">
            <span class="issue-where">{{ issueWhere(issue) }}</span>
            <span class="issue-msg">{{ tv(issue) }}</span>
          </div>
        </div>

        <!-- 子图导航条:进入子图后显示层级面包屑与返回按钮(问题清单下方的第二行) -->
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

      <!-- ONNX 导入对话框：选项 + 支持范围 + 转换失败内联展示；
           确认后 convertOnnxToNir -> handleFileDrop 进编辑器管线（与 .nir 同路径） -->
      <OnnxImportDialog
        :visible="onnxDialogVisible"
        :file-name="onnxPending ? onnxPending.fileName : ''"
        :error="onnxError"
        @close="onOnnxDialogClose"
        @confirm="onOnnxImportConfirm"
      />

      <!-- 文档弹窗 DocsDialog 的"关于与许可"标签承载关于页内容（原关于弹窗挂在编辑器树内,
           AboutDialog 随组件删除而消失——v-show 隐藏浮层的预存 bug 一并消灭） -->
      </div>
      </div>

      <!-- 文档弹窗：六标签（快速上手 / EEG / NWB / NIR 编辑器 / ONNX 导入 / 关于与许可）；
           挂 App.vue 顶层（editor-tree 外），打开时默认激活 App 按当前 route 算好的标签 -->
      <DocsDialog
        :visible="docsVisible"
        :default-tab="docsDefaultTab"
        @close="docsVisible = false"
      />
    </div>
  </el-config-provider>
</template>

<script>
import { ref, reactive, computed, nextTick, onMounted, onUnmounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import enLocale from 'element-plus/es/locale/lang/en'
import { Search } from 'lucide-vue-next'
import NetworkCanvas from './components/NetworkCanvas.vue'
import ModelSidebar from './components/ModelSidebar.vue'
import AppTopBar from './components/AppTopBar.vue'
import DocsDialog from './components/DocsDialog.vue'
import NewNodeDialog from './components/NewNodeDialog.vue'
import PruneDialog from './components/PruneDialog.vue'
import OnnxImportDialog from './components/OnnxImportDialog.vue'
import SubgraphBar from './components/SubgraphBar.vue'
import NwbView from './components/nwb/NwbView.vue'
import EegView from './components/eeg/EegView.vue'
import HomeView from './components/home/HomeView.vue'
import { createHistory, suggestGroupName, suggestNodeName, graphAt } from './core/nir/index.js'
import { applyEditAction } from './io/editorActions.js'
import { exportNirDocument, buildViewDataAt, clampViewPath, openNirFile, computeTypes, buildViewData } from './io/nirIO.js'
import { onnxErrorLines } from './io/onnxImport.js'
import { parseOnnxModel, convertOnnxToNir } from './core/onnx/index.js'
import { ROUTE_HOME, ROUTE_EDITOR, ROUTE_NWB, ROUTE_EDF, ROUTE_SNIFF, resolveTarget } from './io/fileRouter.js'
import { GLOBAL_KEYS, ROUTE_KEYS, REPEATABLE_ACTIONS, keyComboCandidates } from './io/keymaps.js'
import { sniffFileHdf5 } from './core/nwb/sniff.js'
import { validateDocument, changedNodeNames, changedNamesAt } from './core/nir/validate.js'
import { t, tv, tvError, tLabel, locale } from './i18n/index.js'

// 复制节点 -> 新建节点载荷的反推表：通道类节点从哪个字段读通道数
// （shapePayloadOf 用；Linear/Affine/Conv 从 weight 维度反推，池化从 kernel_size 反推）
const CHANNEL_SHAPE_FIELD = {
  LIF: 'tau', LI: 'tau', IF: 'r', I: 'r',
  CubaLIF: 'tau_syn', CubaLI: 'tau_syn',
  Scale: 'scale', Threshold: 'threshold', Delay: 'delay',
}

/**
 * 核心层节点记录 -> 新建节点动作的形状载荷（编辑器复制/粘贴用）。
 * 返回 { shape } / { inSize, outSize } / { kernel } / {} （Flatten）或
 * null（NIRGraph 等不可经新建管线复制的类型——粘贴会跳过）。
 * 权重/参数数据不随复制走：粘贴出的节点用新建管线的缺省参数（与新建节点对话框同口径）。
 */
function shapePayloadOf(rec) {
  const type = rec.type
  const fieldDims = (key) => {
    const f = rec.fields ? rec.fields[key] : null
    return f && Array.isArray(f.shape) ? f.shape.map(Number) : null
  }
  const fieldNums = (key) => {
    const f = rec.fields ? rec.fields[key] : null
    return f && f.data ? Array.from(f.data, (x) => Number(x)) : null
  }
  if (type === 'Input' || type === 'Output') {
    const dims = fieldNums('shape')
    return dims && dims.length > 0 && dims.every((n) => Number.isInteger(n) && n > 0) ? { shape: dims } : null
  }
  if (type in CHANNEL_SHAPE_FIELD) {
    const dims = fieldDims(CHANNEL_SHAPE_FIELD[type])
    return dims && dims[0] > 0 ? { shape: [dims[0]] } : null
  }
  if (type === 'Linear' || type === 'Affine') {
    const dims = fieldDims('weight')
    return dims && dims.length >= 2 ? { inSize: dims[1], outSize: dims[0] } : null
  }
  if (type === 'Conv1d') {
    const dims = fieldDims('weight')
    return dims && dims.length >= 3 ? { inSize: dims[1], outSize: dims[0], kernel: dims[2] } : null
  }
  if (type === 'Conv2d') {
    const dims = fieldDims('weight')
    return dims && dims.length >= 4 ? { inSize: dims[1], outSize: dims[0], kernel: dims[3] } : null
  }
  if (type === 'SumPool2d' || type === 'AvgPool2d') {
    const ks = fieldNums('kernel_size')
    const k = ks && ks[0] > 0 ? ks[0] : 2
    return { kernel: k }
  }
  if (type === 'Flatten') return {}
  return null
}

export default {
  name: 'App',
  components: {
    NetworkCanvas,
    ModelSidebar,
    AppTopBar,
    DocsDialog,
    NewNodeDialog,
    PruneDialog,
    OnnxImportDialog,
    SubgraphBar,
    NwbView,
    EegView,
    HomeView
  },
  setup() {
    const networkCanvasRef = ref(null)
    // 顶栏实例引用：Ctrl+O 经它触发顶栏隐藏 input 的文件选择（openFileFromTopBar）
    const topBarRef = ref(null)

    // ---- 顶层 route（design-UX §1.4 双模式互切、不引路由；route 泛化轮改名）----
    // 取值 = fileRouter.js 的 route 常量：'home'（主页，Q3 起冷启动落这里）|
    // 'editor'（NIR 编辑器）| 'nwb'（NWB 数据打标）| 'edf'（EEG 波形）；
    // 每线的页壳/历史/快捷键/装载差异全部收在下方 ROUTE_CONFIGS。
    const route = ref(ROUTE_HOME)
    // 当前数据线页壳实例（route 泛化轮由 dataViewRef 改名：哪条线在前景就是哪条线的
    // 页壳；openFile / exportLabels 等统一入口方法经此转发，见下方 ROUTE_CONFIGS 注释）
    const activeViewRef = ref(null)
    // 数据线 label-state 分槽：每条数据线一个槽（route -> 状态）。
    // 两条线共用一个槽时，切视图瞬间菜单读数会短暂显示别线的撤销状态；分槽后
    // 菜单按当前 route 只读本线槽，页壳又在 onActivated 时重发一次当前状态
    // （NwbView/EegView），切回视图读数立即正确。
    const EMPTY_LABEL_STATE = { canUndo: false, canRedo: false, undoLabel: '', redoLabel: '', hasFile: false }
    const dataLabelStates = reactive({
      [ROUTE_NWB]: { ...EMPTY_LABEL_STATE },
      [ROUTE_EDF]: { ...EMPTY_LABEL_STATE },
    })
    const makeLabelStateHandler = (r) => (state) => {
      dataLabelStates[r] = { ...EMPTY_LABEL_STATE, ...state }
    }
    const handleNwbLabelState = makeLabelStateHandler(ROUTE_NWB)
    const handleEegLabelState = makeLabelStateHandler(ROUTE_EDF)
    // 菜单"导出打标结果 / 导出标注"可用态读当前 route 的槽（编辑器线不消费该 prop）
    const currentLabelState = computed(() => dataLabelStates[route.value] || EMPTY_LABEL_STATE)
    // 菜单"导出打标结果 / 导出标注"：交给当前数据线页壳（确认框、组装、下载都在页壳内）。
    // 能力探测分派（不按 route 硬编码分支）：NwbView.exportLabels（phy zip）与
    // EegView.exportEvents（标注 TSV）二选一，谁在前景谁接住。
    const handleExportData = () => {
      const dv = activeViewRef.value
      if (!dv) return
      if (typeof dv.exportLabels === 'function') {
        dv.exportLabels()
      } else if (typeof dv.exportEvents === 'function') {
        dv.exportEvents()
      }
    }

    // 文档弹窗：docsVisible 控制开关，
    // docsDefaultTab 记打开时默认激活的标签（按当时的 route 从映射表算，editor->NIR、
    // nwb->NWB、edf->EEG、home->快速上手）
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
    const newNodeDialogVisible = ref(false)
    // 通道剪枝对话框:{ visible, name }
    const pruneDialog = ref({ visible: false, name: '' })
    // ONNX 导入：pending = { graph, fileName }（parseOnnxModel 成功后挂起，
    // 用户在对话框确认才转换）；error = 转换失败对象（对话框内联展示）；sourceOnnx =
    // 顶栏编辑器工具区"由 ONNX 转换"来源徽标
    const onnxPending = ref(null)
    const onnxDialogVisible = ref(false)
    const onnxError = ref(null)
    const sourceOnnx = ref(false)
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
    const canUndo = computed(() => !!doc.value && history.canUndo())
    const canRedo = computed(() => !!doc.value && history.canRedo())
    // 历史栈标签是结构化对象 { label, code, params }：提示用它按当前语言显示
    const undoLabel = computed(() => history.lastLabel())
    const redoLabel = computed(() => history.nextRedoLabel())

    // 问题清单里的定位标签:边 / 节点 / 整体
    const issueWhere = (issue) => {
      if (issue.edge) return t('issue.whereEdge', { src: issue.edge[0], dst: issue.edge[1] })
      if (issue.path) return t('issue.whereNode', { node: issue.path })
      return t('issue.whereModel')
    }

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

    // ---- 各 route 的撤销/重做适配（route 泛化轮：每线差异收进 ROUTE_CONFIGS 的
    //      history 条目，undo/redo 本体只做查表分派）----
    // 编辑器线：文档历史（无可撤销时提示；撤销后按历史回放视图）
    const undoDoc = () => {
      const prev = history.undo()
      if (!prev) {
        ElMessage.info(t('msg.noUndo'))
        return
      }
      refreshView(history.current)
      ElMessage.success(t('msg.undone', { label: tLabel(history.nextRedoLabel()) }))
    }
    const redoDoc = () => {
      const next = history.redo()
      if (!next) {
        ElMessage.info(t('msg.noRedo'))
        return
      }
      refreshView(history.current)
      ElMessage.success(t('msg.redone', { label: tLabel(history.lastLabel()) }))
    }
    // NWB 线：打标历史（labelStore），动作转交页壳暴露的 undoLabelAction/redoLabelAction
    const undoNwbView = () => {
      if (activeViewRef.value) activeViewRef.value.undoLabelAction()
    }
    const redoNwbView = () => {
      if (activeViewRef.value) activeViewRef.value.redoLabelAction()
    }
    // EDF 线：标注历史（eventStore），动作转交页壳暴露的 undoEventAction/redoEventAction
    const undoEegView = () => {
      if (activeViewRef.value) activeViewRef.value.undoEventAction()
    }
    const redoEegView = () => {
      if (activeViewRef.value) activeViewRef.value.redoEventAction()
    }

    // 批量删除当前层选中的节点:走 dispatch 的预警确认流程(一次确认、一条历史)
    const removeSelectedNodes = async () => {
      const names = [...selectedIds.value]
      if (!doc.value || names.length === 0) return
      await dispatch({ kind: 'removeNodes', path: [...viewPath.value], names })
    }

    // ---- 全局快捷键统一分派：键位与语义 id 的单一事实源在
    //      src/io/keymaps.js（KEY_GROUPS/ROUTE_KEYS/GLOBAL_KEYS），这里只做守卫 +
    //      组合键查表（全局优先、再查当前 route）+ 按语义 id 分派到既有函数。----
    // 守卫顺序：IME 合成期 -> 输入控件聚焦 -> Element Plus 弹窗打开
    // （整段让位：Esc 关弹窗由弹窗自己处理，其余键不抢弹窗内焦点）。接管的组合键
    // 一律 preventDefault（Ctrl+S 不弹浏览器保存、Ctrl+F 不弹查找、Ctrl+D 不弹书签）。
    const isDialogOpen = () => {
      if (typeof document === 'undefined') return false
      const overlays = document.querySelectorAll('.el-overlay')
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

    // 分派小工具：编辑器画布方法 / 当前数据线页壳方法（不存在时静默跳过）
    const canvasMethod = (name, ...args) => {
      const c = networkCanvasRef.value
      if (c && typeof c[name] === 'function') return c[name](...args)
      return undefined
    }
    const viewMethod = (name, ...args) => {
      const dv = activeViewRef.value
      if (dv && typeof dv[name] === 'function') return dv[name](...args)
      return undefined
    }

    // 文档弹窗（? 键入口）：固定定位到"快速上手"标签（快捷键总表所在）
    const openDocsQuick = () => {
      docsDefaultTab.value = 'quick'
      docsVisible.value = true
    }

    // Ctrl+O：触发顶栏隐藏 input 的文件选择（与顶栏"打开文件…"同一管线）
    const openFileFromTopBar = () => {
      if (topBarRef.value && typeof topBarRef.value.openFileBrowser === 'function') {
        topBarRef.value.openFileBrowser()
      }
    }

    // Ctrl+S：当前视图导出——editor 导出 .nir；nwb/edf 导出打标/标注结果；home 无动作
    const exportCurrentView = () => {
      const cfg = routeConfig.value
      if (cfg && typeof cfg.exportCurrent === 'function') cfg.exportCurrent()
    }

    // Esc 分层：弹窗打开时上面整段让位（弹窗自己关）；否则恢复 route 内 Esc 语义——
    // 编辑器：先退连线模式，再关右键菜单；数据线/主页无既有 Esc 语义。
    const escapeRoute = () => {
      if (route.value !== ROUTE_EDITOR) return
      if (connectMode.value) {
        connectMode.value = false
        return
      }
      canvasMethod('closeContextMenu')
    }

    // 语义 id -> 动作（分派表；id 全集见 keymaps.js 的 ACTION_IDS，测试锁定）
    const runAction = (actionId) => {
      switch (actionId) {
        // 全局
        case 'global.docs': openDocsQuick(); break
        case 'global.openFile': openFileFromTopBar(); break
        case 'global.export': exportCurrentView(); break
        case 'global.escape': escapeRoute(); break
        // 撤销/重做（三线通用；home 线没有 history，undo/redo 兜底不动）
        case 'history.undo': undo(); break
        case 'history.redo': redo(); break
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
    }

    // ---- 编辑器快捷键的文档级动作（内部剪贴板 / Enter 编辑 / 就地新建）----
    // 复制当前层选中的节点 + 选中节点之间的内部边（子图节点跳过——新建节点管线
    // 造不出子图）；形状参数按核心层字段反推（与新建节点对话框同口径），权重数据
    // 不随复制走；粘贴落在当前所在层，位置整组 +24px 错开防重叠。
    const editorClipboard = ref(null)
    /** 复制当前选中；返回是否真的捕获到了内容（Ctrl+D 依此决定要不要粘贴） */
    const copySelectedNodes = () => {
      if (!doc.value) return false
      const names = [...selectedIds.value]
      let graph
      try {
        graph = graphAt(doc.value, viewPath.value)
      } catch (e) {
        return false
      }
      const positions = names.length > 0 ? canvasMethod('getPositionsOf', names) : null
      const nodesClip = []
      for (const name of names) {
        const rec = graph.children ? graph.children[name] : null
        if (!rec) continue
        const payload = shapePayloadOf(rec)
        if (payload === null) continue
        nodesClip.push({ name, type: rec.type, payload, pos: positions ? positions[name] || null : null })
      }
      if (nodesClip.length === 0) {
        ElMessage.info(t('canvas.copyNothing'))
        return false
      }
      const nameSet = new Set(nodesClip.map((n) => n.name))
      const pairs = graph.edgePairs || []
      const edgesClip = pairs.filter(([a, b]) => nameSet.has(a) && nameSet.has(b)).map(([a, b]) => [a, b])
      editorClipboard.value = { nodes: nodesClip, edges: edgesClip, pasteCount: 0 }
      ElMessage.success(t('canvas.copied', { n: nodesClip.length }))
      return true
    }
    const pasteNodes = () => {
      const clip = editorClipboard.value
      if (!clip) {
        ElMessage.info(t('canvas.pasteEmpty'))
        return
      }
      if (!doc.value) {
        ElMessage.warning(t('msg.loadFirst'))
        return
      }
      let graph
      try {
        graph = graphAt(doc.value, viewPath.value)
      } catch (e) {
        return
      }
      const taken = new Set(Object.keys(graph.children || {}))
      const nameMap = {}
      clip.pasteCount += 1 // 第 n 次粘贴偏移 24n px：多次粘贴互相错开
      const offset = 24 * clip.pasteCount
      const actions = []
      for (const node of clip.nodes) {
        const base = node.type === 'Input' ? 'input' : node.type === 'Output' ? 'output' : node.type.toLowerCase()
        let candidate = base
        let i = 1
        while (taken.has(candidate)) candidate = `${base}_${i++}`
        taken.add(candidate)
        nameMap[node.name] = candidate
        if (node.pos && networkCanvasRef.value) {
          networkCanvasRef.value.stagePosition(candidate, node.pos.x + offset, node.pos.y + offset)
        }
        actions.push({ kind: 'addNode', path: [...viewPath.value], type: node.type, name: candidate, ...node.payload })
      }
      for (const [a, b] of clip.edges) {
        actions.push({ kind: 'connect', path: [...viewPath.value], src: nameMap[a], dst: nameMap[b] })
      }
      if (actions.length === 0) return
      let d = doc.value
      let last = null
      try {
        for (const action of actions) {
          last = applyEditAction(d, action)
          d = last.doc
        }
      } catch (error) {
        ElMessage.error(tvError(error))
        return
      }
      // 粘贴整组合并为一条历史：一次 Ctrl+Z 回滚整组粘贴
      const count = clip.nodes.length
      history.commit(d, { label: `粘贴 ${count} 个节点`, code: 'act.pasteNodes', params: { n: count } })
      refreshView(d)
      ElMessage.success(t('msg.done', { label: t('act.pasteNodes', { n: count }) }))
    }
    const duplicateSelectedNodes = () => {
      // 没有选中时不粘贴旧剪贴板（复制失败直接返回）
      if (!copySelectedNodes()) return
      pasteNodes()
    }
    // Enter：编辑选中节点（打开/聚焦侧栏；多选取首个）
    const editSelectedNode = () => {
      if (!viewData.value || selectedIds.value.length === 0) return
      const node = viewData.value.nodes[selectedIds.value[0]] || null
      if (!node) return
      selectedNode.value = node
      sidebarVisible.value = true
    }
    // 就地新建节点：双击空白画布传点击处画布坐标，节点落该坐标（N 键/顶栏按钮 = 自动摆放）
    const pendingNodePos = ref(null)
    const openNewNodeDialog = (pos) => {
      pendingNodePos.value = pos
      newNodeDialogVisible.value = true
    }
    // ---- Ctrl+F 节点搜索条（top-overlay 轻量浮层）：输入实时高亮匹配节点，
    //      Enter 选中首个匹配并居中；Esc 在输入框内自处理关闭（全局守卫不触发）----
    const nodeSearchVisible = ref(false)
    const nodeSearchQuery = ref('')
    const nodeSearchMatches = ref([])
    const nodeSearchInputRef = ref(null)
    const openNodeSearch = () => {
      if (!hasModel.value) return
      nodeSearchVisible.value = true
      nextTick(() => {
        if (nodeSearchInputRef.value) nodeSearchInputRef.value.focus()
      })
    }
    const onSearchInput = () => {
      const canvas = networkCanvasRef.value
      if (!canvas) return
      nodeSearchMatches.value = canvas.searchNodes(nodeSearchQuery.value)
      canvas.highlightNodes(nodeSearchMatches.value)
    }
    const onSearchEnter = () => {
      if (nodeSearchMatches.value.length === 0) return
      canvasMethod('focusNode', nodeSearchMatches.value[0])
      closeNodeSearch()
    }
    const closeNodeSearch = () => {
      nodeSearchVisible.value = false
      nodeSearchQuery.value = ''
      nodeSearchMatches.value = []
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
          openNewNodeDialog(null)
          break
        case 'request-add-node-at':
          // 双击画布空白：就地新建，节点落点击处（画布坐标）
          openNewNodeDialog({ x: Number(action.x) || 0, y: Number(action.y) || 0 })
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
      // 双击空白新建：把点击处画布坐标预写进画布位置存储（差量更新时 pickPositions
      // 优先取会话位置，新节点就落在点击处）
      if (pendingNodePos.value && networkCanvasRef.value) {
        networkCanvasRef.value.stagePosition(withName.name, pendingNodePos.value.x, pendingNodePos.value.y)
      }
      pendingNodePos.value = null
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
    // 自动识别轮起改为 openEditorFile 装载成功后直接调用,行为不变)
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
      pendingNodePos.value = null
      closeNodeSearch() // 换了文件:搜索条连同高亮一并收起
      history.reset(data.doc || null)
      refreshView(data.doc || null)
      const s = data.view.summary
      const typeNote = data.typeCheckOk === false
        ? t('msg.loadNoteBad', { reason: data.typeCheckError || '-' })
        : ''
      ElMessage.success(t('msg.loaded', { name: fileName.value, nodes: s.nodeCount, edges: s.edgeCount, note: typeNote }))
    }

    // ---- 各 route 的文件装载适配（route 泛化轮：每线的装载路径收进 ROUTE_CONFIGS
    //      的 openFile 条目，openFileAuto 只做路由裁决 + 查表分派，不重写加载器）----
    // 编辑器线：.onnx 走导入对话框（parse -> 选项 -> convert），其余（.nir 与嗅探
    // 判来的）按 NIR 读入。json 扩展名
    // 不在 fileRouter 定向路由表里，拖入后走嗅探兜底 -> 非 HDF5 进本线按 NIR 试读，
    // 读不开统一报"无法识别的文件类型"，不再进编辑器。
    const openEditorFile = async (file, { bySniff } = {}) => {
      route.value = ROUTE_EDITOR
      if (file.name.toLowerCase().endsWith('.onnx') && !bySniff) {
        return openOnnxFile(file)
      }
      sourceOnnx.value = false // 载入 .nir：清除"由 ONNX 转换"来源徽标
      try {
        const data = await openNirFile(file)
        handleFileDrop({ file, data })
      } catch (error) {
        console.error('文件解析失败:', error)
        // 本线入口直接选中的 .nir 沿用原有"解析失败"文案；嗅探路由来的
        // （NWB 试过不行/不是 HDF5，NIR 也读不开）报"无法识别的文件类型"
        ElMessage.error(bySniff ? t('msg.unrecognizedFile') : (error.message || t('msg.parseFailed')))
      }
    }

    // ---- ONNX 导入：parse -> 对话框 -> convert -> 编辑器管线 ----
    // 解析阶段失败（not-onnx/bad-proto 等）弹结构化错误框；转换阶段失败
    // （unsupported-ops 等）留在对话框内联展示，用户可改选项重试或取消（取消不载入）。
    const openOnnxFile = async (file) => {
      try {
        const bytes = new Uint8Array(await file.arrayBuffer())
        const { graph } = parseOnnxModel(bytes)
        onnxPending.value = { graph, fileName: file.name }
        onnxError.value = null
        onnxDialogVisible.value = true
      } catch (e) {
        console.error('ONNX 解析失败:', e)
        const { title, lines } = onnxErrorLines(e)
        ElMessageBox.alert(lines.join('；'), title, { type: 'error', confirmButtonText: t('common.ok') })
      }
    }
    const onOnnxImportConfirm = async (opts) => {
      const pending = onnxPending.value
      if (!pending) return
      try {
        const doc = convertOnnxToNir(pending.graph, opts)
        const { types, ok, error } = computeTypes(doc)
        const view = buildViewData(doc, types)
        onnxError.value = null
        onnxDialogVisible.value = false
        // 进编辑器既有管线（与 .nir 同路径）：handleFileDrop 负责装载 + 成功提示
        handleFileDrop({ file: null, data: { doc, view, types, typeCheckOk: ok, typeCheckError: error, fileName: pending.fileName } })
        sourceOnnx.value = true // 顶栏来源徽标点亮
      } catch (e) {
        console.error('ONNX 转换失败:', e)
        onnxError.value = e instanceof Error ? e : new Error(String(e)) // 对话框内联展示，保持打开
      }
    }
    const onOnnxDialogClose = () => {
      // 取消 = 不载入：清挂起的图与错误展示
      onnxDialogVisible.value = false
      onnxPending.value = null
      onnxError.value = null
    }
    // NWB 线：先切 route（KeepAlive 里挂载页壳要等一拍才有 ref），再交页壳 openFile
    // （守卫/打点/报错都在 NwbView.openFile 既有路径）
    const openNwbFile = async (file) => {
      route.value = ROUTE_NWB
      await nextTick()
      const dv = activeViewRef.value
      if (!dv || typeof dv.openFile !== 'function') {
        ElMessage.error(t('msg.parseFailed'))
        return
      }
      await dv.openFile(file)
    }
    // EDF 线：同款两步（切 route -> 页壳 openFile；守卫/打点/报错都在 EegView.openFile）
    const openEdfFile = async (file) => {
      route.value = ROUTE_EDF
      await nextTick()
      const dv = activeViewRef.value
      if (!dv || typeof dv.openFile !== 'function') {
        ElMessage.error(t('msg.parseFailed'))
        return
      }
      await dv.openFile(file)
    }

    // ---- route -> 配置 映射表（route 泛化轮核心）----
    // 新增一条数据线只动三处：
    //   1) src/io/fileRouter.js 的 EXTENSION_ROUTES 加一行（嗅探类格式在 routeBySniff 加判定）；
    //   2) 新页壳组件（src/components/<线名>/；页壳统一契约：openFile(file) 打开本线
    //      文件、exportLabels() 导出；撤销/重做动作由下面各线 history 适配闭包指定）；
    //   3) 本表加一个条目，AppTopBar 的 ROUTE_TOOLBARS 与 DocsDialog 各加一个条目组；
    //      键位另在 src/io/keymaps.js 的 KEY_GROUPS 加该 route 的组合键组。
    // 不新增任何硬编码 route 分支。editor 线刻意不抽页壳组件（App.vue 模板内嵌片段，
    // 见模板 B5 注释），view 为空；undo/redo/快捷键/文件装载的每线差异全部收在本表。
    // home 线：只有页壳（HomeView），无历史/快捷键/装载——主页不接文件、不参与路由。
    // exportCurrent：Ctrl+S 的每线导出适配；home 线无动作（null）。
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
          undo: undoDoc,
          redo: redoDoc,
          state: () => ({
            canUndo: canUndo.value,
            canRedo: canRedo.value,
            undoLabel: undoLabel.value,
            redoLabel: redoLabel.value,
          }),
        },
        exportCurrent: () => handleExport(),
        openFile: openEditorFile,
      },
      [ROUTE_NWB]: {
        view: NwbView,
        // 页壳事件：label-state 上报打标撤销/重做/有无文件状态（写 NWB 线自己的槽）
        viewListeners: { 'label-state': handleNwbLabelState },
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
        exportCurrent: () => handleExportData(),
        openFile: openNwbFile,
      },
      // EDF 线：页壳事件与历史适配与 NWB 线同构（EegView 上报同一 label-state
      // 形状，写入 EDF 线自己的槽；读数来自 eventStore），键位在 keymaps.js 的 edf 组
      [ROUTE_EDF]: {
        view: EegView,
        viewListeners: { 'label-state': handleEegLabelState },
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
        exportCurrent: () => handleExportData(),
        openFile: openEdfFile,
      },
    }
    // 当前 route 的配置行（配置表没有的 route = 该线尚未接入，所有分派点不做动作）
    const routeConfig = computed(() => ROUTE_CONFIGS[route.value] || null)
    // 前景数据线页壳（view 非空的配置；编辑器线为 null -> 模板显示内嵌编辑器树）
    const activeView = computed(() => {
      const cfg = routeConfig.value
      if (!cfg || !cfg.view) return null
      return { component: cfg.view, listeners: cfg.viewListeners || {} }
    })
    // 撤销/重做：查表分派（每线实现见 ROUTE_CONFIGS.*.history；home 线没有 history，
    // 守卫为空不动——菜单入口删除后 undo/redo 只由快捷键触发，快捷键分派本身已按
    // route 查 keydown，这里再兜一层）
    const undo = () => {
      const cfg = routeConfig.value
      if (cfg && cfg.history) cfg.history.undo()
    }
    const redo = () => {
      const cfg = routeConfig.value
      if (cfg && cfg.history) cfg.history.redo()
    }

    // ---- 统一打开入口（自动识别轮；route 泛化轮：装载按 ROUTE_CONFIGS 查表）----
    // 任意入口（顶栏"打开文件…"、编辑器/数据视图的空态按钮、拖进任一视图）选中的
    // 原始 File 都到这里：先按类型路由决定目标 route，再查配置表走该线的装载路径
    // （每线实现见 ROUTE_CONFIGS.*.openFile）。路由规则是纯函数（src/io/fileRouter.js）：
    // .nwb->nwb；.nir->editor；.edf/.bdf/.rec->edf；.onnx->editor；.h5/.hdf5/未知扩展名
    // 先内容嗅探（src/core/nwb/sniff.js，worker 里 h5wasm 查 /units 或 /general 组），
    // 带 NWB 结构走 nwb，否则按 NIR 试 editor（.json 与其他未支持扩展名同样走嗅探
    // 兜底：非 HDF5 进 editor 试读失败后报"无法识别的文件类型"）。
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
        const cfg = ROUTE_CONFIGS[target]
        if (!cfg || typeof cfg.openFile !== 'function') {
          // 尚未接入的线（配置表还没有该 route 条目）：按"无法识别的文件类型"处理
          ElMessage.error(t('msg.unrecognizedFile'))
          return
        }
        await cfg.openFile(file, { bySniff })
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
        const base = (fileName.value || 'model.nir').replace(/\.nir$/i, '')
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

    return {
      networkCanvasRef,
      topBarRef,
      // 编辑器 Ctrl+F 搜索条与就地新建状态
      nodeSearchVisible,
      nodeSearchQuery,
      nodeSearchMatches,
      nodeSearchInputRef,
      onSearchInput,
      onSearchEnter,
      closeNodeSearch,
      Search,
      route,
      // route 分派产物：前景数据线页壳（含组件与监听）、页壳实例 ref
      activeView,
      activeViewRef,
      currentLabelState,
      openFileAuto,
      handleExportData,
      docsVisible,
      docsDefaultTab,
      showDocs,
      newNodeDialogVisible,
      pruneDialog,
      onnxPending,
      onnxDialogVisible,
      onnxError,
      sourceOnnx,
      onOnnxDialogClose,
      onOnnxImportConfirm,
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
      issueWhere,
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
      undo,
      redo,
      // tv 给问题清单模板用（缺了它校验未过时问题清单渲染会抛
      // "_ctx.tv is not a function"，清单整块显示不出来）
      tv,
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

/* 主内容区：顶栏 fixed 不占文档流，这里统一让出顶栏高度（48px）。
 * 数据页壳（.data-view/.eeg-view，absolute inset:0）与编辑器树的 .main-view
 * 都以本容器为定位父级，自然落在顶栏下方；home 页壳在本容器内随文档流滚动。 */
.app-main {
  position: absolute;
  top: 48px;
  left: 0;
  right: 0;
  bottom: 0;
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

/* 顶部浮层容器:问题清单/面包屑按列排布,居中且限宽——
 * fixed 定位不随 .app-main 让位,top 在顶栏(48px)之下再留 16px 间距;
 * 层级 1400 低于顶栏 1500,任何窗口宽度都不被顶栏遮挡。
 * 内容多时容器内加行,高度自然增长。 */
.top-overlay {
  position: fixed;
  top: 64px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 1400;
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 8px;
  max-width: min(960px, calc(100vw - 200px));
}

/* Ctrl+F 节点搜索条：top-overlay 内第一行的轻量浮层，输入即高亮 */
.node-search {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  background: var(--sv-bg-panel);
  border: 1px solid var(--sv-primary);
  border-radius: var(--sv-radius);
  box-shadow: var(--sv-shadow-panel);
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

/* 校验问题清单:top-overlay 容器内第一行(仅校验未过时出现),每条给定位标签 + 原因 */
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
