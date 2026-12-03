<template>
  <!-- 文档弹窗：六个标签：
       快速上手（通用说明 + 按线分组的快捷键总表）/ EEG / NWB / NIR 编辑器 / ONNX 导入 / 关于与许可。
       打开时默认激活 App 按当前 route 算好的 defaultTab。挂载在 App.vue 顶层（editor-tree 外）。
       快捷键总表直接渲染 keymaps.js 的 KEY_GROUPS（全局 + 三线分组全集），与实际分派同源。 -->
  <el-dialog
    v-model="dialogVisible"
    :title="t('docs.title')"
    width="680px"
    :before-close="handleClose"
  >
    <el-tabs v-model="activeTab" class="docs-tabs">
      <!-- ① 快速上手：三条工作流程走查（对应主页工具区的三个工具入口）/ 自动路由 / 隐私
           + 三线快捷键总表 -->
      <el-tab-pane name="quick" :label="t('docs.tabQuick')">
        <h4>{{ t('docs.flowsTitle') }}</h4>
        <div v-for="flow in flows" :key="flow.id" class="docs-flow">
          <div class="docs-flow-name">{{ t(flow.titleKey) }}</div>
          <ol>
            <li v-for="key in flow.stepKeys" :key="key">{{ t(key) }}</li>
          </ol>
        </div>
        <p class="docs-note">{{ t('docs.autoRoute') }}</p>
        <p class="docs-note privacy">{{ t('docs.privacy') }}</p>

        <h4>{{ t('docs.keysTitle') }}</h4>
        <!-- 快捷键总表（按线分组的全集）：直接渲染 src/io/keymaps.js 的
             KEY_GROUPS（键位的单一事实源），文案 key 走 ACTION_DESC_KEYS。
             展示键帽经 displayCombo 规范化，与实际分派查表同源，不手抄。 -->
        <div v-for="group in keyGroups" :key="group.id" class="keys-group">
          <div class="keys-group-title">{{ t(group.titleKey) }}</div>
          <table class="keys-table">
            <thead>
              <tr>
                <th>{{ t('docs.keysColKey') }}</th>
                <th>{{ t('docs.keysColAction') }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="entry in group.entries" :key="entry.combo">
                <td class="keys-key">{{ entry.keysLabel }}</td>
                <td>{{ t(entry.descKey) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </el-tab-pane>

      <!-- ② EEG：按工作流顺序的分步说明 + 尾注 -->
      <el-tab-pane name="eeg" :label="t('docs.tabEeg')">
        <h4>{{ t('docs.eegTitle') }}</h4>
        <ol>
          <li v-for="key in eegSteps" :key="key">{{ t(key) }}</li>
        </ol>
        <p v-for="key in eegNotes" :key="key" class="docs-note">{{ t(key) }}</p>
      </el-tab-pane>

      <!-- ③ NWB：按工作流顺序的分步说明 + 尾注 -->
      <el-tab-pane name="nwb" :label="t('docs.tabNwb')">
        <h4>{{ t('docs.nwbTitle') }}</h4>
        <ol>
          <li v-for="key in nwbSteps" :key="key">{{ t(key) }}</li>
        </ol>
        <p v-for="key in nwbNotes" :key="key" class="docs-note">{{ t(key) }}</p>
      </el-tab-pane>

      <!-- ④ NIR 编辑器：按工作流顺序的分步说明 + 尾注 -->
      <el-tab-pane name="nir" :label="t('docs.tabNir')">
        <h4>{{ t('docs.nirTitle') }}</h4>
        <ol>
          <li v-for="key in nirSteps" :key="key">{{ t(key) }}</li>
        </ol>
        <p v-for="key in nirNotes" :key="key" class="docs-note">{{ t(key) }}</p>
      </el-tab-pane>

      <!-- ⑤ ONNX 导入：打开 -> 对话框选项 -> 核对算子范围 -> 转换进编辑器
           + EEG 解码示例小节（桥 3：EEG 数据接脉冲网络主线的样例说明） -->
      <el-tab-pane name="onnx" :label="t('docs.tabOnnx')">
        <h4>{{ t('docs.onnxTitle') }}</h4>
        <ol>
          <li v-for="key in onnxSteps" :key="key">{{ t(key) }}</li>
        </ol>
        <h4>{{ t('docs.eegDecodeTitle') }}</h4>
        <ol>
          <li v-for="key in eegDecodeSteps" :key="key">{{ t(key) }}</li>
        </ol>
        <p class="docs-note">{{ t('docs.eegDecodeSemantics') }}</p>
      </el-tab-pane>

      <!-- ⑥ 仿真与后端：后端支持总表（backendMatrix.json 单一数据源）/
           本页仿真语义约定 / 刺激与探针 / 本机服务三步 / 后端现状与跨后端对比声明 -->
      <el-tab-pane name="sim" :label="t('docs.tabSim')">
        <h4>{{ t('docs.matrixTitle') }}</h4>
        <p class="docs-note">{{ t('docs.matrixIntro') }}</p>
        <div class="matrix-scroll">
          <table class="matrix-table">
            <thead>
              <tr>
                <th class="m-backend">{{ t('docs.matrixColBackend') }}</th>
                <th>{{ t('docs.matrixColInt') }}</th>
                <th>{{ t('docs.matrixColDisc') }}</th>
                <th v-for="nt in matrix.nodeTypes" :key="nt" class="m-node" :title="nt">
                  {{ nodeShort(nt) }}
                </th>
                <th class="m-notes">{{ t('docs.matrixColNotes') }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in matrix.backends" :key="row.name"
                  :class="{ 'm-row-off': !row.installed }">
                <td class="m-backend">{{ row.label }}</td>
                <td class="m-meta">{{ metaLabel('matrixInt', row.integration) }}</td>
                <td class="m-meta">{{ metaLabel('matrixDisc', row.discretization) }}</td>
                <td v-for="nt in matrix.nodeTypes" :key="nt" class="m-cell">
                  <span v-if="row.nodes[nt] === 'yes'" class="dot dot-yes"
                        :title="t('docs.matrixYes')"></span>
                  <span v-else-if="row.nodes[nt] === 'cond'" class="dot dot-cond"
                        :title="condTitle(row, nt)"></span>
                  <span v-else class="dot dot-no" :title="t('docs.matrixNo')"></span>
                </td>
                <td class="m-notes">
                  {{ notesText(row) }}{{ row.installed ? '' : '（' + t('docs.matrixNotInstalled') + '）' }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="docs-note matrix-legend">
          <span class="dot dot-yes"></span><span>{{ t('docs.matrixYes') }}</span>
          <span class="dot dot-cond"></span><span>{{ t('docs.matrixCond') }}</span>
          <span class="dot dot-no"></span><span>{{ t('docs.matrixNo') }}</span>
        </p>
        <h4>{{ t('docs.simSemanticsTitle') }}</h4>
        <ol>
          <li v-for="key in simSemantics" :key="key">{{ t(key) }}</li>
        </ol>
        <h4>{{ t('docs.simUsageTitle') }}</h4>
        <ol>
          <li v-for="key in simUsage" :key="key">{{ t(key) }}</li>
        </ol>
        <h4>{{ t('docs.simServerTitle') }}</h4>
        <ol>
          <li v-for="key in simServerSteps" :key="key">{{ t(key) }}</li>
        </ol>
        <p class="docs-note">{{ t('docs.simBackendStatus') }}</p>
        <p class="docs-note">{{ t('docs.simCompareNote') }}</p>
        <p class="docs-note privacy">{{ t('docs.simDisclaimer') }}</p>
      </el-tab-pane>

      <!-- ⑥ 关于与许可：品牌 / 版本 / 外链 / 功能清单 / 许可原文 -->
      <el-tab-pane name="about" :label="t('docs.tabAbout')">
        <div class="about-content">
          <div class="hero">
            <div class="logo-icon">
              <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                <path d="M 2 14 H 8 L 11.5 4 L 14 17 L 16.5 14 H 22" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
            </div>
            <div>
              <h2>Spike Vis</h2>
              <p class="subtitle">{{ t('about.subtitle') }}</p>
              <p class="version">{{ t('about.version') }}</p>
            </div>
          </div>
          <p class="tagline">{{ t('about.tagline') }}</p>

          <div class="links">
            <a href="https://github.com/neuromorphs/NIR" target="_blank" rel="noopener">{{ t('about.nirHome') }}</a>
            <a href="https://raw.githubusercontent.com/neuromorphs/NIR/refs/heads/main/nir/serialization.py" target="_blank" rel="noopener">{{ t('about.nirSpec') }}</a>
          </div>

          <el-collapse class="details">
            <el-collapse-item :title="t('about.details')">
              <ul class="feature-list">
                <li>{{ t('about.featureFiles') }}</li>
                <li>{{ t('about.featureGraph') }}</li>
                <li>{{ t('about.featureParams') }}</li>
                <li>{{ t('about.featureExport') }}</li>
              </ul>
              <div class="node-types">
                <div v-for="cat in categories" :key="cat.key" class="node-category">
                  <h4>{{ t(cat.labelKey) }}</h4>
                  <span>{{ cat.types }}</span>
                </div>
              </div>
            </el-collapse-item>
            <!-- 致谢与许可：h5wasm 的 NIST 声明（保留完整声明+注明来源，未修改）
                 与内嵌 HDF5 库的版权声明。法律文本原文保留英文，不翻译；标题与说明中英双语 -->
            <el-collapse-item :title="t('about.licenses')">
              <p class="license-intro">{{ t('about.licenseIntro') }}</p>
              <p class="license-source">{{ t('about.licenseSource', { version: h5wasmVersion, url: h5wasmUrl }) }}</p>
              <h4 class="license-head">{{ t('about.licenseNist') }}</h4>
              <pre class="license-text">{{ nistNotice }}</pre>
              <h4 class="license-head">{{ t('about.licenseHdf5') }}</h4>
              <pre class="license-text">{{ hdf5Notice }}</pre>
            </el-collapse-item>
          </el-collapse>
        </div>
      </el-tab-pane>
    </el-tabs>

    <template #footer>
      <span class="dialog-footer">
        <el-button @click="handleClose">{{ t('common.close') }}</el-button>
      </span>
    </template>
  </el-dialog>
</template>

<script>
/**
 * DocsDialog：文档弹窗（六标签）。
 *  ① 快速上手：三条工作流程走查（EEG 标注 / 单元审阅 / ONNX → NIR，与主页工具区的
 *     三个工具入口对应；每条是有序步骤，末步写明导出物与回流生态）+ 自动路由 + 隐私 +
 *     快捷键总表（按线分组的全集：全局 / NIR 编辑器 / EEG / NWB 各一张小表，直接
 *     渲染 src/io/keymaps.js 的 KEY_GROUPS——键位的单一事实源在这里展示）；
 *  ② EEG ③ NWB ④ NIR 编辑器 ⑤ ONNX 导入：各线分步操作说明（有序步骤 + 尾注）；
 *  ⑥ 关于与许可：品牌区 / 版本 / 副标题 / tagline / NIR 外链 / 功能与节点类型清单
 *     + h5wasm NIST 与 HDF5 许可原文（义务文本一字不动，来自
 *     src/core/nwb/licenses.js，法律文本保留英文）。
 * 打开入口：顶栏"文档" -> App.showDocs()（docsVisible + docsDefaultTab）；? 键直达
 * 快速上手标签（App.openDocsQuick）。打开时默认激活 defaultTab（App 按当前 route
 * 算：editor->NIR、nwb->NWB、edf->EEG、home->快速上手）。
 */
import { t, tOr, tServer } from '../i18n/index.js'
import { H5WASM_NIST_NOTICE, HDF5_COPYRIGHT_NOTICE, H5WASM_VERSION, H5WASM_SOURCE_URL } from '../core/nwb/licenses.js'
import { KEY_GROUPS, ACTION_DESC_KEYS, displayCombo } from '../io/keymaps.js'
// 后端支持总表：core 层纯数据（server/scripts/dump_backend_matrix.py 实测生成，
// tests/test_backend_matrix.py 保证不悄悄过时），组件直接导入，不手抄。
import backendMatrix from '../core/nir/backendMatrix.json'

// 节点类型列头短名（悬停列头经 title 显示全名，表不至于过宽）
const NODE_SHORT_NAMES = {
  LIF: 'LIF', LI: 'LI', IF: 'IF', I: 'I',
  CubaLIF: 'CuLIF', CubaLI: 'CuLI',
  Linear: 'Lin', Affine: 'Aff', Conv1d: 'C1d', Conv2d: 'C2d',
  AvgPool2d: 'AvgP', SumPool2d: 'SumP', Flatten: 'Flat',
  Scale: 'Scale', Threshold: 'Thr', Delay: 'Dly',
}

// 快捷键总表：直接从 keymaps.js 的 KEY_GROUPS 派生（键位单一事实源的展示面）。
// 每组渲染一张小表：按键（displayCombo 规范化键帽）+ 功能（ACTION_DESC_KEYS 的 i18n key）。
// 本组件不手抄任何键位——键位表改了这里自动跟着变（一致性由测试锁定）。
const keyGroupRows = KEY_GROUPS.map((group) => ({
  id: group.id,
  titleKey: group.titleKey,
  entries: Object.entries(group.combos).map(([combo, action]) => ({
    combo,
    keysLabel: displayCombo(combo),
    descKey: ACTION_DESC_KEYS[action],
  })),
}))

// 快速上手的三条工作流程（与主页工具区的三个工具入口对应）：流程名 + 有序步骤 key 清单
const FLOWS = [
  { id: 'eeg', titleKey: 'docs.flowEegTitle', stepKeys: ['docs.flowEegS1', 'docs.flowEegS2', 'docs.flowEegS3', 'docs.flowEegS4', 'docs.flowEegS5'] },
  { id: 'nwb', titleKey: 'docs.flowNwbTitle', stepKeys: ['docs.flowNwbS1', 'docs.flowNwbS2', 'docs.flowNwbS3', 'docs.flowNwbS4', 'docs.flowNwbS5'] },
  { id: 'onnx', titleKey: 'docs.flowOnnxTitle', stepKeys: ['docs.flowOnnxS1', 'docs.flowOnnxS2', 'docs.flowOnnxS3', 'docs.flowOnnxS4', 'docs.flowOnnxS5'] },
]

// 各线标签的分步说明：steps = 有序步骤 key 清单；notes = 步骤外的尾注（撤销、语言切换等）
const EEG_STEPS = ['docs.eegOpen', 'docs.eegNavigate', 'docs.filterEeg', 'docs.eegLazy', 'docs.eegKeysMark', 'docs.eegKeysNav', 'docs.eegEvents', 'docs.eegExport', 'docs.importEventsEeg']
const EEG_NOTES = ['docs.eegUndo']
const NWB_STEPS = ['docs.nwbOpen', 'docs.nwbSync', 'docs.nwbKeys', 'docs.nwbTimeWindow', 'docs.nwbExport']
const NWB_NOTES = ['docs.nwbUndo']
const NIR_STEPS = ['docs.nirOpen', 'docs.nirPaletteCanvas', 'docs.nirParamsHeatmap', 'docs.nirPruneGroup', 'docs.nirValidateExport', 'docs.nirCompatSnippet']
const NIR_NOTES = ['docs.nirUndo', 'docs.nirLanguage']
const ONNX_STEPS = ['docs.onnxOpen', 'docs.onnxDialog', 'docs.onnxUnsupported', 'docs.onnxConvert']
const EEG_DECODE_STEPS = ['docs.eegDecodeWhat', 'docs.eegDecodeOpen', 'docs.eegDecodeBoundary']
const SIM_SEMANTICS = [
  'docs.simSem1', 'docs.simSem1b', 'docs.simSem2', 'docs.simSem3', 'docs.simSem4',
  'docs.simSem5', 'docs.simSem6', 'docs.simSem7', 'docs.simSem8',
]
const SIM_USAGE = ['docs.simStimuli', 'docs.simProbes', 'docs.simNirData', 'docs.simNwbExport']
const SIM_SERVER_STEPS = ['docs.simServer1', 'docs.simServer2', 'docs.simServer3']

export default {
  name: 'DocsDialog',
  props: {
    visible: {
      type: Boolean,
      default: false
    },
    // 打开时默认激活的标签名（App 按当前 route 算好传入）
    defaultTab: {
      type: String,
      default: 'quick'
    }
  },
  emits: ['close'],
  data() {
    return {
      activeTab: 'quick',
      keyGroups: keyGroupRows,
      flows: FLOWS,
      // 后端支持总表数据（core 层纯数据，见文件头部说明）
      matrix: backendMatrix,
      eegSteps: EEG_STEPS,
      eegNotes: EEG_NOTES,
      nwbSteps: NWB_STEPS,
      nwbNotes: NWB_NOTES,
      nirSteps: NIR_STEPS,
      nirNotes: NIR_NOTES,
      onnxSteps: ONNX_STEPS,
      eegDecodeSteps: EEG_DECODE_STEPS,
      simSemantics: SIM_SEMANTICS,
      simUsage: SIM_USAGE,
      simServerSteps: SIM_SERVER_STEPS,
      // 许可声明原文（src/core/nwb/licenses.js，逐字节取自 node_modules/h5wasm/LICENSE.txt）
      nistNotice: H5WASM_NIST_NOTICE,
      hdf5Notice: HDF5_COPYRIGHT_NOTICE,
      h5wasmVersion: H5WASM_VERSION,
      h5wasmUrl: H5WASM_SOURCE_URL,
      // 支持的节点类型清单(类型名是 NIR 官方类名,不翻译)
      categories: [
        { key: 'neuron', labelKey: 'about.catNeuron', types: 'LIF, LI, IF, I, CubaLIF, CubaLI' },
        { key: 'linear', labelKey: 'about.catLinear', types: 'Linear, Affine' },
        { key: 'conv', labelKey: 'about.catConv', types: 'Conv1d, Conv2d' },
        { key: 'pool', labelKey: 'about.catPool', types: 'SumPool2d, AvgPool2d' },
        { key: 'other', labelKey: 'about.catOther', types: 'Input, Output, Flatten, Scale, Threshold, Delay' },
        { key: 'graph', labelKey: 'about.catGraph', types: 'NIRGraph' },
      ]
    }
  },
  watch: {
    // 每次打开按 App 算好的 defaultTab 激活对应标签（editor->NIR、nwb->NWB、edf->EEG、home->快速上手）
    visible(value) {
      if (value) {
        this.activeTab = this.defaultTab || 'quick'
      }
    }
  },
  computed: {
    dialogVisible: {
      get() {
        return this.visible
      },
      set(value) {
        if (!value) {
          this.$emit('close')
        }
      }
    }
  },
  methods: {
    t,
    tOr,
    // 节点类型列头短名（未知类型回退全名）
    nodeShort(nodeType) {
      return NODE_SHORT_NAMES[nodeType] || nodeType
    },
    // 接入/离散的取值文案：docs.matrixInt.<value> / docs.matrixDisc.<value>，
    // 键按段拼出（避免字面量键被 i18n 守卫当成残缺键扫描），缺键回退原值
    metaLabel(section, value) {
      return tOr(['docs', section, value].join('.'), value)
    },
    // 条件格的悬停提示：该格的实测条件说明 + 图例文案
    condTitle(row, nodeType) {
      const note = row.nodeNotes && row.nodeNotes[nodeType]
      return (note ? note + '\n' : '') + t('docs.matrixCond')
    },
    // 限制说明：优先后端自报的机器码文案（sim.serverNote，双语），回退 JSON 原文
    notesText(row) {
      return tServer(row.noteCode, {}, row.notes)
    },
    handleClose() {
      this.$emit('close')
    }
  }
}
</script>

<style scoped>
.docs-tabs {
  padding: 0 4px;
}

/* 弹窗内说明条目：节标题 + 列表（快速上手的流程与各线分步说明共用排版） */
.docs-tabs h4 {
  margin: 6px 0 8px;
  font-size: 14px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

.docs-tabs ul,
.docs-tabs ol {
  margin: 0;
  padding-left: 18px;
}

.docs-tabs li {
  margin-bottom: 8px;
  line-height: 1.6;
  color: var(--sv-text-regular);
  word-break: break-word;
}

/* 快速上手的三条工作流程：流程名小标 + 有序步骤 */
.docs-flow {
  margin-bottom: 12px;
}

.docs-flow-name {
  font-size: 13px;
  font-weight: 600;
  color: var(--sv-text-regular);
  margin-bottom: 4px;
}

/* 步骤外的尾注（撤销/语言切换等）与自动路由：弱化的说明行 */
.docs-note {
  margin: 4px 0 0;
  font-size: 13px;
  line-height: 1.6;
  color: var(--sv-text-secondary);
  word-break: break-word;
}

/* 隐私说明是承诺句，加强调色区分于普通说明 */
.docs-note.privacy {
  color: var(--sv-primary-hover);
  margin-bottom: 10px;
}

/* ---- 后端支持总表：横向滚动 + 小字号紧凑表 ---- */
.matrix-scroll {
  overflow-x: auto;
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius-sm);
  margin: 6px 0 4px;
}

.matrix-table {
  border-collapse: collapse;
  font-size: 11px;
  line-height: 1.4;
  min-width: 100%;
}

.matrix-table th,
.matrix-table td {
  border: 1px solid var(--sv-border);
  padding: 3px 6px;
  text-align: left;
  color: var(--sv-text-regular);
  white-space: nowrap;
}

.matrix-table th {
  background: var(--sv-bg-node);
  color: var(--sv-text-secondary);
  font-weight: 600;
  position: sticky;
  top: 0;
}

.matrix-table .m-backend {
  font-weight: 600;
  color: var(--sv-text-primary);
  position: sticky;
  left: 0;
  background: var(--sv-bg-node);
}

.matrix-table .m-meta {
  color: var(--sv-text-secondary);
}

.matrix-table .m-cell {
  text-align: center;
  min-width: 26px;
}

.matrix-table .m-notes {
  white-space: normal;
  min-width: 180px;
  max-width: 260px;
  word-break: break-word;
  color: var(--sv-text-secondary);
}

/* 未安装的占位行整行弱化 */
.matrix-table .m-row-off .m-backend,
.matrix-table .m-row-off .m-meta,
.matrix-table .m-row-off .m-notes {
  color: var(--sv-text-secondary);
  opacity: 0.65;
}

/* 支持标记：实心点 / 半点 / 空心点（含义见图例） */
.dot {
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 50%;
  box-sizing: border-box;
  vertical-align: middle;
}

.dot-yes {
  background: var(--sv-primary-hover);
}

.dot-cond {
  background: linear-gradient(to top, var(--sv-primary-hover) 50%, transparent 50%);
  border: 1px solid var(--sv-primary-hover);
}

.dot-no {
  border: 1px solid var(--sv-text-secondary);
  background: transparent;
}

/* 图例：三个标记 + 文案，一行排开 */
.matrix-legend {
  display: flex;
  gap: 14px;
  align-items: center;
  flex-wrap: wrap;
  margin: 6px 0 10px;
}

/* 快捷键总表：按线分组，组标题 + 每组一张紧凑表 */
.keys-group {
  margin-bottom: 12px;
}

.keys-group-title {
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 1px;
  color: var(--sv-text-secondary);
  margin-bottom: 6px;
}

/* 快捷键总表：紧凑网格，按键列等宽字体 */
.keys-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
}

.keys-table th,
.keys-table td {
  border: 1px solid var(--sv-border);
  padding: 6px 10px;
  text-align: left;
  color: var(--sv-text-regular);
  line-height: 1.5;
}

.keys-table th {
  background: var(--sv-bg-node);
  color: var(--sv-text-secondary);
  font-weight: 600;
}

.keys-table .keys-key {
  font-family: var(--sv-font-mono);
  color: var(--sv-text-primary);
  white-space: nowrap;
}

/* ---- 关于与许可标签 ---- */
.about-content {
  padding: 4px 0 0;
}

.hero {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-bottom: 12px;
}

.logo-icon {
  width: 40px;
  height: 40px;
  color: var(--sv-primary-hover);
  flex: none;
}

.logo-icon svg {
  width: 100%;
  height: 100%;
}

.hero h2 {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  color: var(--sv-text-primary);
}

.subtitle {
  margin: 2px 0 0;
  color: var(--sv-text-regular);
  font-size: 13px;
  line-height: 1.5;
}

.version {
  margin: 2px 0 0;
  color: var(--sv-text-secondary);
  font-size: 14px;
}

.tagline {
  margin: 0 0 14px;
  color: var(--sv-text-regular);
  line-height: 1.6;
}

.links {
  display: flex;
  gap: 16px;
  margin-bottom: 14px;
  flex-wrap: wrap;
}

.links a {
  color: var(--sv-primary-hover);
  text-decoration: none;
  font-size: 14px;
}

.links a:hover {
  text-decoration: underline;
}

.details {
  border-top: 1px solid var(--sv-border);
  --el-collapse-border-color: var(--sv-border);
}

.feature-list {
  margin: 0 0 12px;
  padding-left: 18px;
  color: var(--sv-text-regular);
}

.feature-list li {
  margin-bottom: 6px;
  line-height: 1.5;
}

.node-types {
  display: grid;
  gap: 8px;
}

.node-category {
  padding: 8px 10px;
  background: var(--sv-bg-node);
  border-radius: var(--sv-radius-sm);
  border-left: 3px solid var(--sv-primary);
}

.node-category h4 {
  margin: 0 0 4px;
  font-size: 14px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

.node-category span {
  font-size: 14px;
  color: var(--sv-text-secondary);
}

.dialog-footer {
  display: flex;
  justify-content: flex-end;
}

/* ---- 致谢与许可 ---- */
.license-intro {
  margin: 0 0 8px;
  color: var(--sv-text-regular);
  font-size: 13px;
  line-height: 1.6;
}

.license-source {
  margin: 0 0 12px;
  color: var(--sv-text-secondary);
  font-size: 12px;
  line-height: 1.6;
  word-break: break-all;
}

.license-head {
  margin: 10px 0 6px;
  font-size: 13px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

/* 声明原文：等宽小字 + 滚动盒，保留原文排版（不翻译不截断） */
.license-text {
  margin: 0 0 6px;
  max-height: 180px;
  overflow-y: auto;
  padding: 8px 10px;
  background: var(--sv-bg-node);
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius-sm);
  font-family: var(--sv-font-mono);
  font-size: 11px;
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--sv-text-regular);
}
</style>
