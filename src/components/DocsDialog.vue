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
      <!-- ① 快速上手：三种模式一句话 / 自动路由 / 隐私 + 三线快捷键总表 -->
      <el-tab-pane name="quick" :label="t('docs.tabQuick')">
        <h4>{{ t('docs.modesTitle') }}</h4>
        <ul>
          <li>{{ t('docs.modeEditor') }}</li>
          <li>{{ t('docs.modeData') }}</li>
          <li>{{ t('docs.modeEeg') }}</li>
          <li>{{ t('docs.autoRoute') }}</li>
          <li class="privacy">{{ t('docs.privacy') }}</li>
        </ul>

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

      <!-- ② EEG：原帮助 EEG 段七条平铺 -->
      <el-tab-pane name="eeg" :label="t('docs.tabEeg')">
        <h4>{{ t('docs.eegTitle') }}</h4>
        <ul>
          <li v-for="key in eegItems" :key="key">{{ t(key) }}</li>
        </ul>
      </el-tab-pane>

      <!-- ③ NWB：原帮助数据打标段七条平铺 -->
      <el-tab-pane name="nwb" :label="t('docs.tabNwb')">
        <h4>{{ t('docs.nwbTitle') }}</h4>
        <ul>
          <li v-for="key in nwbItems" :key="key">{{ t(key) }}</li>
        </ul>
      </el-tab-pane>

      <!-- ④ NIR 编辑器：原帮助编辑器段三条平铺 -->
      <el-tab-pane name="nir" :label="t('docs.tabNir')">
        <h4>{{ t('docs.nirTitle') }}</h4>
        <ul>
          <li v-for="key in nirItems" :key="key">{{ t(key) }}</li>
        </ul>
      </el-tab-pane>

      <!-- ⑤ ONNX 导入：新增该线帮助（打开 -> 对话框选项 -> 转换进编辑器 -> 不支持算子会列出） -->
      <el-tab-pane name="onnx" :label="t('docs.tabOnnx')">
        <h4>{{ t('docs.onnxTitle') }}</h4>
        <ul>
          <li v-for="key in onnxItems" :key="key">{{ t(key) }}</li>
        </ul>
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
 *  ① 快速上手：通用段（三种模式一句话 / 自动路由 / 隐私）+ 快捷键总表（按线分组的
 *     全集：全局 / NIR 编辑器 / EEG / NWB 各一张小表，直接渲染 src/io/keymaps.js
 *     的 KEY_GROUPS——键位的单一事实源在这里展示）；
 *  ② EEG ③ NWB ④ NIR 编辑器 ⑤ ONNX 导入：各线操作说明；
 *  ⑥ 关于与许可：品牌区 / 版本 / 副标题 / tagline / NIR 外链 / 功能与节点类型清单
 *     + h5wasm NIST 与 HDF5 许可原文（义务文本一字不动，来自
 *     src/core/nwb/licenses.js，法律文本保留英文）。
 * 打开入口：顶栏"文档" -> App.showDocs()（docsVisible + docsDefaultTab）；? 键直达
 * 快速上手标签（App.openDocsQuick）。打开时默认激活 defaultTab（App 按当前 route
 * 算：editor->NIR、nwb->NWB、edf->EEG、home->快速上手）。
 */
import { t } from '../i18n/index.js'
import { H5WASM_NIST_NOTICE, HDF5_COPYRIGHT_NOTICE, H5WASM_VERSION, H5WASM_SOURCE_URL } from '../core/nwb/licenses.js'
import { KEY_GROUPS, ACTION_DESC_KEYS, displayCombo } from '../io/keymaps.js'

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

// 各线说明条目的 i18n key 清单
const EEG_ITEMS = ['docs.eegOpen', 'docs.eegNavigate', 'docs.eegLazy', 'docs.eegHotkeys', 'docs.eegEvents', 'docs.eegExport', 'docs.eegUndo']
const NWB_ITEMS = ['docs.nwbOpen', 'docs.nwbSync', 'docs.nwbHotkeys', 'docs.nwbNext', 'docs.nwbTimeWindow', 'docs.nwbExport', 'docs.nwbUndo']
const NIR_ITEMS = ['docs.nirFiles', 'docs.nirCanvas', 'docs.nirLanguage']
const ONNX_ITEMS = ['docs.onnxOpen', 'docs.onnxDialog', 'docs.onnxConvert', 'docs.onnxUnsupported']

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
      eegItems: EEG_ITEMS,
      nwbItems: NWB_ITEMS,
      nirItems: NIR_ITEMS,
      onnxItems: ONNX_ITEMS,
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

/* 弹窗内说明条目：节标题 + 列表（沿用原帮助弹窗的排版） */
.docs-tabs h4 {
  margin: 6px 0 8px;
  font-size: 14px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

.docs-tabs ul {
  margin: 0;
  padding-left: 18px;
}

.docs-tabs li {
  margin-bottom: 8px;
  line-height: 1.6;
  color: var(--sv-text-regular);
  word-break: break-word;
}

/* 隐私说明是承诺句，加强调色区分于普通操作说明 */
.docs-tabs li.privacy {
  color: var(--sv-primary-hover);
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
