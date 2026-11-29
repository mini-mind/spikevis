<template>
  <el-dialog
    v-model="dialogVisible"
    :title="t('about.title')"
    width="480px"
    :before-close="handleClose"
  >
    <div class="about-content">
      <!-- 一句话说这是什么 -->
      <div class="hero">
        <div class="logo-icon">
          <!-- 品牌 logo：动作电位波形（与 public/logo.svg 同款，内联以便 currentColor 联动主题） -->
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

      <!-- 链接：仓库门面的两个入口 -->
      <div class="links">
        <a href="https://github.com/neuromorphs/NIR" target="_blank" rel="noopener">{{ t('about.nirHome') }}</a>
        <a href="https://raw.githubusercontent.com/neuromorphs/NIR/refs/heads/main/nir/serialization.py" target="_blank" rel="noopener">{{ t('about.nirSpec') }}</a>
      </div>

      <!-- 次要信息：功能与支持类型,默认折叠 -->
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
        <!-- 致谢与许可（B5）：h5wasm 的 NIST 声明（保留完整声明+注明来源，未修改）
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

    <template #footer>
      <span class="dialog-footer">
        <el-button @click="handleClose">{{ t('common.close') }}</el-button>
      </span>
    </template>
  </el-dialog>
</template>

<script>
import { t } from '../i18n/index.js'
import { H5WASM_NIST_NOTICE, HDF5_COPYRIGHT_NOTICE, H5WASM_VERSION, H5WASM_SOURCE_URL } from '../nwb/licenses.js'

export default {
  name: 'AboutDialog',
  props: {
    visible: {
      type: Boolean,
      default: false
    }
  },
  emits: ['close'],
  data() {
    return {
      // 许可声明原文（src/nwb/licenses.js，逐字节取自 node_modules/h5wasm/LICENSE.txt）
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

/* 产品副标题：一句话说明双格式定位（NIR 编辑 + NWB 打标） */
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

/* ---- 致谢与许可（B5）---- */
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
