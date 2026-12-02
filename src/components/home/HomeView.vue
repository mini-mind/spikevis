<template>
  <!-- 主页：顶部品牌区 + 主卡（NIR 编辑器，宽度占满）+ 次级区两张小卡（EEG 标注 / 单元审阅）
       + 底部规划中格式一行。点击示例按钮 fetch public/samples/ 构造 File 后走统一 openFileAuto。 -->
  <div class="home-view">
    <div class="home-inner">
      <!-- 品牌区 -->
      <div class="home-hero">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" class="home-logo">
          <path d="M 2 14 H 8 L 11.5 4 L 14 17 L 16.5 14 H 22" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <h1 class="home-title">Spike Vis</h1>
        <p class="home-subtitle">{{ t('home.subtitle') }}</p>
      </div>

      <!-- 主卡：NIR 编辑器（宽度占满） -->
      <div class="home-primary-card">
        <div class="home-primary-cover" :style="{ backgroundImage: 'url(' + nirImg + ')' }" />
        <div class="home-primary-body">
          <div class="home-primary-head">
            <h2 class="home-primary-title">{{ t('home.nirTitle') }}</h2>
          </div>
          <ul class="home-primary-list">
            <li>{{ t('home.nirCap1') }}</li>
            <li>{{ t('home.nirCap2') }}</li>
            <li>{{ t('home.nirCap3') }}</li>
          </ul>
          <div class="home-primary-actions">
            <el-button
              type="primary"
              size="default"
              :loading="loadingExt === 'nir'"
              @click="trySample('nir')"
            >
              {{ t('home.trySample') }}
            </el-button>
            <el-button
              size="default"
              :loading="loadingExt === 'onnx'"
              @click="trySample('onnx')"
            >
              {{ t('home.tryOnnxSample') }}
            </el-button>
          </div>
          <div class="home-primary-server">
            <span class="home-server-label">{{ t('home.localServerLabel') }}</span>
            <code class="home-server-cmd">uv run spikevis-server</code>
            <span class="home-server-desc">{{ t('home.localServerDesc') }}</span>
          </div>
        </div>
      </div>

      <!-- 次级区：两张小卡（EEG 标注 / 单元审阅） -->
      <div class="home-secondary-section">
        <div class="home-cards">
          <div v-for="wf in secondaryWorkflows" :key="wf.id" class="home-card">
            <div class="home-card-cover" :style="{ backgroundImage: 'url(' + wf.img + ')', backgroundPosition: wf.pos || 'center top' }" />
            <div class="home-card-body">
              <div class="home-card-name">{{ t(wf.nameKey) }}</div>
              <div class="home-card-scene">{{ t(wf.sceneKey) }}</div>
              <div class="home-card-steps">
                <template v-for="(stepKey, i) in wf.stepKeys" :key="stepKey">
                  <span class="home-step">
                    <i class="home-step-num">{{ i + 1 }}</i>
                    <span>{{ t(stepKey) }}</span>
                  </span>
                  <span v-if="i < wf.stepKeys.length - 1" class="home-step-arrow">→</span>
                </template>
              </div>
              <div class="home-card-out">{{ t(wf.outKey) }}</div>
              <div v-if="wf.bridgeKey" class="home-card-bridge">{{ t(wf.bridgeKey) }}</div>
              <div class="home-card-actions">
                <el-button
                  type="primary"
                  size="small"
                  class="home-card-btn"
                  :loading="loadingExt === wf.sample"
                  @click="trySample(wf.sample)"
                >
                  {{ t('home.trySample') }}
                </el-button>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- 底部：规划中格式 -->
      <div class="home-planned">{{ t('home.planned') }}</div>
    </div>
  </div>
</template>

<script>
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import { t } from '../../i18n/index.js'
import eegImg from '../../../docs/screenshot-eeg.jpg'
import nwbImg from '../../../docs/screenshot-nwb.jpg'
import nirImg from '../../../docs/screenshot-hero.jpg'

// 次级工具卡（EEG 标注 / 单元审阅）；EEG 卡多一句"桥 3"指引（脉冲网络输入样例，
// 详见文档弹窗 ONNX 导入标签的 EEG 解码示例小节）
const SECONDARY_WORKFLOWS = [
  {
    id: 'eeg',
    img: eegImg,
    nameKey: 'home.wfEeg',
    sceneKey: 'home.wfEegScene',
    stepKeys: ['home.wfEegS1', 'home.wfEegS2', 'home.wfEegS3', 'home.wfEegS4'],
    outKey: 'home.wfEegOut',
    bridgeKey: 'home.wfEegBridge',
    sample: 'edf',
  },
  {
    id: 'nwb',
    img: nwbImg,
    nameKey: 'home.wfNwb',
    sceneKey: 'home.wfNwbScene',
    stepKeys: ['home.wfNwbS1', 'home.wfNwbS2', 'home.wfNwbS3', 'home.wfNwbS4'],
    outKey: 'home.wfNwbOut',
    sample: 'nwb',
  },
]

export default {
  name: 'HomeView',
  emits: ['request-open'],
  setup() {
    const loadingExt = ref(null)
    return { loadingExt, nirImg }
  },
  data() {
    return {
      secondaryWorkflows: SECONDARY_WORKFLOWS,
    }
  },
  methods: {
    t,
    async trySample(ext) {
      if (this.loadingExt) return
      this.loadingExt = ext
      try {
        const resp = await fetch(`${import.meta.env.BASE_URL}samples/sample.${ext}`)
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
        const blob = await resp.blob()
        this.$emit('request-open', new File([blob], `sample.${ext}`))
      } catch (e) {
        console.error('示例载入失败:', e)
        ElMessage.error(t('home.sampleFailed'))
      } finally {
        this.loadingExt = null
      }
    },
  },
}
</script>

<style scoped>
.home-view {
  height: 100%;
  overflow-y: auto;
  background: var(--sv-bg-base);
  color: var(--sv-text-regular);
}

.home-inner {
  max-width: 1080px;
  margin: 0 auto;
  padding: 48px 24px 40px;
  display: flex;
  flex-direction: column;
  align-items: center;
  min-height: 100%;
}

/* 品牌区 */
.home-hero {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  margin-bottom: 32px;
}

.home-logo {
  width: 44px;
  height: 44px;
  color: var(--sv-accent);
  margin-bottom: 10px;
}

.home-title {
  margin: 0;
  font-size: 30px;
  font-weight: 700;
  color: var(--sv-text-primary);
  letter-spacing: -0.02em;
}

.home-subtitle {
  margin: 8px 0 0;
  font-size: 15px;
  color: var(--sv-text-secondary);
}

/* 主卡：NIR 编辑器（宽度占满） */
.home-primary-card {
  width: 100%;
  display: grid;
  grid-template-columns: minmax(280px, 44%) 1fr;
  background: var(--sv-bg-panel);
  border: 1px solid var(--sv-border-strong);
  border-radius: var(--sv-radius-lg, 10px);
  overflow: hidden;
  box-shadow: var(--sv-shadow-panel);
  margin-bottom: 24px;
}

.home-primary-cover {
  min-height: 240px;
  background-size: cover;
  background-position: center center;
  border-right: 1px solid var(--sv-border);
}

.home-primary-body {
  padding: 24px 28px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 14px;
}

.home-primary-title {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  color: var(--sv-text-primary);
}

.home-primary-list {
  margin: 0;
  padding-left: 18px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 14px;
  color: var(--sv-text-regular);
  line-height: 1.5;
}

.home-primary-actions {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.home-primary-server {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  padding-top: 10px;
  border-top: 1px solid var(--sv-border);
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.home-server-label {
  font-weight: 600;
  color: var(--sv-text-regular);
}

.home-server-cmd {
  font-family: var(--sv-font-mono);
  background: var(--sv-bg-input);
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  padding: 2px 8px;
  color: var(--sv-text-primary);
}

/* 次级区：两张小卡 */
.home-secondary-section {
  width: 100%;
}

.home-cards {
  width: 100%;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}

.home-card {
  background: var(--sv-bg-panel);
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius-lg, 10px);
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.home-card-cover {
  height: 130px;
  background-size: cover;
  background-position: center top;
  border-bottom: 1px solid var(--sv-border);
}

.home-card-body {
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  flex: 1;
}

.home-card-name {
  font-size: 16px;
  font-weight: 600;
  color: var(--sv-text-primary);
}

.home-card-scene {
  font-size: 13px;
  color: var(--sv-text-secondary);
  line-height: 1.5;
}

.home-card-steps {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px;
  font-size: 12px;
  color: var(--sv-text-regular);
}

.home-step {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.home-step-num {
  font-style: normal;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--sv-bg-input);
  border: 1px solid var(--sv-border);
  font-size: 11px;
  color: var(--sv-text-secondary);
}

.home-step-arrow {
  color: var(--sv-text-secondary);
}

.home-card-out {
  font-size: 12px;
  color: var(--sv-text-secondary);
}

/* "桥 3"指引句（EEG 卡独有）：与 out 同级的小字说明 */
.home-card-bridge {
  font-size: 12px;
  color: var(--sv-accent);
}

.home-card-actions {
  margin-top: auto;
  padding-top: 6px;
  display: flex;
  align-items: center;
  gap: 10px;
}

.home-planned {
  margin-top: 28px;
  font-size: 12px;
  color: var(--sv-text-secondary);
  text-align: center;
}

@media (max-width: 760px) {
  .home-primary-card {
    grid-template-columns: 1fr;
  }
  .home-primary-cover {
    min-height: 160px;
    border-right: none;
    border-bottom: 1px solid var(--sv-border);
  }
  .home-cards {
    grid-template-columns: 1fr;
  }
}
</style>
