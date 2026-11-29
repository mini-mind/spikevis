<template>
  <!-- 主页（Q3）：上部极简品牌区 + 中央四张格式卡片（试试示例）+ 底部规划中格式一行。
       卡片"试试示例" fetch public/samples/ 的样例文件，构造 File 后走统一 openFileAuto
       （与用户拖文件完全同一管线；ONNX 会自然弹导入对话框）。 -->
  <div class="home-view">
    <div class="home-inner">
      <!-- 品牌区：克制、居中、留白充分 -->
      <div class="home-hero">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" class="home-logo">
          <path d="M 2 14 H 8 L 11.5 4 L 14 17 L 16.5 14 H 22" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <h1 class="home-title">Spike Vis</h1>
        <p class="home-subtitle">{{ t('home.subtitle') }}</p>
      </div>

      <!-- 四张格式卡片：顶部背景图带（真实视图截图，cover 裁剪）+ 格式名 + 能力一句话 + 试试示例 -->
      <div class="home-cards">
        <div v-for="card in cards" :key="card.ext" class="home-card">
          <div class="home-card-cover" :style="{ backgroundImage: 'url(' + card.img + ')' }" />
          <div class="home-card-body">
            <div class="home-card-name">{{ t(card.nameKey) }}</div>
            <div class="home-card-desc">{{ t(card.descKey) }}</div>
            <el-button
              type="primary"
              size="small"
              class="home-card-btn"
              :loading="loadingExt === card.ext"
              @click="trySample(card.ext)"
            >
              {{ t('home.trySample') }}
            </el-button>
          </div>
        </div>
      </div>

      <!-- 底部：规划中格式（低调样式） -->
      <div class="home-planned">{{ t('home.planned') }}</div>
    </div>
  </div>
</template>

<script>
/**
 * HomeView：主页页壳（挂进 App.vue 的 ROUTE_CONFIGS[home]，KeepAlive 体系内）。
 * 冷启动即落本页（App 顶层 route 初始值 = ROUTE_HOME）。
 *
 * 四张卡片（EEG / NWB / NIR 编辑器 / ONNX 导入）各带一张真实视图截图作背景带
 * （docs/ 下的 screenshot-*.png，经 Vite 资源引入）；"试试示例"按卡片 fetch
 * public/samples/sample.<ext>，构造原始 File 后 emit request-open 交 App 的
 * openFileAuto 按类型路由——与拖入/顶栏打开完全同一管线。
 */
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import { t } from '../../i18n/index.js'
import eegImg from '../../../docs/screenshot-eeg.png'
import nwbImg from '../../../docs/screenshot-nwb.png'
import nirImg from '../../../docs/screenshot-nir.png'
import onnxImg from '../../../docs/screenshot-onnx.png'

// 卡片配置表：ext = 样例扩展名（同时是 fetch 目标与类型路由依据），
// img = 卡片顶部背景带（真实数据视图截图）
const CARDS = [
  { ext: 'edf', img: eegImg, nameKey: 'home.cardEeg', descKey: 'home.cardEegDesc' },
  { ext: 'nwb', img: nwbImg, nameKey: 'home.cardNwb', descKey: 'home.cardNwbDesc' },
  { ext: 'nir', img: nirImg, nameKey: 'home.cardNir', descKey: 'home.cardNirDesc' },
  { ext: 'onnx', img: onnxImg, nameKey: 'home.cardOnnx', descKey: 'home.cardOnnxDesc' },
]

export default {
  name: 'HomeView',
  emits: ['request-open'],
  setup() {
    // 正在载入的样例扩展名（按钮 loading 态；null = 无进行中的载入）
    const loadingExt = ref(null)
    return { loadingExt }
  },
  data() {
    return {
      cards: CARDS,
    }
  },
  methods: {
    t,
    // 试试示例：fetch 样例 -> 原始 File 交 App 统一路由（失败 toast，成功后
    // 的解析/装载/报错都走 App 既有路径，这里不再管）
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
  }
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
  padding: 64px 24px 40px;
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
  gap: 14px;
  padding: 40px 0 56px;
}

.home-logo {
  width: 88px;
  height: 88px;
  color: var(--sv-primary-hover);
}

.home-title {
  margin: 0;
  font-size: 40px;
  font-weight: 700;
  color: var(--sv-text-primary);
}

.home-subtitle {
  margin: 0;
  font-size: 15px;
  color: var(--sv-text-secondary);
  text-align: center;
}

/* 四张卡片：栅格排布，窄屏换两列 */
.home-cards {
  width: 100%;
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 16px;
}

@media (max-width: 1000px) {
  .home-cards {
    grid-template-columns: repeat(2, 1fr);
  }
}

/* 卡片质感：面板底 + border-strong + 顶缘高光 + 面板投影（theme.css 组合） */
.home-card {
  background: var(--sv-bg-panel);
  border: 1px solid var(--sv-border-strong);
  border-radius: var(--sv-radius-lg);
  box-shadow: var(--sv-inset-highlight), var(--sv-shadow-panel);
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

/* 顶部背景图带：真实视图截图 cover 裁剪 */
.home-card-cover {
  height: 120px;
  background-size: cover;
  background-position: center top;
  border-bottom: 1px solid var(--sv-border);
  flex: none;
}

.home-card-body {
  padding: 14px 16px 16px;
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

.home-card-desc {
  font-size: 13px;
  line-height: 1.55;
  color: var(--sv-text-secondary);
  flex: 1;
}

.home-card-btn {
  align-self: flex-start;
}

/* 底部规划中格式：低调一行 */
.home-planned {
  margin-top: auto;
  padding: 40px 0 8px;
  font-size: 13px;
  color: var(--sv-text-muted);
  text-align: center;
}
</style>
