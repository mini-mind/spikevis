<template>
  <!-- 主页：只讲一件事。品牌区一句话定位 + 一个主按钮（打开示例模型，进 NIR 编辑器）；
       下面一行是另外两个神经数据工具的低调入口（点一下带示例进入）；
       再下是 Docker 提示（页面不是由仿真服务托管时才显示）；
       底部一排展示用局部截图小图（不可点击、不承载信息，仅作展示）。 -->
  <div class="home-view">
    <div class="home-inner">
      <!-- 品牌区 -->
      <div class="home-hero">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" class="home-logo">
          <path d="M 2 14 H 8 L 11.5 4 L 14 17 L 16.5 14 H 22" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <h1 class="home-title">Spike Vis</h1>
        <p class="home-subtitle">{{ t('home.subtitle') }}</p>
        <div class="home-cta">
          <el-button
            type="primary"
            size="large"
            :loading="loadingExt === 'nir'"
            @click="trySample('nir')"
          >
            {{ t('home.openModel') }}
          </el-button>
          <el-button
            size="large"
            text
            :loading="loadingExt === 'onnx'"
            @click="trySample('onnx')"
          >
            {{ t('home.tryOnnxSample') }}
          </el-button>
        </div>
        <p class="home-cta-note">{{ t('home.nirDesc') }}</p>
      </div>

      <!-- 另外两个工具：低调的一行入口，不与主按钮抢视线 -->
      <div class="home-more">
        <span class="home-more-label">{{ t('home.moreTools') }}</span>
        <button type="button" class="home-more-item" @click="trySample('edf')">
          <span class="home-more-name">{{ t('home.wfEeg') }}</span>
          <span class="home-more-desc">{{ t('home.eegDesc') }}</span>
        </button>
        <button type="button" class="home-more-item" @click="trySample('nwb')">
          <span class="home-more-name">{{ t('home.wfNwb') }}</span>
          <span class="home-more-desc">{{ t('home.nwbDesc') }}</span>
        </button>
      </div>

      <!-- Docker 启动提示：页面由仿真服务托管（meta 标记）时不显示 -->
      <div v-if="!hosted" class="home-server">
        <span class="home-server-label">{{ t('home.localServerLabel') }}</span>
        <code class="home-server-cmd">{{ t('sim.installCmd') }}</code>
        <span class="home-server-desc">{{ t('home.localServerDesc') }}</span>
      </div>

      <!-- 底部：展示用局部截图一排（装饰性，不可点击；aria-hidden 声明纯展示） -->
      <div class="home-shots" aria-hidden="true">
        <div v-for="s in shots" :key="s.id" class="home-shot">
          <div
            class="home-shot-img"
            :style="{ backgroundImage: 'url(' + s.img + ')', backgroundSize: s.size, backgroundPosition: s.pos }"
          />
          <div class="home-shot-cap">{{ t(s.capKey) }}</div>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import { t } from '../../i18n/index.js'
import { isHostedByService } from '../../io/simClient.js'
import eegImg from '../../../docs/screenshot-eeg.jpg'
import nwbImg from '../../../docs/screenshot-nwb.jpg'
import nirImg from '../../../docs/screenshot-hero.jpg'

// 底部展示用局部截图：不生成新图片文件，用 background-size 放大 + background-position
// 取局部（size 的百分数 = 截图显示宽相对容器的倍数，pos 为取样窗口的左/上偏移百分比）。
// 仅作展示，不可点击。
const SHOTS = [
  { id: 'nir', img: nirImg, size: '190% auto', pos: '11% 54%', capKey: 'home.shotNir' },
  { id: 'eeg', img: eegImg, size: '300% auto', pos: '30% 17%', capKey: 'home.shotEeg' },
  { id: 'nwb', img: nwbImg, size: '220% auto', pos: '37% 14%', capKey: 'home.shotNwb' },
]

export default {
  name: 'HomeView',
  emits: ['request-open'],
  setup() {
    const loadingExt = ref(null)
    // 页面是否由仿真服务托管（index.html 带 meta 标记即托管）：托管时不显示 Docker 启动提示
    const hosted = isHostedByService()
    return { loadingExt, hosted }
  },
  data() {
    return {
      shots: SHOTS,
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

/* 主按钮区：一个大的主按钮 + 一个文字按钮 */
.home-cta {
  margin-top: 22px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 14px;
  flex-wrap: wrap;
}

.home-cta-note {
  margin: 14px 0 0;
  max-width: 560px;
  font-size: 13px;
  color: var(--sv-text-secondary);
  line-height: 1.6;
}

/* 另外两个工具：一行低调入口 */
.home-more {
  width: 100%;
  margin-top: 30px;
  padding-top: 18px;
  border-top: 1px solid var(--sv-border-weak);
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px 22px;
  flex-wrap: wrap;
  font-size: 12px;
}

.home-more-label {
  color: var(--sv-text-muted, var(--sv-text-secondary));
}

.home-more-item {
  display: inline-flex;
  align-items: baseline;
  gap: 8px;
  padding: 6px 10px;
  border: 1px solid transparent;
  border-radius: var(--sv-radius);
  background: transparent;
  color: inherit;
  font-family: var(--sv-font);
  text-align: left;
  cursor: pointer;
}

.home-more-item:hover {
  border-color: var(--sv-border);
  background: var(--sv-bg-panel);
}

.home-more-name {
  font-weight: 600;
  color: var(--sv-text-regular);
}

.home-more-desc {
  color: var(--sv-text-secondary);
}

/* Docker 启动提示（仅未托管时渲染） */
.home-server {
  margin-top: 18px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  flex-wrap: wrap;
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

/* 底部：展示用局部截图一排（装饰性） */
.home-shots {
  margin-top: 32px;
  width: 100%;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
}

.home-shot {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}

.home-shot-img {
  height: 160px;
  border-radius: var(--sv-radius-lg, 10px);
  border: 1px solid var(--sv-border);
  background-color: var(--sv-bg-panel);
  background-repeat: no-repeat;
  user-select: none;
}

.home-shot-cap {
  font-size: 12px;
  color: var(--sv-text-secondary);
  text-align: center;
}

@media (max-width: 760px) {
  .home-tools {
    grid-template-columns: 1fr;
  }
  .home-shots {
    grid-template-columns: 1fr;
  }
}
</style>
