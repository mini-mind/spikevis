<template>
  <!-- 仿真面板：编辑器线的右侧停靠面板（App 层 v-show 控制展开/收起，收起时画布占满）。
       分区自上而下：服务连接 -> 运行配置（步长/步数/刺激/后端选择）-> 运行按钮 ->
       错误提示 -> 探针图 -> 后端对比 -> 画布着色图例。 -->
  <div class="sim-panel" :class="{ 'is-embedded': embedded }">
    <!-- 标题行：独立停靠模式下显示标题 + 收起按钮；嵌入 RightDock 时由外层标签栏承担 -->
    <div v-if="!embedded" class="sim-head">
      <span class="sim-title">{{ t('sim.title') }}</span>
      <button class="sim-fold" :title="t('sim.fold')" @click="$emit('fold')">
        <ChevronsRight :size="16" :stroke-width="2" />
      </button>
    </div>

    <!-- 无文档时整面板只给一句提示（与其他编辑功能的口径一致） -->
    <div v-if="!doc" class="sim-hint">{{ t('msg.loadFirst') }}</div>

    <template v-else>
      <!-- 分区：服务连接 -->
      <div class="sim-section-title">{{ t('sim.sectionConnection') }}</div>
      <div class="sim-conn">
        <div class="sim-row">
          <label class="sim-label">{{ t('sim.serverUrl') }}</label>
          <el-input v-model="baseUrl" size="small" class="sim-conn-url" />
        </div>
        <div class="sim-row">
          <label class="sim-label">{{ t('sim.token') }}</label>
          <el-input v-model="token" size="small" type="password" show-password class="sim-conn-token" />
        </div>
        <div class="sim-row sim-conn-actions">
          <span class="sim-status" :class="`is-${status}`">
            <span class="sim-status-dot"></span>{{ statusText }}
          </span>
          <el-button size="small" :loading="status === 'connecting'" :disabled="status === 'online'" @click="onConnect">
            {{ t('sim.connect') }}
          </el-button>
          <el-button size="small" :disabled="status !== 'online'" @click="disconnect">
            {{ t('sim.disconnect') }}
          </el-button>
        </div>
        <!-- 服务版本（已连接时） -->
        <div v-if="serverVersion" class="sim-note">{{ t('sim.serverVersion', { version: serverVersion }) }}</div>
        <!-- 未连接时的安装启动命令（一行，等宽字体） -->
        <div v-if="status !== 'online'" class="sim-note">
          {{ t('sim.installHint') }}
          <code class="sim-cmd">{{ t('sim.installCmd') }}</code>
        </div>
        <!-- 能力清单：默认一行摘要，点按钮展开完整安装明细（节省垂直空间） -->
        <div v-if="backends.length > 0" class="sim-backend-cap">
          <div class="sim-cap-summary">
            <span class="sim-cap-title">{{ t('shell.backendsSummary', { ok: installedBackends.length, total: backends.length }) }}</span>
            <button type="button" class="sim-cap-toggle" @click="showBackendDetails = !showBackendDetails">
              {{ showBackendDetails ? t('shell.hideBackends') : t('shell.showBackends') }}
            </button>
          </div>
          <div v-if="showBackendDetails" class="sim-cap-list">
            <div v-for="b in backends" :key="b.name" class="sim-cap-row">
              <span class="sim-cap-name">{{ b.name }}</span>
              <span v-if="b.installed" class="sim-cap-tag is-ok">{{ t('sim.backendInstalled') }}</span>
              <span v-else class="sim-cap-tag is-missing" :title="b.error || ''">{{ t('sim.backendMissing') }}</span>
            </div>
          </div>
        </div>
      </div>

      <!-- 分区：运行配置 -->
      <div class="sim-section-title">{{ t('sim.sectionRun') }}</div>
      <div class="sim-row">
        <label class="sim-label">{{ t('sim.dt') }}</label>
        <el-input-number v-model="dt" size="small" :min="1e-6" :step="1e-3" :precision="6" :controls="false" class="sim-num" />
      </div>
      <div class="sim-row">
        <label class="sim-label">{{ t('sim.steps') }}</label>
        <el-input-number v-model="steps" size="small" :min="1" :step="10" :controls="false" class="sim-num" />
      </div>

      <!-- 刺激：每个 Input 节点一行（类型 + 参数） -->
      <div class="sim-stim-title">{{ t('sim.stimuliTitle') }}</div>
      <div v-if="inputList.length === 0" class="sim-hint">{{ t('sim.stimuliEmpty') }}</div>
      <div v-for="input in inputList" :key="input.name" class="sim-stim">
        <div class="sim-stim-head">
          <span class="sim-stim-name">{{ input.name }}</span>
          <span class="sim-stim-shape">{{ input.n }}ch</span>
        </div>
        <div class="sim-stim-params">
          <el-select
            v-model="stimConfig(input.name).type" size="small" class="sim-stim-type"
            @change="(v) => onStimTypeChange(input, v)"
          >
            <el-option :label="t('sim.stimConstant')" value="constant" />
            <el-option :label="t('sim.stimPeriodic')" value="periodic" />
            <el-option :label="t('sim.stimPoisson')" value="poisson" />
            <el-option :label="t('sim.stimRate')" value="rate" />
            <el-option :label="t('sim.stimNirData')" value="nirdata" />
            <el-option :label="t('sim.stimSpikes')" value="spikes" :disabled="!nwbSource" />
          </el-select>
          <!-- 来自 NWB 放电：选单元（多选，上限=输入通道数）+ 时间窗起点 + 电流权重 -->
          <template v-if="stimConfig(input.name).type === 'spikes'">
            <div v-if="!nwbSource" class="sim-note">{{ t('sim.spikesNeedNwb') }}</div>
            <template v-else>
              <el-select
                v-model="stimConfig(input.name).spikeUnits" multiple filterable
                :multiple-limit="input.n" size="small" class="sim-stim-units"
                :placeholder="t('sim.spikesUnitsPlaceholder')" :title="t('sim.spikesUnitsHint')"
              >
                <el-option
                  v-for="r in nwbSource.unitsCount" :key="r" :value="r - 1"
                  :label="unitOptionLabel(r - 1)"
                />
              </el-select>
              <el-input-number
                v-model="stimConfig(input.name).spikeT0" size="small" :min="0" :step="0.1"
                :controls="false" :placeholder="t('sim.spikesT0')" :title="t('sim.spikesT0')"
                class="sim-stim-num"
              />
              <el-input-number
                v-model="stimConfig(input.name).spikeWeight" size="small" :step="0.1"
                :controls="false" :placeholder="t('sim.spikesWeight')" :title="t('sim.spikesWeight')"
                class="sim-stim-num"
              />
              <div class="sim-note">{{ t('sim.spikesHint') }}</div>
              <div class="sim-note">{{ t('sim.spikesWeightHint') }}</div>
            </template>
          </template>
          <template v-if="stimConfig(input.name).type === 'nirdata'">
            <label class="sim-file-btn">
              <span>{{ stimConfig(input.name).nirFileName || t('sim.pickNirData') }}</span>
              <input
                type="file"
                accept=".h5,.hdf5,.nirdata"
                class="sim-file-input"
                :data-input-name="input.name"
                @change="(e) => onPickNirData(input, e)"
              />
            </label>
          </template>
          <el-input-number
            v-if="stimConfig(input.name).type === 'constant' || stimConfig(input.name).type === 'periodic'"
            v-model="stimConfig(input.name).value" size="small" :step="0.1" :controls="false"
            :placeholder="t('sim.stimValue')" class="sim-stim-num"
            :title="t('sim.stimValue')"
          />
          <el-input-number
            v-if="stimConfig(input.name).type === 'periodic'"
            v-model="stimConfig(input.name).every" size="small" :min="1" :step="1" :controls="false"
            :placeholder="t('sim.stimEvery')" class="sim-stim-num"
            :title="t('sim.stimEvery')"
          />
          <el-input-number
            v-if="stimConfig(input.name).type === 'periodic'"
            v-model="stimConfig(input.name).phase" size="small" :min="0" :step="1" :controls="false"
            :placeholder="t('sim.stimPhase')" class="sim-stim-num"
            :title="t('sim.stimPhase')"
          />
          <el-input-number
            v-if="stimConfig(input.name).type === 'poisson'"
            v-model="stimConfig(input.name).rate" size="small" :min="0" :step="1" :controls="false"
            :placeholder="t('sim.stimRateLabel')" class="sim-stim-num"
            :title="t('sim.stimRateLabel')"
          />
          <el-input
            v-if="stimConfig(input.name).type === 'rate'"
            v-model="stimConfig(input.name).rates" size="small"
            :placeholder="t('sim.stimRatesHint')" class="sim-stim-rates"
            :title="t('sim.stimRatesHint')"
          />
          <el-input-number
            v-if="stimConfig(input.name).type === 'poisson' || stimConfig(input.name).type === 'rate'"
            v-model="stimConfig(input.name).seed" size="small" :step="1" :controls="false"
            :placeholder="t('sim.stimSeed')" class="sim-stim-num"
            :title="t('sim.stimSeed')"
          />
        </div>
      </div>

      <!-- 后端多选（来自 capabilities；未安装的禁选） -->
      <div class="sim-stim-title">{{ t('sim.pickBackends') }}</div>
      <div v-if="installedBackends.length === 0" class="sim-hint">{{ t('sim.backendsNone') }}</div>
      <el-checkbox-group v-else v-model="selectedBackends" class="sim-backend-picks">
        <el-checkbox
          v-for="b in installedBackends"
          :key="b.name"
          :label="b.name"
          class="sim-backend-pick"
          :title="backendMetaText(b)"
        >{{ b.name }}</el-checkbox>
      </el-checkbox-group>

      <!-- 运行按钮 -->
      <div class="sim-run">
        <el-button
          size="small" type="primary" plain
          :loading="runningLocal"
          @click="onRunLocal"
        >{{ t('sim.runLocal') }}</el-button>
        <el-button
          v-if="runningLocal"
          size="small" type="danger" plain
          @click="onCancelLocal"
        >{{ t('common.cancel') }}</el-button>
        <el-button
          size="small" type="primary"
          :loading="runningBackend"
          :disabled="status !== 'online' || selectedBackends.length === 0"
          :title="status !== 'online' ? t('sim.needConnect') : (selectedBackends.length === 0 ? t('sim.pickBackend') : '')"
          @click="onRunBackends"
        >{{ t('sim.runBackends') }}</el-button>
        <el-button
          v-if="runningBackend"
          size="small" type="danger" plain
          @click="onCancelBackends"
        >{{ t('common.cancel') }}</el-button>
      </div>
      <div v-if="workerFallback" class="sim-note">{{ t('sim.workerFallback') }}</div>

      <!-- 记录下载（本页运行完成后可用） -->
      <div v-if="localResult" class="sim-exports">
        <el-button size="small" @click="downloadNirData">{{ t('sim.downloadNirData') }}</el-button>
        <el-button size="small" @click="downloadTsv">{{ t('sim.downloadTsv') }}</el-button>
        <!-- 导出为 NWB：模块由下载线提供（io/nwbExportClient.js），缺失/服务不支持时
             只提示不报错；文件名 <文档名去扩展名>_<后端>.nwb -->
        <el-button size="small" :loading="exportingNwb" @click="onExportNwb">{{ t('sim.exportNwb') }}</el-button>
      </div>

      <!-- 后端运行提示：框架假设的步长与请求不一致（时间轴不可直接对比）、执行路径回退说明 -->
      <el-alert
        v-for="(n, i) in backendNotes"
        :key="`note:${n.backend}:${i}`"
        :title="n.title"
        :description="noteDetail(n)"
        :type="n.mismatch ? 'warning' : 'info'"
        :closable="!n.mismatch"
        show-icon
        class="sim-alert"
        @close="backendNotes.splice(i, 1)"
      />

      <!-- 错误提示（el-alert 列表，逐条可关） -->
      <el-alert
        v-for="(err, i) in errors"
        :key="`${err.kind}:${i}`"
        :title="errorText(err)"
        type="error"
        closable
        class="sim-alert"
        @close="errors.splice(i, 1)"
      />

      <!-- 探针图（选中节点同步自画布） -->
      <ProbeView :result="localResult" :node-name="selectedName" class="sim-probe" />

      <!-- 后端对比表（参考 = 本页 JS 引擎结果） -->
      <BackendCompare
        :local-result="localResult"
        :backend-runs="backendRuns"
        :threshold="threshold"
        @update:threshold="(v) => $emit('update:threshold', v)"
      />

      <!-- 画布着色图例 -->
      <div class="sim-legend">
        <span class="sim-legend-item"><span class="sim-legend-cool"></span>→<span class="sim-legend-hot"></span>{{ t('sim.rateLegend') }}</span>
        <span class="sim-legend-item"><span class="sim-legend-diff"></span>{{ t('sim.diffLegend') }}</span>
      </div>
    </template>
  </div>
</template>

<script>
/**
 * SimPanel：仿真能力面板（连接本机服务、配置刺激、本页 JS 引擎与所选后端运行、
 * 探针图与多后端对比）。运行结果经事件上报 App（App 持有结果并喂画布着色）；
 * 本组件只持有运行配置与错误展示，不保存结果。
 *
 * 引擎接入：按冻结契约静态引入 src/core/sim/index.js（runSimulation 与刺激生成器
 * constant/periodic/poisson/rate），与本应用一起打包。
 *
 * 分层轮说明：连接状态/服务客户端/导出 NWB 改经 simulationService（App 层 provide，
 * NwbView 的"从仿真导入"同走这一个服务）；当前文档与文件名经 documentService；
 * 真实放电刺激（spikes）经 stimulusService 生成（桥 1 适配在 src/app/bridges/
 * nwbToStimulus.js）——本面板不知道 NWB 的存在，也不直接引 io/nwbExportClient。
 */
import { ref, reactive, computed, watch, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { ChevronsRight } from 'lucide-vue-next'
import { t, tOr, tServer } from '../../i18n/index.js'
import { constant, periodic, poisson, rate, encodeNirData, parseNirData, SimError } from '../../core/sim/index.js'
import { startSimTask } from '../../core/sim/worker/simWorkerClient.js'
import { getBackend, inputNodesOf, collectNodes } from '../../io/nirIO.js'
import { useService } from '../../app/context.js'
import ProbeView from './ProbeView.vue'
import BackendCompare from './BackendCompare.vue'

export default {
  name: 'SimPanel',
  components: { ProbeView, BackendCompare, ChevronsRight },
  props: {
    // 是否嵌入右侧标签栏（RightDock）
    embedded: { type: Boolean, default: false },
    // 本页参考结果（JS 引擎）
    localResult: { type: Object, default: null },
    // 各后端结果 [{ backend, result }]
    backendRuns: { type: Array, default: () => [] },
    // 探针节点名（画布选中同步）
    selectedName: { type: String, default: '' },
    // 偏差阈值（BackendCompare 与画布虚线框共用，状态在 App 层）
    threshold: { type: Number, default: 1e-3 },
  },
  emits: ['fold', 'local-result', 'backend-run', 'update:threshold', 'control-state'],
  setup(props, { emit }) {
    // ---- 服务取用（App 装配；接口见 src/app/services/*.js）----
    const documentService = useService('document')
    const simulation = useService('simulation')
    const stimulus = useService('stimulus')
    // 文档与文件名（ref 原样解构，模板里自动解包，用法与原 props 一致）
    const doc = documentService.doc
    const fileName = documentService.fileName
    // 连接状态/版本/能力清单/客户端（ref 原样解构，模板用法与原 props 一致）
    const { status, serverVersion, backends, client, connect, disconnect, run, exportNwb } = simulation
    // 真实放电刺激源（桥 1 的窄接口；null = 没有可用源）
    const nwbSource = stimulus.source

    // ---- 连接区草稿 ----
    // 本机服务用 --static 托管网页时会给出 http://127.0.0.1:端口/spikevis/#token=xxx 的地址：
    // 令牌放在 URL 片段里（不会发给服务器），这里读出来预填并自动连接；此时服务地址
    // 就是页面自己的源（同源访问，没有跨源问题）
    const hashToken = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('token') || ''
    const baseUrl = ref(hashToken && window.location.port ? window.location.origin : 'http://127.0.0.1:8765')
    const token = ref(hashToken)
    const onConnect = () => connect({ baseUrl: baseUrl.value, token: token.value })
    // 带 URL 令牌时立即触发连接（同步把 status 置为 connecting，避免首帧闪出离线提示条）
    if (hashToken) onConnect()

    // ---- 运行配置 ----
    const dt = ref(1e-3)
    const steps = ref(100)
    const DEFAULT_SEED = 20261130

    // 文档里的 Input 端口（刺激行按它生成；doc 变化时重建）
    const inputList = computed(() => (doc.value ? inputNodesOf(doc.value) : []))

    // 每行刺激配置（键 = Input 节点名；新出现的 Input 补默认值，已有的保留）
    const stimConfigs = reactive({})
    const defaultStimConfig = () => ({
      type: 'constant',
      value: 1,
      every: 10,
      phase: 0,
      rate: 200, // Hz
      rates: '10',
      seed: DEFAULT_SEED,
      nirData: null,
      nirSteps: 0,
      nirFileName: '',
      spikeUnits: [], // 选中的 NWB 单元行号（按选择顺序填入输入通道）
      spikeT0: 0, // 时间窗起点（秒）
      spikeWeight: 1, // 每通道电流权重（脉冲 0/1 → 电流幅值）
    })
    watch(inputList, (list) => {
      const seen = new Set()
      for (const input of list) {
        seen.add(input.name)
        if (!(input.name in stimConfigs)) stimConfigs[input.name] = defaultStimConfig()
      }
      // 删掉的 Input 清掉旧配置
      for (const key of Object.keys(stimConfigs)) {
        if (!seen.has(key)) delete stimConfigs[key]
      }
    }, { immediate: true })
    // 模板里取单行配置（watch immediate 保证已存在）
    const stimConfig = (name) => stimConfigs[name] || defaultStimConfig()

    // ---- 来自 NWB 放电（spikes 刺激；经 stimulusService 生成，本面板不见 NWB）----
    // 单元下拉的显示名：行号 : 单元 id（与 NWB 线单元列表同口径）
    const unitOptionLabel = (row) => `${row + 1}: ${nwbSource.value ? nwbSource.value.unitIds[row] : ''}`
    // 默认选前 N 个单元（N = 输入通道数，不足则全选）；只在没选过时预填
    const defaultSpikeUnits = (src, n) => {
      const count = Math.max(0, Math.min(Number(n) || 0, src.unitsCount))
      const rows = []
      for (let r = 0; r < count; r += 1) rows.push(r)
      return rows
    }
    // 切刺激类型时预填默认单元（保持用户已选清单不动）
    const onStimTypeChange = (input, val) => {
      if (val === 'spikes' && nwbSource.value) {
        const cfg = stimConfig(input.name)
        if (!Array.isArray(cfg.spikeUnits) || cfg.spikeUnits.length === 0) {
          cfg.spikeUnits = defaultSpikeUnits(nwbSource.value, input.n)
        }
      }
    }
    // 刺激源可用/更换时，已处于 spikes 类型的行补默认单元
    watch(nwbSource, (src) => {
      if (!src) return
      for (const input of inputList.value) {
        const cfg = stimConfig(input.name)
        if (cfg.type === 'spikes' && (!Array.isArray(cfg.spikeUnits) || cfg.spikeUnits.length === 0)) {
          cfg.spikeUnits = defaultSpikeUnits(src, input.n)
        }
      }
    }, { immediate: true })

    // ---- 后端多选 ----
    const selectedBackends = ref([])
    const showBackendDetails = ref(false)
    const installedBackends = computed(() => backends.value.filter((b) => b && b.installed))
    // 能力清单刷新后，把已不在清单里的勾选清掉
    watch(installedBackends, (list) => {
      const names = new Set(list.map((b) => b.name))
      selectedBackends.value = selectedBackends.value.filter((n) => names.has(n))
    })

    // ---- 运行中标志与错误提示 ----
    const runningLocal = ref(false)
    const runningBackend = ref(false)
    let cancelBackendRequested = false
    // 同步运行状态与已选后端数到顶栏主按钮
    watch(
      [runningLocal, runningBackend, () => selectedBackends.value.length, status],
      () => {
        emit('control-state', {
          runningLocal: runningLocal.value,
          runningBackend: runningBackend.value,
          selectedBackendsCount: selectedBackends.value.length,
          online: status.value === 'online',
        })
      },
      { immediate: true }
    )
    // 各后端本次运行的提示（步长不一致 / 执行路径回退说明），重跑该后端时替换
    const backendNotes = ref([])
    const workerFallback = ref(false)
    let activeLocalTask = null
    // errors: [{ kind: 'connect'|'local'|'backend', backend?, code, message }]
    const errors = reactive([])
    const errorText = (err) => {
      // 服务端错误带 message_code（机器码）时按当前语言渲染整句；
      // 旧服务/第三方插件没有码时回退 sim.error.<code> + 原文
      const label = err.messageCode
        ? tServer(err.messageCode, err.messageParams, null)
        : null
      const prefix = err.kind === 'backend' && err.backend ? `[${err.backend}] ` : ''
      if (label) return `${prefix}${label}`
      const fallback = tOr(`sim.error.${err.code}`, t('sim.error.generic'))
      return `${prefix}${fallback}${err.message ? ': ' + err.message : ''}`
    }
    // 后端能力说明（capabilities meta）：有机器码按当前语言渲染，没有回退原文
    const backendMetaText = (b) => tServer(b.note_code || (b.meta && b.meta.note_code), b.note_params || (b.meta && b.meta.note_params), b.notes || (b.meta && b.meta.notes) || '')
    // 执行说明卡正文：结构化条目（noteCode + rawNotes）按当前语言渲染；
    // 旧形态条目（只有 detail 字符串）原样显示
    const noteDetail = (n) => (
      'noteCode' in n
        ? tServer(n.noteCode, n.noteParams, n.rawNotes || '')
        : (n.detail || '')
    )
    const clearErrors = (kind) => {
      for (let i = errors.length - 1; i >= 0; i -= 1) {
        if (errors[i].kind === kind) errors.splice(i, 1)
      }
    }

    // ---- 刺激数据生成（引擎的生成器按冻结契约调用） ----
    const parseRates = (text, n, name) => {
      const parts = String(text || '').split(/[,;\s]+/).map((s) => s.trim()).filter((s) => s !== '').map(Number)
      if (parts.some((x) => !Number.isFinite(x))) {
        throw new Error(t('sim.badRates', { name }))
      }
      if (parts.length === 1) return new Array(n).fill(parts[0])
      if (parts.length !== n) {
        throw new Error(t('sim.badRatesCount', { name, got: parts.length, n }))
      }
      return parts
    }
    /** 从解析后的 NIRGraphData 里找匹配的 TimeGriddedData（优先同名节点，否则首个） */
    const pickTimeGridded = (parsed, preferName) => {
      const candidates = []
      const walk = (node, prefix) => {
        if (!node) return
        if (node.type === 'NIRGraphData' && node.nodes) {
          for (const [k, v] of Object.entries(node.nodes)) {
            walk(v, prefix ? `${prefix}.${k}` : k)
          }
        } else if (node.type === 'NIRNodeData' && node.observables) {
          const obs = node.observables.output || Object.values(node.observables).find((o) => o && o.type === 'TimeGriddedData')
          if (obs && obs.type === 'TimeGriddedData') {
            candidates.push({ name: prefix, obs })
          }
        }
      }
      walk(parsed, '')
      const exact = candidates.find((c) => c.name === preferName)
      return exact ? exact.obs : (candidates[0] ? candidates[0].obs : null)
    }

    const onPickNirData = async (input, event) => {
      const file = event.target && event.target.files ? event.target.files[0] : null
      if (event.target) event.target.value = ''
      if (!file) return
      clearErrors('local')
      try {
        const bytes = new Uint8Array(await file.arrayBuffer())
        const backend = await getBackend()
        const parsed = await parseNirData(backend, bytes)
        const obs = pickTimeGridded(parsed, input.name)
        if (!obs || !Array.isArray(obs.shape) || obs.shape.length !== 3 || obs.shape[0] !== 1) {
          throw new SimError('bad-input', t('sim.nirDataBadShape'))
        }
        const [, T, N] = obs.shape
        if (N !== input.n) {
          throw new SimError('bad-input', t('sim.nirDataNeuronMismatch', { got: N, expected: input.n }))
        }
        const cfg = stimConfig(input.name)
        cfg.nirData = Float32Array.from(obs.data)
        cfg.nirSteps = T
        cfg.nirFileName = file.name
        steps.value = T
        if (Number.isFinite(obs.dt) && obs.dt > 0) dt.value = obs.dt
      } catch (e) {
        errors.push({ kind: 'local', code: (e && e.code) || 'bad-input', message: (e && e.message) || '' })
      }
    }

    const buildInputs = () => {
      const inputs = {}
      for (const input of inputList.value) {
        const cfg = stimConfig(input.name)
        const n = input.n
        if (cfg.type === 'constant') {
          inputs[input.name] = constant({ steps: steps.value, n, value: Number(cfg.value) })
        } else if (cfg.type === 'periodic') {
          inputs[input.name] = periodic({ steps: steps.value, n, every: Number(cfg.every), value: Number(cfg.value), phase: Number(cfg.phase) })
        } else if (cfg.type === 'poisson') {
          // rate 的单位是 Hz：生成器的概率 = rate·dt，必须把当前步长传进去（不传时 dt=1，
          // 概率被钳到 1，等于恒定 1 的刺激——各后端自然毫无差异）
          inputs[input.name] = poisson({ steps: steps.value, n, rate: Number(cfg.rate), seed: Number(cfg.seed), dt: Number(dt.value) })
        } else if (cfg.type === 'nirdata') {
          if (!cfg.nirData) throw new SimError('bad-input', t('sim.nirDataMissing', { name: input.name }))
          const needed = Number(steps.value) * n
          if (cfg.nirData.length < needed) {
            throw new SimError('bad-input', t('sim.nirDataTooShort', { got: cfg.nirSteps, need: steps.value }))
          }
          inputs[input.name] = cfg.nirData.length === needed ? cfg.nirData : cfg.nirData.subarray(0, needed)
        } else if (cfg.type === 'spikes') {
          // 真实放电：与 nirdata 同一条管线——生成 Float32Array 后原样进 inputs
          // （桥 1 适配：分箱与校验在 src/app/bridges/nwbToStimulus.js，错误码/文案不变）
          inputs[input.name] = stimulus.buildSpikeStimulus({
            inputName: input.name,
            channels: n,
            unitRows: cfg.spikeUnits,
            dt: Number(dt.value),
            steps: Number(steps.value),
            t0: Number(cfg.spikeT0),
            weight: Number(cfg.spikeWeight),
          })
        } else {
          inputs[input.name] = rate({ steps: steps.value, n, rates: parseRates(cfg.rates, n, input.name), seed: Number(cfg.seed) })
        }
      }
      return inputs
    }

    // 探针清单：文档里全部节点名（引擎按名记录；子图内部节点带点号前缀，
    // 与引擎 flattenGraph 的展平命名一致）
    const probeNames = () => (doc.value ? collectNodes(doc.value).map((n) => n.name) : [])

    // ---- 在本页运行（module worker 包装，带取消；worker 失败回落主线程） ----
    const onRunLocal = async () => {
      clearErrors('local')
      workerFallback.value = false
      runningLocal.value = true
      try {
        const inputs = buildInputs()
        const task = startSimTask(doc.value, {
          dt: Number(dt.value),
          steps: Number(steps.value),
          inputs,
          probes: probeNames(),
        })
        activeLocalTask = task
        const { result, fallback } = await task.promise
        workerFallback.value = !!fallback
        emit('local-result', result)
      } catch (e) {
        if (!e || e.code !== 'cancelled') {
          errors.push({ kind: 'local', code: (e && e.code) || 'local-failed', message: (e && e.message) || '' })
        }
      } finally {
        activeLocalTask = null
        runningLocal.value = false
      }
    }

    const onCancelLocal = () => {
      if (activeLocalTask) activeLocalTask.cancel()
    }

    const triggerDownload = (blob, name) => {
      const link = document.createElement('a')
      link.download = name
      link.href = URL.createObjectURL(blob)
      link.click()
      URL.revokeObjectURL(link.href)
    }

    const downloadNirData = async () => {
      if (!props.localResult || !props.localResult.records) return
      try {
        const backend = await getBackend()
        const bytes = await encodeNirData(backend, props.localResult.records, {
          dt: props.localResult.dt,
          graph: doc.value ? doc.value.graph : undefined,
        })
        triggerDownload(new Blob([bytes], { type: 'application/x-hdf5' }), 'simulation.nirdata.h5')
      } catch (e) {
        errors.push({ kind: 'local', code: (e && e.code) || 'local-failed', message: (e && e.message) || '' })
      }
    }

    const downloadTsv = () => {
      if (!props.localResult || !props.localResult.records) return
      const stepsCount = props.localResult.steps || 0
      const entries = Object.entries(props.localResult.records)
      const cols = ['step']
      const meta = []
      for (const [name, rec] of entries) {
        if (!rec || !rec.output) continue
        const n = stepsCount > 0 ? Math.floor(rec.output.length / stepsCount) : 0
        for (let c = 0; c < n; c += 1) cols.push(`${name}[${c}]`)
        meta.push({ output: rec.output, n })
      }
      const lines = [cols.join('\t')]
      for (let s = 0; s < stepsCount; s += 1) {
        const row = [String(s)]
        for (const m of meta) {
          const base = s * m.n
          for (let c = 0; c < m.n; c += 1) row.push(String(m.output[base + c]))
        }
        lines.push(row.join('\t'))
      }
      triggerDownload(new Blob([lines.join('\n') + '\n'], { type: 'text/tab-separated-values;charset=utf-8' }), 'simulation.tsv')
    }

    // ---- 导出为 NWB（经 simulationService；桥 2 客户端在 App 层服务里）----
    // 服务不支持导出等失败统一给一条提示，绝不让面板报错。参数与 run 同形。
    const exportingNwb = ref(false)
    const onExportNwb = async () => {
      if (!client.value) {
        ElMessage.warning(t('sim.needConnect'))
        return
      }
      const backend = selectedBackends.value[0]
      if (!backend) {
        ElMessage.warning(t('sim.pickBackend'))
        return
      }
      exportingNwb.value = true
      try {
        const bytes = await exportNwb(doc.value, {
          backend,
          dt: Number(dt.value),
          steps: Number(steps.value),
          inputs: buildInputs(),
          // 没选探针时导出全图（服务端缺省只写 Output 节点，末级是线性层时没有可写的单元）
          probes: probeNames().length ? probeNames() : ['*'],
        })
        const base = (fileName.value || 'simulation').replace(/\.[^.]*$/, '')
        triggerDownload(new Blob([bytes], { type: 'application/x-hdf5' }), `${base}_${backend}.nwb`)
      } catch (e) {
        console.error('[sim] NWB 导出不可用:', e)
        ElMessage.warning(t('sim.exportNwbUnavailable'))
      } finally {
        exportingNwb.value = false
      }
    }

    // ---- 在所选后端运行（本机服务；多后端逐个跑，互不影响，支持中途取消） ----
    const onCancelBackends = () => {
      cancelBackendRequested = true
    }
    const onRunBackends = async () => {
      if (selectedBackends.value.length === 0) {
        ElMessage.warning(t('sim.pickBackend'))
        return
      }
      clearErrors('backend')
      backendNotes.value = backendNotes.value.filter((n) => !selectedBackends.value.includes(n.backend))
      cancelBackendRequested = false
      runningBackend.value = true
      try {
        const inputs = buildInputs()
        for (const backend of selectedBackends.value) {
          if (cancelBackendRequested) break
          try {
            const result = await run(doc.value, {
              backend,
              dt: Number(dt.value),
              steps: Number(steps.value),
              inputs,
              probes: probeNames(),
            })
            if (cancelBackendRequested) break
            emit('backend-run', { backend, result })
            if (result && (result.notes || result.noteCode)) {
              // 结构化存机器码 + 原文，渲染时按当前语言出文案（切语言即刷新）
              backendNotes.value.push({
                backend,
                mismatch: false,
                title: t('sim.backendNote', { backend }),
                noteCode: result.noteCode || null,
                noteParams: result.noteParams || null,
                rawNotes: result.notes || '',
              })
            }
          } catch (e) {
            if (!cancelBackendRequested) {
              errors.push({ kind: 'backend', backend, code: (e && e.code) || 'run-failed', message: (e && e.message) || '' })
            }
          }
        }
      } catch (e) {
        // 刺激生成本身失败（参数非法等）：与后端无关，归入 backend 组提示
        errors.push({ kind: 'backend', backend: '', code: (e && e.code) || 'bad-params', message: (e && e.message) || '' })
      } finally {
        cancelBackendRequested = false
        runningBackend.value = false
      }
    }

    // 状态文字
    const statusText = computed(() => {
      const map = {
        off: t('sim.statusOff'),
        connecting: t('sim.statusConnecting'),
        online: t('sim.statusOnline'),
        'bad-token': t('sim.statusBadToken'),
        offline: t('sim.statusOffline'),
      }
      return map[status.value] || t('sim.statusOff')
    })

    return {
      baseUrl,
      token,
      onConnect,
      disconnect,
      // 服务状态（原 props，现经 simulationService/documentService；模板用法不变）
      status,
      serverVersion,
      backends,
      client,
      doc,
      fileName,
      nwbSource,
      dt,
      steps,
      inputList,
      stimConfig,
      selectedBackends,
      showBackendDetails,
      backendNotes,
      installedBackends,
      runningLocal,
      runningBackend,
      workerFallback,
      errors,
      errorText,
      backendMetaText,
      noteDetail,
      onPickNirData,
      onStimTypeChange,
      unitOptionLabel,
      onRunLocal,
      onCancelLocal,
      downloadNirData,
      downloadTsv,
      onExportNwb,
      exportingNwb,
      onRunBackends,
      onCancelBackends,
      statusText,
      t,
    }
  },
}
</script>

<style scoped>
.sim-panel {
  position: absolute;
  top: 0;
  right: 0;
  bottom: 0;
  width: 380px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 14px 16px;
  overflow-y: auto;
  background: var(--sv-bg-panel);
  border-left: 1px solid var(--sv-border-strong);
  box-shadow: var(--sv-shadow-panel);
  /* 低于顶部浮层 1400、顶栏 1500，高于节点侧栏 1000 */
  z-index: 1350;
}

.sim-panel.is-embedded {
  position: static;
  top: auto;
  right: auto;
  bottom: auto;
  width: 100%;
  background: transparent;
  border-left: none;
  box-shadow: none;
  z-index: auto;
  padding: 12px 14px 20px;
  overflow-y: visible;
}

.sim-cap-summary {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.sim-cap-toggle {
  border: 1px solid var(--sv-border);
  border-radius: 6px;
  background: rgba(255, 255, 255, 0.04);
  color: var(--sv-primary-hover);
  font-family: var(--sv-font);
  font-size: 11px;
  padding: 1px 8px;
  cursor: pointer;
}

.sim-cap-toggle:hover {
  border-color: var(--sv-primary);
  background: rgba(11, 140, 233, 0.14);
}

.sim-cap-list {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 10px;
  padding: 6px 8px;
  border-radius: var(--sv-radius-sm);
  background: rgba(255, 255, 255, 0.02);
  border: 1px solid var(--sv-border-weak);
}

.sim-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.sim-title {
  font-size: 14px;
  font-weight: 700;
  color: var(--sv-text-primary);
}

.sim-fold {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  background: transparent;
  border: 1px solid transparent;
  border-radius: var(--sv-radius-sm);
  cursor: pointer;
  color: var(--sv-text-secondary);
}

.sim-fold:hover {
  background: var(--sv-bg-node-hover);
  color: var(--sv-text-primary);
}

.sim-section-title {
  margin-top: 4px;
  font-size: 12px;
  font-weight: 600;
  color: var(--sv-text-secondary);
  border-bottom: 1px solid var(--sv-border-weak);
  padding-bottom: 4px;
}

.sim-hint {
  font-size: 12px;
  color: var(--sv-text-muted, var(--sv-text-secondary));
}

.sim-note {
  font-size: 12px;
  color: var(--sv-text-secondary);
  word-break: break-all;
}

.sim-cmd {
  font-family: var(--sv-font-mono);
  font-size: 12px;
  color: var(--sv-primary-hover);
  background: var(--sv-bg-input);
  border-radius: var(--sv-radius-sm);
  padding: 1px 6px;
}

.sim-row {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.sim-label {
  flex: none;
  width: 96px;
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.sim-conn-url,
.sim-conn-token {
  flex: 1 1 auto;
  min-width: 0;
}

.sim-conn-actions {
  justify-content: flex-start;
  flex-wrap: wrap;
}

.sim-status {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: var(--sv-text-secondary);
  flex: none;
}

.sim-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--sv-border-strong);
}

.sim-status.is-online .sim-status-dot {
  background: var(--sv-success);
}

.sim-status.is-connecting .sim-status-dot {
  background: var(--sv-warning);
}

.sim-status.is-bad-token .sim-status-dot,
.sim-status.is-offline .sim-status-dot {
  background: var(--sv-danger);
}

.sim-status.is-online {
  color: var(--sv-success-bright);
}

.sim-status.is-bad-token,
.sim-status.is-offline {
  color: var(--sv-danger);
}

.sim-backend-cap {
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.sim-cap-title {
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.sim-cap-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
}

.sim-cap-name {
  font-family: var(--sv-font-mono);
  color: var(--sv-text-regular);
}

.sim-cap-tag {
  font-size: 11px;
  border-radius: 999px;
  padding: 0 8px;
  border: 1px solid transparent;
}

.sim-cap-tag.is-ok {
  color: var(--sv-success-bright);
  border-color: var(--sv-success);
}

.sim-exports {
  display: flex;
  gap: 8px;
  margin-top: 8px;
  flex-wrap: wrap;
}

.sim-file-btn {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  font-size: 12px;
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  background: var(--sv-bg-input);
  color: var(--sv-text-regular);
  cursor: pointer;
  max-width: 150px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.sim-file-btn:hover {
  border-color: var(--sv-accent);
  color: var(--sv-accent);
}

.sim-file-input {
  display: none;
}

.sim-cap-tag.is-missing {
  color: var(--sv-text-muted, var(--sv-text-secondary));
  border-color: var(--sv-border-strong);
}

.sim-stim-title {
  margin-top: 4px;
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.sim-stim {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 6px 8px;
  border: 1px solid var(--sv-border-weak);
  border-radius: var(--sv-radius-sm);
}

.sim-stim-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  min-width: 0;
}

.sim-stim-name {
  font-family: var(--sv-font-mono);
  font-size: 12px;
  color: var(--sv-text-primary);
  word-break: break-all;
  min-width: 0;
}

.sim-stim-shape {
  flex: none;
  font-size: 11px;
  color: var(--sv-text-muted, var(--sv-text-secondary));
}

.sim-stim-params {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.sim-stim-type {
  width: 108px;
}

.sim-stim-num {
  width: 92px;
}

.sim-stim-rates {
  flex: 1 1 120px;
  min-width: 120px;
}

/* NWB 单元多选：独占一行（选中标签多时不挤参数行） */
.sim-stim-units {
  flex: 1 1 100%;
  min-width: 0;
}

.sim-backend-picks {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
}

.sim-backend-pick {
  margin-right: 10px;
}

.sim-run {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.sim-alert {
  --el-alert-font-size: 12px;
}

/* 执行说明可能很长（各框架的离散化方式与限制），面板又窄：允许换行，不省略 */
.sim-alert :deep(.el-alert__title) {
  white-space: normal;
  overflow: visible;
  text-overflow: clip;
  word-break: break-word;
}

.sim-probe {
  margin-top: 4px;
}

.sim-legend {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin-top: 2px;
}

.sim-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  color: var(--sv-text-muted, var(--sv-text-secondary));
}

.sim-legend-cool {
  width: 12px;
  height: 4px;
  border-radius: 2px;
  background: hsl(220, 72%, 60%);
}

.sim-legend-hot {
  width: 12px;
  height: 4px;
  border-radius: 2px;
  background: hsl(0, 72%, 60%);
}

.sim-legend-diff {
  width: 14px;
  height: 8px;
  border: 2px dashed var(--sv-danger);
  border-radius: 2px;
}
</style>
