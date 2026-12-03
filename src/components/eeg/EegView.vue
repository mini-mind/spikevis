<template>
  <div class="eeg-view">
    <!-- ===== 空态：未打开文件（模式对齐 NwbView：drop 交 App 层窗口级统一路由，
         这里只做拖入高亮；打开按钮上报原始 File 给 App 按类型选路）===== -->
    <div
      v-if="!sessionRaw"
      class="ev-empty"
      :class="{ 'is-dragover': dragover }"
      @dragover.prevent="dragover = true"
      @dragleave="dragover = false"
    >
      <div class="ev-empty-content">
        <div class="ev-logo">
          <span class="ev-logo-text">Spike</span>
          <span class="ev-logo-dot">●</span>
          <span class="ev-logo-text">Vis</span>
        </div>
        <h2 class="ev-subtitle">{{ t('eeg.app.subtitle') }}</h2>
        <button class="ev-open-button" :disabled="loading" @click="openFileBrowser">
          {{ t('eeg.dropOpen') }}
        </button>
        <div class="ev-hint">{{ t('eeg.dropHint') }}</div>
        <div class="ev-hint ev-hint-strong">{{ t('eeg.dropPrivacy') }}</div>
        <div class="ev-hint">{{ t('eeg.dropLimit') }}</div>
        <!-- 支持的格式信息卡：与 NwbView 空态同款，已支持 + 规划中两行 -->
        <div class="ev-formats">
          <div class="ev-formats-title">{{ t('formats.title') }}</div>
          <div class="ev-formats-list">{{ t('formats.list') }}</div>
          <div class="ev-formats-planned">
            <span>{{ t('formats.planned') }}</span>
            <span class="ev-formats-tag">{{ t('formats.plannedTag') }}</span>
          </div>
          <div class="ev-formats-note">{{ t('formats.dropNote') }}</div>
        </div>
        <div v-if="loading" class="ev-loading">{{ t('eeg.parsing') }}</div>
      </div>
      <input
        ref="fileInput"
        type="file"
        accept=".nir,.nwb,.hdf5,.h5,.edf,.bdf,.rec,.onnx"
        style="display: none"
        @change="onFileSelect"
      />
    </div>

    <!-- ===== 已打开：状态条 + 控件行 + 波形主视图 + 事件侧栏 ===== -->
    <div v-else class="ev-loaded">
      <div class="ev-status">
        <span class="ev-status-file">{{ fileName }}</span>
        <span class="ev-status-meta">{{ t('eeg.statusMeta', { channels: signals.length, duration: fmtS(durationS) }) }}</span>
        <span v-if="rateRange" class="ev-status-rate">{{ t('eeg.statusRate', { lo: rateRange.lo, hi: rateRange.hi }) }}</span>
        <span class="ev-status-window">{{ t('eeg.statusWindow', { a: fmtS(winStartS), b: fmtS(winEndS) }) }}</span>
        <span v-if="decimStride > 1" class="ev-status-decim">{{ t('eeg.decimHint', { n: fmtInt(windowPoints) }) }}</span>
        <span
          v-if="filterActive"
          class="ev-status-filtered"
          data-testid="eeg-filter-badge"
          :title="t('eeg.filterDisplayOnly')"
        >
          {{ filterBadgeText }}
        </span>
      </div>

      <div class="ev-controls">
        <span class="ev-ctrl-label">{{ t('eeg.windowWidth') }}</span>
        <el-select v-model="windowS" class="ev-ctrl-window" size="small">
          <el-option v-for="w in WINDOW_PRESETS" :key="w" :label="`${w}s`" :value="w" />
        </el-select>
        <span class="ev-ctrl-label">{{ t('eeg.sensitivity') }}</span>
        <el-input-number v-model="sensitivity" :min="1" :max="5000" :step="10" size="small" class="ev-ctrl-sens" />
        <span class="ev-ctrl-unit">{{ t('eeg.sensitivityUnit') }}</span>
        <el-checkbox v-model="polarityFlip" size="small">{{ t('eeg.polarity') }}</el-checkbox>
        <el-button size="small" @click="pagePrev">{{ t('eeg.pagePrev') }}</el-button>
        <el-button size="small" @click="pageNext">{{ t('eeg.pageNext') }}</el-button>
        <span class="ev-ctrl-sep" aria-hidden="true" />
        <span class="ev-ctrl-label">{{ t('eeg.filterBandpass') }}</span>
        <el-input-number
          v-model="filterLowHz"
          :min="0"
          :max="500"
          :step="0.5"
          :precision="1"
          :controls="false"
          :value-on-clear="null"
          size="small"
          class="ev-ctrl-hz"
          data-testid="eeg-filter-low"
          :placeholder="t('eeg.filterLowPlaceholder')"
          :aria-label="t('eeg.filterLow')"
        />
        <span class="ev-ctrl-dash">–</span>
        <el-input-number
          v-model="filterHighHz"
          :min="0"
          :max="2000"
          :step="1"
          :precision="1"
          :controls="false"
          :value-on-clear="null"
          size="small"
          class="ev-ctrl-hz"
          data-testid="eeg-filter-high"
          :placeholder="t('eeg.filterHighPlaceholder')"
          :aria-label="t('eeg.filterHigh')"
        />
        <span class="ev-ctrl-unit">Hz</span>
        <span class="ev-ctrl-label">{{ t('eeg.filterNotch') }}</span>
        <el-select
          v-model="filterNotchHz"
          size="small"
          class="ev-ctrl-notch"
          data-testid="eeg-filter-notch"
          :aria-label="t('eeg.filterNotch')"
        >
          <el-option :label="t('eeg.filterNotchOff')" :value="0" />
          <el-option label="50 Hz" :value="50" />
          <el-option label="60 Hz" :value="60" />
        </el-select>
        <el-button
          size="small"
          :type="filterActive ? 'primary' : 'default'"
          data-testid="eeg-filter-apply"
          :title="t('eeg.filterDisplayOnly')"
          @click="applyFilter"
        >
          {{ t('eeg.filterApply') }}
        </el-button>
        <el-button
          size="small"
          :disabled="!filterActive"
          data-testid="eeg-filter-off"
          @click="disableFilter"
        >
          {{ t('eeg.filterOff') }}
        </el-button>
      </div>

      <div class="ev-columns">
        <WaveView
          ref="waveViewRef"
          :session="sessionRaw"
          :signals="signals"
          :duration-s="durationS"
          :win-start-s="winStartS"
          :window-s="windowS"
          :polarity-flip="polarityFlip"
          :sensitivity="sensitivity"
          :events="events"
          :annotations="annotations"
          :cursor-s="cursorS"
          :filter="appliedFilter"
          @navigate="onNavigate"
          @cursor="onCursor"
          @window-error="onWindowError"
          @decim="onDecim"
          @segment="onSegmentSelect"
          @remove-event="onRemoveEventNear"
        />
        <EventPanel
          :events="events"
          :annotations="annotations"
          :cursor-s="cursorS"
          :duration-s="durationS"
          @jump="jumpTo"
          @export="exportEvents"
          @import="openEventsImportBrowser"
        />
      </div>
      <input
        ref="eventsImportInput"
        data-testid="eeg-events-import-input"
        type="file"
        accept=".tsv,.txt,text/tab-separated-values,text/plain"
        style="display: none"
        @change="onEventsImportSelect"
      />
    </div>
  </div>
</template>

<script>
/**
 * EegView：EDF 线页壳（页壳契约对齐 NwbView）。
 *
 * 职责：
 *  - 空态（品牌 + 拖拽提示）与"已打开"布局（状态条 / 控件行 / WaveView / EventPanel）；
 *  - 打开逻辑自含：文件硬上限守卫（core LIMITS 1 GiB）-> EdfSession.open(blob，
 *    worker 模式) -> 错误码结构化文案（EdfOpenError.code -> eeg.* i18n 对应表）；
 *    纯注释文件（无数据信号）与记录时长 0 的文件明确报错不开（P2 报告注：纯注释
 *    文件记录时长为 0，窗口判定在 core 已处理，UI 层不开这类文件、不进波形路径）；
 *  - 状态条：文件名 / 信号数与时长 / 采样率范围 / 当前窗口位置 / 抽稀提示；
 *  - 会话生命周期：换文件先 close 旧会话（worker terminate），组件卸载再兜底；
 *    KeepAlive 保活（切走不丢会话，回来自动重画）；
 *  - 事件标注：eventStore（src/core/edf/eventStore.js，自含快照撤销栈）驱动
 *    事件轨与侧栏同步；1/2/3 在光标处插入 artifact/spike/mark（点事件），0 删光标
 *    附近最近事件，Ctrl+Z/Ctrl+Shift+Z 撤销重做（App 按 route 分派进来）；
 *  - 拖选打标：WaveView 波形区水平拖选时间段 -> 以"最近一次使用的标签"
 *    （1/2/3 更新记忆，初始"标记"）创建带时长事件；点击已有事件附近（±0.5s）
 *    或 Alt+点击删除该事件；
 *  - 视口快捷键：←/→ 时间窗滚动 1/10 屏、Shift+←/→ 整屏翻页、Home/End
 *    时间窗宽缩放一档（与控件行按钮同一语义）；
 *  - 导出（TSV 三列）：onset_s + duration_s + label ->
 *    Blob 下载 <原文件名>_events.tsv（duration 空串 = 点事件；不含 EDF+ 注释）；
 *    零标注先弹确认框；
 *  - label-state 上报（喂菜单的撤销/重做读数与导出可用态）；
 *  - 预打点（perfLog 头注释口径）：openMs（文件确认 -> meta 就绪 + 首窗请求）、
 *    eventMs（插删事件 -> 事件轨重绘 + 侧栏刷新完成回调）；firstFrameMs 与
 *    windowSwitchMs 在 WaveView 埋点。
 */
import { ref, shallowRef, computed, nextTick, onActivated, onBeforeUnmount } from 'vue';
import { ElMessage, ElMessageBox } from 'element-plus';
import {
  EdfSession,
  LIMITS,
  createEventStore,
  DEFAULT_REMOVE_TOLERANCE_S,
  FILTER_DEFAULTS,
  validateFilterConfig,
  designEegFilter,
  serializeEventsTsv,
  parseEventsTsv,
  countOutOfRangeEvents,
  EventsParseError,
  EVENTS_PARSE_ERROR_CODES,
} from '../../core/edf/index.js';
import { t, tLabel } from '../../i18n/index.js';
import WaveView from './WaveView.vue';
import EventPanel from './EventPanel.vue';
import { edfPerfLog } from '../perfLog.js';

/** 时间窗宽预设（秒/屏；超文件时长的档位由钳制兜住） */
const WINDOW_PRESETS = [1, 2, 5, 10, 20, 60, 120, 300];
/** 默认时间窗宽（秒/屏；超文件时长时钳到时长） */
const DEFAULT_WINDOW_S = 10;

/** 事件标签 -> 快捷键位（键位表在 src/io/keymaps.js 的 edf 组；1/2/3 顺序与 NwbView 对齐） */
export const EVENT_KEYS = { 1: 'artifact', 2: 'spike', 3: 'mark' };
/** 拖选打标默认标签（"最近一次使用的标签"记忆的初始值 = 标记） */
const DEFAULT_LAST_LABEL = 'mark';
/** 点击删事件的"附近"半径（秒；与 WaveView 的手势判定同值） */
const EVENT_CLICK_DELETE_TOLERANCE_S = 0.5;

export default {
  name: 'EegView',
  components: { WaveView, EventPanel },
  // request-open：空态"打开文件…"按钮选中的原始 File 上报给 App 统一路由；
  // label-state：eventStore 撤销/重做读数与有无文件状态上报（喂 AppTopBar 顶栏工具区 props）
  emits: ['label-state', 'request-open'],
  setup(props, { emit }) {
    const fileInput = ref(null);
    const eventsImportInput = ref(null);
    const waveViewRef = ref(null);
    // 会话对象不进深层响应式（Float32Array 进 reactive 代理会显著变慢）
    const sessionRaw = shallowRef(null);
    const fileName = ref('');
    const signals = ref([]); // 数据信号元数据（已滤注释通道）
    const durationS = ref(0);
    const annotations = ref([]); // EDF+ 注释（只读清单）
    const events = ref([]); // eventStore 当前快照的镜像（frozen 数组整体替换触发响应式）
    // 视口状态（唯一事实源在本页壳；WaveView 纯受控）
    const winStartS = ref(0);
    const windowS = ref(DEFAULT_WINDOW_S);
    const sensitivity = ref(50); // µV/格（一格 = 半行高）
    const polarityFlip = ref(false);
    const cursorS = ref(0);
    // 抽稀提示（WaveView 上报的显示口径）
    const decimStride = ref(1);
    const windowPoints = ref(0);
    // 波形显示滤波（默认关闭；输入栏预填常用 EEG 参数，点"应用滤波"才生效）
    const filterLowHz = ref(FILTER_DEFAULTS.lowHz);
    const filterHighHz = ref(FILTER_DEFAULTS.highHz);
    const filterNotchHz = ref(FILTER_DEFAULTS.notchHz);
    const appliedFilter = shallowRef(null);

    const loading = ref(false);
    const dragover = ref(false);
    const exporting = ref(false); // 导出防重入
    const importing = ref(false); // 事件导入防重入

    let session = null; // 与 sessionRaw 同对象；close 时置 null
    let eventStore = null; // 会话的标注事件仓库
    let unsubEvents = null; // store 订阅退订函数

    const fmtInt = (x) => Number(x ?? 0).toLocaleString('en-US');

    /** 秒 -> 显示文本（与 EventPanel 同款自适应精度） */
    const fmtS = (v) => {
      const x = Number(v) || 0;
      if (Math.abs(x) >= 60) {
        const m = Math.floor(x / 60);
        const s = x - m * 60;
        return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
      }
      return `${Math.round(x * 10) / 10}s`;
    };
    const fmtBytes = (b) => {
      const gb = b / (1024 * 1024 * 1024);
      if (gb >= 0.1) return `${Math.round(gb * 10) / 10} GB`;
      const mb = b / (1024 * 1024);
      return `${mb >= 100 ? Math.round(mb) : Math.round(mb * 10) / 10} MB`;
    };

    const winEndS = computed(() => Math.min(durationS.value, winStartS.value + windowS.value));

    /** 数据信号的采样率范围（Hz；采样率不一致时显示 lo–hi） */
    const rateRange = computed(() => {
      const rates = signals.value.map((s) => s.sampleRate).filter((r) => Number.isFinite(r) && r > 0);
      if (rates.length === 0) return null;
      const lo = Math.min(...rates);
      const hi = Math.max(...rates);
      const f = (x) => (x >= 100 ? Math.round(x) : Math.round(x * 10) / 10);
      return { lo: f(lo), hi: f(hi) };
    });

    /** 频率显示（去掉无意义的 .0） */
    const fmtHz = (v) => String(Math.round(Number(v) * 10) / 10);
    const filterActive = computed(() => !!(appliedFilter.value && appliedFilter.value.enabled));
    const filterBadgeText = computed(() => {
      const f = appliedFilter.value;
      if (!f || !f.enabled) return '';
      const parts = [];
      if (f.lowHz && f.highHz) {
        parts.push(t('eeg.filterDescBand', { lo: fmtHz(f.lowHz), hi: fmtHz(f.highHz) }));
      } else if (f.lowHz) {
        parts.push(t('eeg.filterDescHighpass', { lo: fmtHz(f.lowHz) }));
      } else if (f.highHz) {
        parts.push(t('eeg.filterDescLowpass', { hi: fmtHz(f.highHz) }));
      }
      if (f.notchHz) {
        parts.push(t('eeg.filterDescNotch', { hz: fmtHz(f.notchHz) }));
      }
      return t('eeg.filterActiveBadge', { desc: parts.join(' · ') });
    });

    /** 应用显示滤波（仅改变查看波形，不改动原始数据与导出的标注 TSV） */
    const applyFilter = () => {
      const low = Number(filterLowHz.value);
      const high = Number(filterHighHz.value);
      const notch = Number(filterNotchHz.value);
      const candidate = {
        enabled: true,
        lowHz: Number.isFinite(low) && low > 0 ? low : null,
        highHz: Number.isFinite(high) && high > 0 ? high : null,
        notchHz: Number.isFinite(notch) && notch > 0 ? notch : null,
      };
      const check = validateFilterConfig(candidate);
      if (!check.valid) {
        if (check.code === 'empty') {
          ElMessage.info(t('eeg.filterEmpty'));
        } else {
          ElMessage.error(t('eeg.filterBadRange'));
        }
        return;
      }
      const rates = signals.value.map((s) => s.sampleRate).filter((r) => Number.isFinite(r) && r > 0);
      if (rates.length > 0) {
        const anyEffective = rates.some((r) => designEegFilter(r, candidate).active);
        if (!anyEffective) {
          const maxNyquist = Math.max(...rates) / 2;
          ElMessage.error(t('eeg.filterAboveNyquist', { nyquist: fmtHz(maxNyquist) }));
          return;
        }
      }
      appliedFilter.value = Object.freeze(candidate);
    };

    /** 关闭显示滤波，恢复未滤波原始波形 */
    const disableFilter = () => {
      appliedFilter.value = null;
    };

    // ---- 标注事件状态（镜像 + 菜单状态上报）----

    /** 撤销/重做 + 有无文件的状态上报（App 按 route 喂给 AppTopBar；hasFile 管导出条目可用态） */
    const emitLabelState = () => {
      emit('label-state', {
        canUndo: !!(eventStore && eventStore.canUndo()),
        canRedo: !!(eventStore && eventStore.canRedo()),
        undoLabel: eventStore ? eventStore.lastLabel() : '',
        redoLabel: eventStore ? eventStore.nextRedoLabel() : '',
        hasFile: !!eventStore,
      });
    };

    // ---- 打开文件（守卫 -> session -> 状态 -> 首窗 -> 打点）----

    /** 守卫失败 / 打开失败：明确报错，留在当前状态 */
    const fail = (msg, err = null) => {
      console.error('[eeg-view]', msg, err ?? '');
      ElMessage.error(msg);
    };

    /** EdfOpenError.code / EdfError.code -> i18n 文案 key（对应表，NwbView.openErrorText 同款） */
    const openErrorText = (e) => {
      const code = e && e.code;
      const KEY_BY_CODE = {
        'too-short': 'eeg.tooShort',
        'bad-header': 'eeg.badHeader',
        'bad-signal-count': 'eeg.badSignalCount',
        'unsupported-format': 'eeg.unsupportedFormat',
        'too-large': 'eeg.tooLarge',
        'too-many-signals': 'eeg.tooManySignals',
        'workerFailed': 'eeg.workerFailed',
        'worker-internal': 'eeg.workerFailed',
      };
      return KEY_BY_CODE[code] ? t(KEY_BY_CODE[code]) : t('eeg.workerFailed');
    };

    const openFile = async (file) => {
      if (loading.value) return;
      const tConfirm = performance.now(); // 打点起点：文件确认（openMs）
      edfPerfLog.reportPerf('fileName', file.name);
      // 守卫 1：文件硬上限 1 GiB（core LIMITS 同值；在 open 之前先拦，少起一次 worker）
      if (file.size > LIMITS.MAX_FILE_BYTES) {
        fail(t('eeg.fileTooLarge', { size: fmtBytes(file.size) }));
        return;
      }
      loading.value = true;
      try {
        await closeSession();
        const s = await EdfSession.open(file);
        const meta = s.meta;
        // 守卫 2：必须有数据信号通道（纯注释文件无波形可画，P2 报告注的 UI 侧防护）
        const dataSignals = meta.signals.filter((sig) => !sig.isAnnotation);
        if (dataSignals.length === 0) {
          await s.close();
          fail(t('eeg.noSignals'));
          return;
        }
        // 守卫 3：记录时长 > 0（记录时长为 0 的文件窗口判定无意义）
        if (!(meta.durationS > 0)) {
          await s.close();
          fail(t('eeg.zeroDuration'));
          return;
        }
        session = s;
        sessionRaw.value = s;
        fileName.value = file.name;
        signals.value = dataSignals;
        durationS.value = meta.durationS;
        annotations.value = [];
        windowPoints.value = 0;
        decimStride.value = 1;
        edfPerfLog.reportPerf('channels', dataSignals.length);
        // 视口复位：窗口 = min(默认 10s, 时长)；光标 = 窗口起点（窗口中点等首帧渲染后再说，
        // 先落在起点保证 1 键立即可用）
        const w = Math.min(DEFAULT_WINDOW_S, meta.durationS);
        windowS.value = w;
        winStartS.value = 0;
        cursorS.value = 0;
        appliedFilter.value = null; // 新开文件默认关闭滤波，先看原始波形
        // 标注事件仓库随新会话建（换文件 = 事件与历史一并清空；上界 = 文件时长）
        if (unsubEvents) unsubEvents();
        eventStore = createEventStore([], { maxOnsetS: meta.durationS });
        events.value = eventStore.snapshot();
        unsubEvents = eventStore.subscribe(syncFromStore);
        emitLabelState();

        // 首窗请求（firstFrameMs 打点在 WaveView.renderFirstFrame 内）
        await nextTick();
        if (waveViewRef.value) waveViewRef.value.renderFirstFrame();

        // openMs 打点终点：meta 就绪 + 首窗请求已发出（双 rAF ≈ 请求链路启动）
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            edfPerfLog.reportPerf('openMs', performance.now() - tConfirm);
          });
        });
        // EDF+ 注释：异步全量扫描（大文件可能较慢，不阻塞首帧；回来整体替换触发重画）
        s.annotations()
          .then((list) => {
            annotations.value = [...list];
          })
          .catch((e) => console.error('[eeg-view] 注释扫描失败:', e));
      } catch (e) {
        fail(openErrorText(e), e);
      } finally {
        loading.value = false;
      }
    };

    const closeSession = async () => {
      if (unsubEvents) {
        unsubEvents();
        unsubEvents = null;
      }
      eventStore = null;
      events.value = [];
      appliedFilter.value = null;
      emitLabelState();
      if (session) {
        const s = session;
        session = null;
        sessionRaw.value = null;
        try { await s.close(); } catch (e) { console.error('close 会话失败:', e); }
      }
    };

    /** eventStore 快照变化 -> 镜像 ref（WaveView/EventPanel 整体换引用触发刷新） */
    const syncFromStore = (snap) => {
      events.value = snap;
      emitLabelState();
    };

    // ---- 标注动作（快捷键 1/2/3/0 与侧栏；App 层 EDF 键位表经模板 ref 调用）----

    /** 操作 -> 事件轨重绘 + 侧栏刷新完成的上屏口径（NwbView.afterSyncPainted 同款） */
    const afterSyncPainted = (tMark, key) => {
      nextTick(() => {
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            edfPerfLog.reportPerf(key, performance.now() - tMark);
          });
        });
      });
    };

    /** 在当前光标时间点插入事件（1/2/3；无会话时静默返回；同时更新"最近使用的标签"记忆） */
    const insertEvent = (label) => {
      if (!eventStore) return;
      const tMark = performance.now(); // eventMs 打点起点
      lastEventLabel.value = label;
      try {
        eventStore.add(cursorS.value, label);
        afterSyncPainted(tMark, 'eventMs');
      } catch (e) {
        console.error('[eeg-view] 插入事件失败:', e);
      }
    };

    // ---- 拖选打标：WaveView 手势 -> 带时长事件 / 点击删附近事件 ----

    /** 最近一次使用的标签（拖选打标用；1/2/3 快捷键更新记忆，初始"标记"） */
    const lastEventLabel = ref(DEFAULT_LAST_LABEL);

    /** 波形区水平拖选时间段松手：以最近使用的标签创建带时长事件（页壳钳制边界） */
    const onSegmentSelect = ({ startS, endS }) => {
      if (!eventStore) return;
      const tMark = performance.now();
      const a = Math.max(0, Math.min(Number(startS) || 0, Number(endS) || 0));
      const b = Math.min(durationS.value, Math.max(Number(startS) || 0, Number(endS) || 0));
      if (!(b - a > 1e-6)) return; // 拖选被钳成零长：不产生事件
      try {
        eventStore.add(a, lastEventLabel.value, b - a);
        afterSyncPainted(tMark, 'eventMs');
      } catch (e) {
        console.error('[eeg-view] 拖选插入事件失败:', e);
      }
    };

    /** 点击已有事件附近（±0.5s，Alt+点击同）：删除最近的事件；容差外无事件 = 静默不动 */
    const onRemoveEventNear = ({ onsetS }) => {
      if (!eventStore) return;
      const removed = eventStore.removeNearest(Number(onsetS) || 0, EVENT_CLICK_DELETE_TOLERANCE_S);
      if (removed) {
        afterSyncPainted(performance.now(), 'eventMs');
      }
    };

    /** 删除光标附近最近一个用户事件（0；容差 2s，容差外无可删 = 静默不动） */
    const removeNearestEvent = () => {
      if (!eventStore) return;
      const removed = eventStore.removeNearest(cursorS.value, DEFAULT_REMOVE_TOLERANCE_S);
      if (removed) {
        afterSyncPainted(performance.now(), 'eventMs');
      }
    };

    /** 撤销 / 重做标注（Ctrl+Z / Ctrl+Shift+Z 与菜单；会话不在时静默返回） */
    const undoEventAction = () => {
      if (!eventStore) return;
      if (!eventStore.canUndo()) {
        ElMessage.info(t('msg.noUndo'));
        return;
      }
      eventStore.undo();
      ElMessage.success(t('msg.undone', { label: tLabel(eventStore.nextRedoLabel()) }));
    };
    const redoEventAction = () => {
      if (!eventStore) return;
      if (!eventStore.canRedo()) {
        ElMessage.info(t('msg.noRedo'));
        return;
      }
      eventStore.redo();
      ElMessage.success(t('msg.redone', { label: tLabel(eventStore.lastLabel()) }));
    };

    // ---- 视口动作（WaveView 上报 + 控件 + 侧栏跳转共用）----

    /** 时间平移钳制：[0, durationS - windowS] */
    const clampStart = (t) => {
      const max = Math.max(0, durationS.value - windowS.value);
      return Math.max(0, Math.min(max, t));
    };
    const onNavigate = (t) => {
      winStartS.value = clampStart(Number(t) || 0);
    };
    const pagePrev = () => {
      winStartS.value = clampStart(winStartS.value - windowS.value * 0.8);
    };
    const pageNext = () => {
      winStartS.value = clampStart(winStartS.value + windowS.value * 0.8);
    };
    /** ←/→：时间窗滚动 1/10 屏（dir = -1 左 / +1 右） */
    const scrollWindow = (dir) => {
      winStartS.value = clampStart(winStartS.value + dir * (windowS.value / 10));
    };
    /** Home：时间窗缩短一档（"每屏秒数"预设里取小于当前窗宽的最大档） */
    const windowNarrow = () => {
      const smaller = WINDOW_PRESETS.filter((w) => w < windowS.value);
      if (smaller.length === 0) return;
      windowS.value = smaller[smaller.length - 1];
    };
    /** End：时间窗加长一档（预设里取大于当前窗宽的最小档；起点钳制在界内） */
    const windowWiden = () => {
      const larger = WINDOW_PRESETS.filter((w) => w > windowS.value);
      if (larger.length === 0) return;
      windowS.value = larger[0];
      winStartS.value = clampStart(winStartS.value);
    };
    /** 光标钳制：[0, durationS] */
    const onCursor = (t) => {
      cursorS.value = Math.max(0, Math.min(durationS.value, Number(t) || 0));
    };
    /** 侧栏点击跳转：光标落位 + 窗口滑到使事件居中 */
    const jumpTo = (t) => {
      onCursor(t);
      winStartS.value = clampStart(t - windowS.value / 2);
    };
    const onWindowError = (code) => {
      if (code === 'window-too-large') {
        ElMessage.error(t('eeg.windowTooLarge'));
      } else {
        console.error('[eeg-view] 窗口读取失败:', code);
        ElMessage.error(t('eeg.readFailed'));
      }
    };
    const onDecim = (stride) => {
      decimStride.value = stride;
      // windowPoints 从 perfLog 标量快照现读（WaveView 每次取数后已写入）
      windowPoints.value = Number(edfPerfLog.svPerf.windowPoints ?? 0);
    };

    // ---- 导出（任务书 B：用户标注 TSV；不含 EDF+ 注释）----

    /** 导出标注：onset_s + duration_s + label 三列 TSV -> Blob 下载 <原文件名>_events.tsv。
        duration 空串 = 点事件（拖选打标产生的带时长事件）。零标注先弹确认框
        （NwbView 同款保护）；导出中防重入。 */
    const exportEvents = async () => {
      if (!eventStore || exporting.value) return;
      const list = eventStore.snapshot();
      if (list.length === 0) {
        const proceed = await ElMessageBox.confirm(
          t('eeg.exportEmptyBody'),
          t('eeg.exportEmptyTitle'),
          { confirmButtonText: t('eeg.exportEmptyProceed'), type: 'warning' },
        )
          .then(() => true)
          .catch(() => false); // 取消 / ESC 关闭都静默返回
        if (!proceed) return;
      }
      exporting.value = true;
      try {
        // 复用 core/edf/eventsIo.js 序列化（精确十进制写出，保障导出 -> 导入无损往返）
        const tsv = serializeEventsTsv([...list]);
        const baseName = fileName.value.replace(/\.[^.]*$/, '');
        const tsvName = `${baseName}_events.tsv`;
        const link = document.createElement('a');
        link.download = tsvName;
        link.href = URL.createObjectURL(new Blob([tsv], { type: 'text/tab-separated-values' }));
        link.click();
        URL.revokeObjectURL(link.href);
        ElMessage.success(t('eeg.exportDone', { name: tsvName, n: list.length }));
      } catch (e) {
        console.error('[eeg-view] 导出失败:', e);
        ElMessage.error(t('eeg.exportFailed'));
      } finally {
        exporting.value = false;
      }
    };

    // ---- 事件 TSV 导入（支持本工具导出格式与 BIDS events.tsv；合并 / 替换确认）----

    /** 单个事件 TSV 文件体积上限（20 MB，纯文本足以容纳数十万条事件，防异常大文件卡死主线程） */
    const MAX_EVENTS_FILE_BYTES = 20 * 1024 * 1024;

    /** EventsParseError.code -> i18n 文案映射表（显式映射，未命中回退通用读取失败） */
    const IMPORT_ERROR_KEYS = {
      [EVENTS_PARSE_ERROR_CODES.EMPTY_INPUT]: 'eeg.importErrEmpty',
      [EVENTS_PARSE_ERROR_CODES.MISSING_ONSET_COLUMN]: 'eeg.importErrMissingOnset',
      [EVENTS_PARSE_ERROR_CODES.INVALID_ONSET]: 'eeg.importErrInvalidOnset',
      [EVENTS_PARSE_ERROR_CODES.NEGATIVE_ONSET]: 'eeg.importErrNegativeOnset',
      [EVENTS_PARSE_ERROR_CODES.INVALID_DURATION]: 'eeg.importErrInvalidDuration',
      [EVENTS_PARSE_ERROR_CODES.NEGATIVE_DURATION]: 'eeg.importErrNegativeDuration',
    };

    const formatImportError = (err) => {
      if (err instanceof EventsParseError) {
        const key = IMPORT_ERROR_KEYS[err.code];
        if (key) {
          return t(key, { line: err.line, value: err.value ?? '' });
        }
      }
      return t('eeg.importErrRead');
    };

    const openEventsImportBrowser = () => {
      if (!eventStore || importing.value) return;
      if (eventsImportInput.value) eventsImportInput.value.click();
    };

    /** 选中 TSV 文件后解析并按当前状态执行合并或替换（替换前二次确认） */
    const onEventsImportSelect = async (event) => {
      const file = event.target.files?.[0];
      event.target.value = ''; // 允许重复选同一文件
      if (!file || !eventStore || importing.value) return;
      if (file.size > MAX_EVENTS_FILE_BYTES) {
        ElMessage.error(t('eeg.importErrTooLarge'));
        return;
      }
      importing.value = true;
      try {
        const text = await file.text();
        let parsed;
        try {
          parsed = parseEventsTsv(text, { durationS: durationS.value });
        } catch (err) {
          ElMessage.error(formatImportError(err));
          return;
        }
        const incoming = parsed.events;
        const currentCount = eventStore.count();
        const oorCount = countOutOfRangeEvents([...incoming], durationS.value);

        let mode = 'replace';
        if (currentCount > 0) {
          const bodyKey = oorCount > 0 ? 'eeg.importModeBodyOor' : 'eeg.importModeBody';
          const choice = await ElMessageBox.confirm(
            t(bodyKey, { incoming: incoming.length, current: currentCount, oor: oorCount }),
            t('eeg.importModeTitle'),
            {
              confirmButtonText: t('eeg.importActionMerge'),
              cancelButtonText: t('eeg.importActionReplace'),
              distinguishCancelAndClose: true,
              type: 'info',
            },
          )
            .then(() => 'merge')
            .catch((action) => (action === 'cancel' ? 'replace' : null));
          if (!choice) return;
          if (choice === 'replace') {
            // 替换会清空当前全部标注：先弹警告二次确认，避免误点丢失工作
            const confirmed = await ElMessageBox.confirm(
              t('eeg.importReplaceConfirmBody', { current: currentCount, incoming: incoming.length }),
              t('eeg.importReplaceConfirmTitle'),
              {
                confirmButtonText: t('eeg.importReplaceConfirmProceed'),
                cancelButtonText: t('common.cancel'),
                type: 'warning',
              },
            )
              .then(() => true)
              .catch(() => false);
            if (!confirmed) return;
          }
          mode = choice;
        } else if (incoming.length === 0) {
          ElMessage.info(t('eeg.importEmptyFile'));
          return;
        }

        const tMark = performance.now();
        const res = eventStore.importEvents([...incoming], { mode });
        afterSyncPainted(tMark, 'eventMs');

        if (mode === 'merge') {
          if (res.addedCount === 0) {
            ElMessage.info(t('eeg.importNoNew', { skipped: res.skippedCount }));
          } else if (res.skippedCount > 0) {
            ElMessage.success(t('eeg.importMergedWithDup', { added: res.addedCount, skipped: res.skippedCount }));
          } else {
            ElMessage.success(t('eeg.importMerged', { added: res.addedCount }));
          }
        } else {
          ElMessage.success(t('eeg.importReplaced', { n: res.addedCount }));
        }
        if (oorCount > 0) {
          ElMessage.warning(t('eeg.importOutOfRange', { n: oorCount }));
        }
      } catch (e) {
        console.error('[eeg-view] 导入事件失败:', e);
        ElMessage.error(t('eeg.importErrRead'));
      } finally {
        importing.value = false;
      }
    };

    // ---- 打开入口（模式对齐 NwbView：本组件只管"选文件 -> 上报原始 File"）----

    const openFileBrowser = () => {
      if (fileInput.value) fileInput.value.click();
    };
    const onFileSelect = (event) => {
      const f = event.target.files[0];
      if (f) emit('request-open', f);
      event.target.value = ''; // 允许重复选同一文件
    };

    // KeepAlive 回前台重发一次当前状态（P5 label-state 分槽：App 按 route 各留一个槽，
    // 这里保证切回视图时槽位立即刷新为页壳的真实读数）
    onActivated(() => {
      emitLabelState();
    });

    onBeforeUnmount(() => {
      closeSession();
    });

    return {
      // 模板
      t,
      sessionRaw,
      fileInput,
      eventsImportInput,
      waveViewRef,
      fileName,
      signals,
      durationS,
      annotations,
      events,
      winStartS,
      winEndS,
      windowS,
      sensitivity,
      polarityFlip,
      cursorS,
      decimStride,
      windowPoints,
      filterLowHz,
      filterHighHz,
      filterNotchHz,
      appliedFilter,
      filterActive,
      filterBadgeText,
      applyFilter,
      disableFilter,
      loading,
      dragover,
      WINDOW_PRESETS,
      rateRange,
      fmtInt,
      fmtS,
      openFile,
      openFileBrowser,
      onFileSelect,
      // 标注动作（App.vue 快捷键/菜单经模板 ref 调用；EVENT_KEYS 是键位语义表）
      insertEvent,
      removeNearestEvent,
      // 拖选打标：WaveView 手势上报的处理入口
      onSegmentSelect,
      onRemoveEventNear,
      undoEventAction,
      redoEventAction,
      // 视口与导出（模板事件 + 菜单导出条目经 App handleExportData 能力探测调用）
      onNavigate,
      onCursor,
      onWindowError,
      onDecim,
      pagePrev,
      pageNext,
      scrollWindow,
      windowNarrow,
      windowWiden,
      jumpTo,
      exportEvents,
      openEventsImportBrowser,
      onEventsImportSelect,
    };
  },
};
</script>

<style scoped>
.eeg-view {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  background: var(--sv-bg-base);
  color: var(--sv-text-regular);
}

/* ---- 空态（复用编辑器/NWB 数据视图的版式与交互模式）---- */
.ev-empty {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--sv-bg-canvas);
}

.ev-empty.is-dragover {
  outline: 2px dashed var(--sv-primary);
  outline-offset: -12px;
}

.ev-empty-content {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
  text-align: center;
}

.ev-logo {
  display: flex;
  align-items: center;
  gap: 10px;
}

.ev-logo-text {
  font-size: 26px;
  font-weight: 700;
  letter-spacing: 4px;
  color: var(--sv-text-primary);
}

.ev-logo-dot {
  color: var(--sv-primary);
  font-size: 14px;
}

.ev-subtitle {
  margin: 0;
  font-size: 16px;
  font-weight: 500;
  color: var(--sv-text-regular);
}

.ev-open-button {
  margin-top: 6px;
  padding: 10px 24px;
  font-size: 15px;
  color: #0a1e30;
  background: var(--sv-primary);
  border: 1px solid var(--sv-primary);
  border-radius: var(--sv-radius);
  cursor: pointer;
}

.ev-open-button:hover {
  background: var(--sv-primary-hover);
  border-color: var(--sv-primary-hover);
}

.ev-open-button:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.ev-hint {
  font-size: 13px;
  color: var(--sv-text-secondary);
}

.ev-hint-strong {
  color: var(--sv-text-regular);
}

/* 支持的格式信息卡：与 NwbView 空态同款，只排版式不堆装饰 */
.ev-formats {
  margin-top: 10px;
  padding: 12px 24px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  background: var(--sv-bg-node);
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
}

.ev-formats-title {
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 1px;
  color: var(--sv-text-secondary);
}

.ev-formats-list {
  font-family: var(--sv-font-mono);
  font-size: 14px;
  color: var(--sv-text-primary);
}

.ev-formats-planned {
  display: flex;
  align-items: center;
  gap: 8px;
  font-family: var(--sv-font-mono);
  font-size: 12px;
  color: var(--sv-text-muted);
}

/* 规划中格式的小标签（低调样式，与已支持行拉开视觉层级） */
.ev-formats-tag {
  font-family: var(--sv-font);
  font-size: 11px;
  padding: 0 8px;
  border: 1px solid var(--sv-border);
  border-radius: 999px;
  color: var(--sv-text-secondary);
}

.ev-formats-note {
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.ev-loading {
  margin-top: 4px;
  font-size: 13px;
  color: var(--sv-warning-bright);
}

/* ---- 已打开：状态条 + 控件行 + 主视图 ---- */
.ev-loaded {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.ev-status {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-wrap: wrap;
  gap: 6px 18px;
  padding: 8px 16px;
  background: var(--sv-bg-panel);
  border-bottom: 1px solid var(--sv-border-strong);
  font-size: 14px;
}

.ev-status-file {
  color: var(--sv-text-primary);
  font-weight: 600;
  font-family: var(--sv-font-mono);
}

.ev-status-meta,
.ev-status-rate,
.ev-status-window {
  color: var(--sv-text-regular);
  font-family: var(--sv-font-mono);
  font-size: 13px;
}

.ev-status-window {
  color: var(--sv-text-primary);
}

.ev-status-decim {
  color: var(--sv-warning-bright);
  font-size: 13px;
}

/* 滤波开启徽标：高亮且一眼可见，提醒当前仅为显示滤波 */
.ev-status-filtered {
  display: inline-flex;
  align-items: center;
  padding: 2px 10px;
  font-size: 12px;
  font-weight: 600;
  color: var(--sv-primary-hover);
  background: rgba(11, 140, 233, 0.14);
  border: 1px solid var(--sv-primary);
  border-radius: 999px;
}

/* 控件行：窗口宽 / 灵敏度 / 极性 / 翻屏 / 显示滤波 */
.ev-controls {
  flex: none;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px 8px;
  padding: 6px 14px;
  background: var(--sv-bg-panel);
  border-bottom: 1px solid var(--sv-border);
  font-size: 13px;
}

.ev-ctrl-sep {
  width: 1px;
  height: 18px;
  background: var(--sv-border-strong);
  margin: 0 2px;
}

.ev-ctrl-hz {
  width: 56px;
}

.ev-ctrl-dash {
  color: var(--sv-text-secondary);
}

.ev-ctrl-notch {
  width: 78px;
}

.ev-ctrl-label {
  color: var(--sv-text-secondary);
}

.ev-ctrl-window {
  width: 78px;
}

.ev-ctrl-sens {
  width: 104px;
}

.ev-ctrl-unit {
  color: var(--sv-text-secondary);
  margin-right: 4px;
}

.ev-columns {
  flex: 1;
  display: flex;
  min-height: 0;
}
</style>
