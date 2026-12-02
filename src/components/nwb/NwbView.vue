<template>
  <div class="data-view">
    <!-- ===== 空态：未打开文件（design-UX §1.2；自动识别轮：drop 交 App 层窗口级
         统一路由，这里只做拖入高亮；打开按钮上报原始 File 给 App 按类型选路）===== -->
    <div
      v-if="!sessionRaw"
      class="dv-empty"
      :class="{ 'is-dragover': dragover }"
      @dragover.prevent="dragover = true"
      @dragleave="dragover = false"
    >
      <div class="dv-empty-content">
        <div class="dv-logo">
          <span class="dv-logo-text">Spike</span>
          <span class="dv-logo-dot">●</span>
          <span class="dv-logo-text">Vis</span>
        </div>
        <h2 class="dv-subtitle">{{ t('data.app.subtitle') }}</h2>
        <button class="dv-open-button" :disabled="loading" @click="openFileBrowser">
          {{ t('data.dropOpen') }}
        </button>
        <button class="dv-sim-button" :disabled="importing" @click="importFromSim">
          {{ t('nwb.importFromSim') }}
        </button>
        <div v-if="importing" class="dv-loading">{{ t('nwb.importing') }}</div>
        <div class="dv-hint">{{ t('data.dropHint') }}</div>
        <div class="dv-hint dv-hint-strong">{{ t('data.dropPrivacy') }}</div>
        <div class="dv-hint">{{ t('data.dropLimit') }}</div>
        <!-- 支持的格式信息卡：已支持格式一行 + 规划中格式低调标注 -->
        <div class="dv-formats">
          <div class="dv-formats-title">{{ t('formats.title') }}</div>
          <div class="dv-formats-list">{{ t('formats.list') }}</div>
          <div class="dv-formats-planned">
            <span>{{ t('formats.planned') }}</span>
            <span class="dv-formats-tag">{{ t('formats.plannedTag') }}</span>
          </div>
          <div class="dv-formats-note">{{ t('formats.dropNote') }}</div>
        </div>
        <div v-if="loading" class="dv-loading">{{ t('data.parsing') }}</div>
      </div>
      <input ref="fileInput" type="file" accept=".nir,.nwb,.hdf5,.h5,.edf,.bdf,.rec,.onnx" style="display: none" @change="onFileSelect" />
    </div>

    <!-- ===== 已打开：顶部状态条 + 三栏（design-UX §1.1）===== -->
    <div v-else class="dv-loaded">
      <div class="dv-status">
        <span class="dv-status-file">{{ fileName }}</span>
        <!-- 来源说明：仿真导出的 NWB 与真实文件在视觉上区分开（桥 2） -->
        <span v-if="simSource" class="dv-status-sim">{{ t('nwb.simSource', { backend: simSource.backend, dt: simSource.dt }) }}</span>
        <span class="dv-status-counts">{{ t('data.statusCounts', { units: unitsCount, spikes: fmtInt(spikeTotal) }) }}</span>
        <span class="dv-status-labeled">{{ t('data.statusLabeled', { done: labeledCount, total: unitsCount }) }}</span>
        <!-- 抽稀提示（design-UX §9 正式落点，B2 临时调试条撤除后移到这里） -->
        <span v-if="oversample.stride > 1" class="dv-status-oversample">
          {{ t('data.oversampleHint', { n: fmtInt(oversample.points), stride: oversample.stride }) }}
        </span>
        <button class="dv-sim-mini" :disabled="importing" @click="importFromSim">
          {{ t('nwb.importFromSim') }}
        </button>
        <span v-if="importing" class="dv-status-sim-importing">{{ t('nwb.importing') }}</span>
      </div>
      <div class="dv-columns">
        <!-- 列表与光栅同一滚动容器：行高一致，天然同步滚动，零同步代码 -->
        <div ref="scrollEl" class="dv-scroll">
          <UnitList
            :n="unitsCount"
            :ids="ids"
            :spike-offsets="spikeOffsets"
            :labels="labels"
            :selected="selection"
            :row-height="ROW_H"
            :head-h="TIMELINE_H"
            @row-click="onRowClick"
          />
          <RasterView
            ref="rasterViewRef"
            :session="sessionRaw"
            :n="unitsCount"
            :duration-s="durationS"
            :selection="selection"
            :labels="labels"
            :row-height="ROW_H"
            :timeline-h="TIMELINE_H"
            @row-click="onRowClick"
            @oversample="onOversample"
          />
        </div>
        <LabelPanel
          :selected="selection"
          :labels="labels"
          :counts="counts"
          @label="applyLabel"
          @clear="clearSelectedLabels"
          @next="gotoNextUnlabeled"
          @export="exportLabels"
        />
      </div>
    </div>
  </div>
</template>

<script>
/**
 * NwbView：数据打标视图页壳（design-UX §1；B3 起含打标交互）。
 *
 * 职责：
 *  - 空态（打开入口 + 拖拽）与三栏（unit 列表 / 光栅 / 标签侧栏）；
 *  - 顶部状态条（文件名 · 单元数 · 放电总数 · 已打标 x/总数）；
 *  - 文件守卫：>500MB、>2000 单元明确报错（CONSOLIDATION 裁定二 + 预注册规模假设）；
 *  - 选法（design-UX §2.4）：单击单选 / Ctrl 加减选 / Shift 范围连选；
 *  - 打标（design-UX §2.5/§2.6）：labelStore（会话内存 + 撤销历史）驱动四处同步——
 *    列表色点、光栅点色与行首标签色条、侧栏计数、状态条已打标数；
 *  - 导出（B4 / CONSOLIDATION 裁定三）：session.exportLabelsPhy 组装 10 文件字节 ->
 *    zipStore.createZip 打包 -> Blob 下载 <文件名去扩展名>_phy_export.zip；
 *    打标数为零先弹确认框（design-UX §7.2），成功 toast 自报文件清单；
 *  - 快捷键入口由 App.vue 按 mode 分派进来（applyLabel 等方法暴露给模板 ref）；
 *  - 预注册 §3 打点：文件确认->列表渲染完成（A1）、raster 请求->首帧上屏（B1/B1b）、
 *    点击选中->高亮同步完成（C1）、打标->四处同步完成（C2）；
 *    打点经 perfLog.js 正式收集器积累原始值，B5 采数驱动逐轮落 JSON。
 *  - units.issues 的决定：不在 UI 展示。理由：/units 语义层只承诺最小集,
 *    语义层（预注册"可以说"条款），b1 解析器的 issues 是列分类说明（enum-as-int、
 *    DTR 等良性条目），展示出来会对正常文件说"非标准布局"，误导用户（红队问 3：
 *    结论不超出数据）。解析层 issues 保留在数据结构里供 G2 决策，界面不出示，
 *    data.loadNoteBad 死 key 已随本决定删除。
 */
import { ref, shallowRef, computed, nextTick, onMounted, onActivated, onBeforeUnmount } from 'vue';
import { ElMessage, ElMessageBox } from 'element-plus';
import { NwbSession, createZip } from '../../core/nwb/index.js';
import { t, tLabel, tOr } from '../../i18n/index.js';
import { useService } from '../../app/context.js';
import UnitList from './UnitList.vue';
import RasterView from './RasterView.vue';
import LabelPanel from './LabelPanel.vue';
import { nwbPerfLog } from '../perfLog.js';

/** 文件硬上限 500MB（裁定二：整读 2.2x 后内存约 1.1GB，D1 的 1.5GB 兜底） */
const MAX_FILE_BYTES = 500 * 1024 * 1024;
/** 单元数上限（预注册规模假设：2000 行 × 16px = 32000px < canvas 单边 32767px） */
const MAX_UNITS = 2000;
// 行高与时间轴高度：列表与光栅共用一份（design-UX：行高 16px）
const ROW_H = 16;
const TIMELINE_H = 28;

export default {
  name: 'NwbView',
  components: { UnitList, RasterView, LabelPanel },
  // request-open：空态"打开文件…"按钮选中的原始 File 上报给 App 统一路由
  // （类型识别选路在 App.openFileAuto；NwbView 只在本视图被选中为当前数据线 route 时负责打开）
  emits: ['label-state', 'request-open'],
  setup(props, { emit }) {
    const fileInput = ref(null);
    const rasterViewRef = ref(null);
    const scrollEl = ref(null); // 列表+光栅共享滚动容器（N 跳转的滚动定位）
    // 会话对象不进深层响应式（Float64Array 进 reactive 代理会显著变慢）
    const sessionRaw = shallowRef(null);
    const fileName = ref('');
    const unitsCount = ref(0);
    const spikeTotal = ref(0);
    const durationS = ref(0);
    const ids = ref([]);
    const spikeOffsets = shallowRef(null); // Int32Array(n+1)
    const selection = ref([]);
    const labels = ref({}); // labelStore 当前快照的镜像（frozen 对象整体替换触发响应式）
    const loading = ref(false);
    const dragover = ref(false);
    const anchorRow = ref(null);
    const exporting = ref(false); // 导出防重入（B4）

    // ---- 桥 2：从仿真导入（经 src/app 服务：simulationService.exportNwb +
    //      documentService.doc；本模块不再 import io/nwbExportClient）----
    const documentService = useService('document');
    const sim = useService('simulation');
    const nwb = useService('nwb');
    const importing = ref(false); // 仿真导入防重入
    const simSource = ref(null); // { backend, dt }：来源说明（真实文件打开时置空）

    let session = null; // 与 sessionRaw 同对象；close 时置 null
    let labelStore = null; // 会话的标签仓库（session.labels）
    let unsubLabels = null; // store 订阅退订函数

    // ---- 抽稀提示（design-UX §9 正式落点：状态条）----
    const oversample = ref({ points: 0, stride: 0 });
    const onOversample = (o) => { oversample.value = o; };

    const fmtInt = (x) => Number(x ?? 0).toLocaleString('en-US');
    const fmtBytes = (b) => {
      const mb = b / (1024 * 1024);
      return `${mb >= 100 ? Math.round(mb) : Math.round(mb * 10) / 10} MB`;
    };

    // ---- 标签状态（B3）：镜像 + 派生计数 + 给 App 菜单的状态上报 ----

    const labeledCount = computed(() => Object.keys(labels.value).length);
    const counts = computed(() => {
      const c = { good: 0, mua: 0, noise: 0 };
      for (const lab of Object.values(labels.value)) {
        if (lab in c) c[lab] += 1;
      }
      c.unlabeled = Math.max(0, unitsCount.value - (c.good + c.mua + c.noise));
      return c;
    });

    /** 撤销/重做 + 有无文件的状态上报（App 按 route 喂给 AppTopBar；hasFile 管导出条目可用态）。
     *  上报的同时把当前会话只读适配器推进 nwbService（原 App 在 label-state 事件里
     *  反射捕获 activeViewRef.sessionRaw 的那份逻辑；时机与原实现一致——closeSession
     *  的上报发生在会话关闭前，适配器保持可用，与旧行为相同）。 */
    const emitLabelState = () => {
      emit('label-state', {
        canUndo: !!(labelStore && labelStore.canUndo()),
        canRedo: !!(labelStore && labelStore.canRedo()),
        undoLabel: labelStore ? labelStore.lastLabel() : '',
        redoLabel: labelStore ? labelStore.nextRedoLabel() : '',
        hasFile: !!labelStore,
      });
      pushSessionAdapter();
    };

    /** 会话 -> nwbService 的只读适配器（units / spike_times / 时长；浅引用不进深度响应式） */
    const pushSessionAdapter = () => {
      if (!session) {
        nwb.setSession(null);
        return;
      }
      try {
        const units = session.units;
        nwb.setSession({
          unitsCount: units.n,
          unitIds: Array.from(units.ids, (x) => Number(x)),
          durationS: session.meta.durationS,
          getSpikeTimes: (unitRow) => session.readSpikeTimes(unitRow),
        });
      } catch (e) {
        // 会话已关闭：适配器立即置空（openFile 也会走 emitLabelState，这里是兜底）
        nwb.setSession(null);
      }
    };

    // ---- 打开文件（守卫 -> session -> 状态 -> 打点）----

    /** 守卫失败 / 打开失败：明确报错，留在当前状态 */
    const fail = (msg, err = null) => {
      console.error('[data-view]', msg, err ?? '');
      ElMessage.error(msg);
    };

    const openFile = async (file) => {
      if (loading.value) return;
      const tConfirm = performance.now(); // 打点起点：文件确认（A1）
      nwbPerfLog.reportPerf('fileName', file.name);
      // 守卫 1：文件硬上限 500MB（裁定二）
      if (file.size > MAX_FILE_BYTES) {
        fail(t('data.fileTooLarge', { size: fmtBytes(file.size) }));
        return;
      }
      loading.value = true;
      try {
        await closeSession();
        simSource.value = null; // 换文件清来源说明（仿真导入成功后由 importFromSim 重新置上）
        const s = await NwbSession.open(file, { onProgress: () => {} });
        // 守卫 2：单元上限 2000（canvas 高度 32767px，预注册规模假设）
        if (s.meta.unitsCount > MAX_UNITS) {
          const n = s.meta.unitsCount;
          await s.close();
          fail(t('data.tooManyUnits', { n }));
          return;
        }
        session = s;
        sessionRaw.value = s;
        const meta = s.meta;
        const unitsSnap = s.units;
        fileName.value = file.name;
        unitsCount.value = meta.unitsCount;
        spikeTotal.value = meta.spikeTotal;
        durationS.value = meta.durationS;
        ids.value = Array.from(unitsSnap.ids, (x) => Number(x));
        spikeOffsets.value = unitsSnap.spikeOffsets;
        if (selection.value.length > 0) selection.value = []; // 换文件清选中（design-UX §2.6 同源纪律）
        anchorRow.value = null;
        // 标签仓库随新会话建（换文件 = 标签与历史一并清空，design-UX §2.6）
        if (unsubLabels) unsubLabels();
        labelStore = s.labels;
        labels.value = labelStore.snapshot();
        unsubLabels = labelStore.subscribe(syncFromStore);
        emitLabelState();

        // 首帧请求（B1/B1b 打点在 RasterView.renderFirstFrame 内）
        await nextTick();
        if (rasterViewRef.value) rasterViewRef.value.renderFirstFrame();

        // A1 打点终点：units 列表渲染完成（双 rAF ≈ 上屏）
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            nwbPerfLog.reportPerf('listMs', performance.now() - tConfirm);
          });
        });
        nwbPerfLog.reportPerf('units', meta.unitsCount);
        nwbPerfLog.reportPerf('spikes', meta.spikeTotal);
      } catch (e) {
        fail(openErrorText(e), e);
      } finally {
        loading.value = false;
      }
    };

    /** NwbOpenError.code -> i18n 文案 key（design-tech §1.4 对应表） */
    const openErrorText = (e) => {
      const code = e && e.code;
      if (code === 'invalidHdf5') return t('data.invalidHdf5');
      if (code === 'noUnits') return t('data.noUnits');
      return t('data.workerFailed');
    };

    // ---- 桥 2：内存 NWB 字节入口 + 从仿真导入 ----

    /**
     * 打开内存中的 NWB 字节（桥 2）：与 openFile 走同一后续流程——
     * NwbSession.open 需要浏览器 File/Blob，用 File([bytes]) 包装即可。
     * @param {Uint8Array} bytes NWB 文件字节
     * @param {string} name 展示用文件名
     */
    const openBytes = async (bytes, name = 'simulation.nwb') => {
      const file = new File([bytes], name, { type: 'application/x-nwb' });
      await openFile(file);
    };

    /**
     * "从仿真导入"：编辑器文档 + 已连接的本机仿真服务 -> /export-nwb -> openBytes。
     * 运行参数用 simulationService 的缺省配方（reference 后端、dt 1e-3、1000 步、
     * 泊松刺激、全图探针）；未打开模型或未连接服务时明确提示。
     */
    const importFromSim = async () => {
      if (importing.value) return;
      const doc = documentService.doc.value;
      const online = sim.status.value === 'online';
      if (!doc || !sim.client.value || !online) {
        ElMessage.warning(t('nwb.importNeedDoc'));
        return;
      }
      importing.value = true;
      try {
        const bytes = await sim.exportNwb(doc, { probes: ['*'] });
        await openBytes(bytes, 'simulation.nwb');
        simSource.value = {
          backend: sim.exportNwbDefaults.backend,
          dt: sim.exportNwbDefaults.dt,
        };
        ElMessage.success(
          t('nwb.importDone', {
            units: unitsCount.value,
            spikes: fmtInt(spikeTotal.value),
          }),
        );
      } catch (e) {
        console.error('[data-view] 仿真导入失败:', e);
        // 错误码文案优先查 sim.error.*（服务端错误码透传），回退原始 message
        const label = e && e.code
          ? tOr(`sim.error.${e.code}`, e.message || '')
          : (e && e.message) || '';
        ElMessage.error(label ? `${t('nwb.importFailed')}：${label}` : t('nwb.importFailed'));
      } finally {
        importing.value = false;
      }
    };

    const closeSession = async () => {
      if (unsubLabels) {
        unsubLabels();
        unsubLabels = null;
      }
      labelStore = null;
      labels.value = {};
      emitLabelState();
      if (session) {
        const s = session;
        session = null;
        sessionRaw.value = null;
        try { await s.close(); } catch (e) { console.error('close 会话失败:', e); }
      }
    };

    /** labelStore 快照变化 -> 镜像 ref（组件 props 整体换引用触发各处刷新） */
    const syncFromStore = (snap) => {
      labels.value = snap;
      emitLabelState();
    };

    // ---- 打标动作（design-UX §2.5/§2.6；快捷键与侧栏按钮共用）----

    /** 打标终点（C2）：Vue flush（列表色点/侧栏/状态条 DOM + RasterView watch 重绘）
        后双 rAF ≈ 上屏，口径与 listMs/firstFrameMs 一致 */
    const afterSyncPainted = (tMark, key) => {
      nextTick(() => {
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            nwbPerfLog.reportPerf(key, performance.now() - tMark);
          });
        });
      });
    };

    /** 给当前选中的全部单元打同一标签（1/2/3 与侧栏三按钮；无选中 = 不动） */
    const applyLabel = (label) => {
      if (!labelStore || selection.value.length === 0) return;
      const tMark = performance.now(); // C2 打点起点：打标按键
      labelStore.apply(selection.value, label);
      afterSyncPainted(tMark, 'labelMs');
    };

    /** 清除所选单元的标签（0 键与侧栏清除按钮）；所选全都没标签 = 不动 */
    const clearSelectedLabels = () => {
      if (!labelStore || selection.value.length === 0) return;
      const rows = selection.value.filter((r) => labels.value[r]);
      if (rows.length === 0) return;
      const tMark = performance.now(); // C2 口径同样适用（清除也是一次打标动作）
      labelStore.clearMany(rows);
      afterSyncPainted(tMark, 'labelMs');
    };

    /** 撤销 / 重做打标（Ctrl+Z / Ctrl+Shift+Z 与菜单；会话不在时静默返回） */
    const undoLabelAction = () => {
      if (!labelStore) return;
      if (!labelStore.canUndo()) {
        ElMessage.info(t('msg.noUndo'));
        return;
      }
      labelStore.undo();
      ElMessage.success(t('msg.undone', { label: tLabel(labelStore.nextRedoLabel()) }));
    };
    const redoLabelAction = () => {
      if (!labelStore) return;
      if (!labelStore.canRedo()) {
        ElMessage.info(t('msg.noRedo'));
        return;
      }
      labelStore.redo();
      ElMessage.success(t('msg.redone', { label: tLabel(labelStore.lastLabel()) }));
    };

    /** N：从当前位置（锚行 +1，循环）找下一个未打标单元，单选并滚动可见 */
    const gotoNextUnlabeled = () => {
      if (!labelStore || unitsCount.value === 0) return;
      const n = unitsCount.value;
      const start = anchorRow.value !== null ? anchorRow.value + 1 : 0;
      let target = -1;
      for (let i = 0; i < n; i += 1) {
        const r = (start + i) % n;
        if (!labels.value[r]) {
          target = r;
          break;
        }
      }
      if (target < 0) {
        ElMessage.info(t('data.allLabeled'));
        return;
      }
      selection.value = [target];
      anchorRow.value = target;
      scrollToRow(target);
    };

    /**
     * ↑/↓ 单元导航：选中上/下一个单元（等价点击单元行的单选分支），
     * 列表高亮滚动跟随、光栅选中联动；出界钳制在首/末行。
     */
    const navigateUnits = (delta) => {
      if (!labelStore || unitsCount.value === 0) return;
      const n = unitsCount.value;
      const cur = selection.value.length > 0
        ? selection.value[selection.value.length - 1]
        : (anchorRow.value !== null ? anchorRow.value : -1);
      let target = cur < 0 ? (delta > 0 ? 0 : n - 1) : cur + delta;
      target = Math.max(0, Math.min(n - 1, target));
      if (target === cur) return;
      const tMark = performance.now(); // C1 口径适用：导航也是一次选中
      selection.value = [target];
      anchorRow.value = target;
      scrollToRow(target);
      afterSyncPainted(tMark, 'selectMs');
    };

    /**
     * Shift+←/→ 光栅时间窗整页翻：转交 RasterView.pageWindow
     * （窗宽不变、起点平移一个窗宽，钳制在文件时长内）。
     */
    const pageRaster = (dir) => {
      if (rasterViewRef.value && typeof rasterViewRef.value.pageWindow === 'function') {
        rasterViewRef.value.pageWindow(dir);
      }
    };

    /** 行滚动定位：考虑 sticky 表头/时间轴（TIMELINE_H），只在出可视区时才滚 */
    const scrollToRow = (row) => {
      const el = scrollEl.value;
      if (!el) return;
      const top = row * ROW_H;
      const bottom = top + ROW_H;
      if (top - TIMELINE_H < el.scrollTop) {
        el.scrollTop = Math.max(0, top - TIMELINE_H);
      } else if (bottom > el.scrollTop + el.clientHeight) {
        el.scrollTop = bottom - el.clientHeight;
      }
    };

    // ---- 导出（B4 / CONSOLIDATION 裁定三）----

    /** zip 文件名基底：原文件名去扩展名（design-UX §7.1 先例：App.vue 导出同款去扩展名做法） */
    const zipBaseName = (name) => name.replace(/\.[^.]*$/, '');

    /** 导出打标结果：组装 phy 会话包 -> zip -> Blob 下载 + toast 自报文件清单。
        打标数为零先弹确认框（design-UX §7.2 零打标保护）；导出中防重入。 */
    const exportLabels = async () => {
      if (!session || exporting.value) return;
      if (labeledCount.value === 0) {
        const proceed = await ElMessageBox.confirm(
          t('data.exportEmptyBody', { n: unitsCount.value }),
          t('data.exportEmptyTitle'),
          { confirmButtonText: t('data.exportEmptyProceed'), type: 'warning' },
        )
          .then(() => true)
          .catch(() => false); // 取消 / ESC 关闭都静默返回
        if (!proceed) return;
      }
      exporting.value = true;
      try {
        const pkg = await session.exportLabelsPhy({ sourceFile: fileName.value });
        const zip = createZip(pkg.files);
        const zipName = `${zipBaseName(fileName.value)}_phy_export.zip`;
        const link = document.createElement('a');
        link.download = zipName;
        link.href = URL.createObjectURL(new Blob([zip], { type: 'application/zip' }));
        link.click();
        URL.revokeObjectURL(link.href);
        ElMessage.success(
          t('data.exportDone', {
            name: zipName,
            n: pkg.files.length,
            files: pkg.files.map((f) => f.name).join('、'),
          }),
        );
      } catch (e) {
        console.error('[data-view] 导出失败:', e);
        ElMessage.error(t('data.exportFailed'));
      } finally {
        exporting.value = false;
      }
    };

    // ---- 打开入口（自动识别轮：本组件只管"选文件 -> 上报原始 File"，
    //      类型识别与模式切换在 App.openFileAuto；NWB 打开后仍走本组件 openFile）----

    const openFileBrowser = () => {
      if (fileInput.value) fileInput.value.click();
    };
    const onFileSelect = (event) => {
      const f = event.target.files[0];
      if (f) emit('request-open', f);
      event.target.value = ''; // 允许重复选同一文件
    };

    // ---- 选法（design-UX §2.4；列表行与光栅行共用）----

    const onRowClick = (row, event) => {
      const tMark = performance.now(); // C1 打点起点：点击选中
      if (event && event.shiftKey && anchorRow.value !== null) {
        const a = Math.min(anchorRow.value, row);
        const b = Math.max(anchorRow.value, row);
        const rangeSel = [];
        for (let r = a; r <= b; r += 1) rangeSel.push(r);
        selection.value = rangeSel;
      } else if (event && (event.ctrlKey || event.metaKey)) {
        const cur = selection.value;
        selection.value = cur.includes(row)
          ? cur.filter((x) => x !== row)
          : [...cur, row].sort((x, y) => x - y);
        anchorRow.value = row;
      } else {
        selection.value = [row];
        anchorRow.value = row;
      }
      afterSyncPainted(tMark, 'selectMs');
    };

    // KeepAlive 回前台重发一次当前状态（label-state 分槽：App 按 route 各留一个槽，
    // 这里保证切回视图时槽位立即刷新为页壳的真实读数）
    // 挂载即向 nwbService 注册"打开内存中的 NWB 字节"入口（桥 2 的对外入口）
    onMounted(() => {
      nwb.attach({ openBytes });
    });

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
      rasterViewRef,
      scrollEl,
      fileName,
      unitsCount,
      spikeTotal,
      durationS,
      ids,
      spikeOffsets,
      selection,
      labels,
      labeledCount,
      counts,
      loading,
      dragover,
      oversample,
      onOversample,
      ROW_H,
      TIMELINE_H,
      fmtInt,
      openFile,
      openBytes,
      importFromSim,
      importing,
      simSource,
      openFileBrowser,
      onFileSelect,
      onRowClick,
      // 打标动作（模板 LabelPanel 事件 + App.vue 快捷键/菜单经模板 ref 调用）
      applyLabel,
      clearSelectedLabels,
      gotoNextUnlabeled,
      // 单元导航与光栅翻页（↑/↓ 与 Shift+←/→，App 键位表分派进来）
      navigateUnits,
      pageRaster,
      undoLabelAction,
      redoLabelAction,
      // 导出（B4：模板 LabelPanel @export + App.vue 菜单经模板 ref 调用）
      exportLabels,
    };
  },
};
</script>

<style scoped>
.data-view {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  background: var(--sv-bg-base);
  color: var(--sv-text-regular);
}

/* ---- 空态（复用编辑器 drop-zone 的版式与交互模式）---- */
.dv-empty {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--sv-bg-canvas);
}

.dv-empty.is-dragover {
  outline: 2px dashed var(--sv-primary);
  outline-offset: -12px;
}

.dv-empty-content {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
  text-align: center;
}

.dv-logo {
  display: flex;
  align-items: center;
  gap: 10px;
}

.dv-logo-text {
  font-size: 26px;
  font-weight: 700;
  letter-spacing: 4px;
  color: var(--sv-text-primary);
}

.dv-logo-dot {
  color: var(--sv-primary);
  font-size: 14px;
}

.dv-subtitle {
  margin: 0;
  font-size: 16px;
  font-weight: 500;
  color: var(--sv-text-regular);
}

.dv-open-button {
  margin-top: 6px;
  padding: 10px 24px;
  font-size: 15px;
  color: #0a1e30;
  background: var(--sv-primary);
  border: 1px solid var(--sv-primary);
  border-radius: var(--sv-radius);
  cursor: pointer;
}

.dv-open-button:hover {
  background: var(--sv-primary-hover);
  border-color: var(--sv-primary-hover);
}

.dv-open-button:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

/* 从仿真导入（桥 2）：次级入口，描边按钮排在打开文件主按钮之后 */
.dv-sim-button {
  margin-top: 2px;
  padding: 8px 20px;
  font-size: 14px;
  color: var(--sv-text-primary);
  background: var(--sv-bg-node);
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  cursor: pointer;
}

.dv-sim-button:hover {
  border-color: var(--sv-primary);
  color: var(--sv-primary-hover);
}

.dv-sim-button:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.dv-hint {
  font-size: 13px;
  color: var(--sv-text-secondary);
}

.dv-hint-strong {
  color: var(--sv-text-regular);
}

/* 支持的格式信息卡：轻量面板，只排版式不堆装饰 */
.dv-formats {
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

.dv-formats-title {
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 1px;
  color: var(--sv-text-secondary);
}

.dv-formats-list {
  font-family: var(--sv-font-mono);
  font-size: 14px;
  color: var(--sv-text-primary);
}

.dv-formats-planned {
  display: flex;
  align-items: center;
  gap: 8px;
  font-family: var(--sv-font-mono);
  font-size: 12px;
  color: var(--sv-text-muted);
}

/* 规划中格式的小标签（低调样式，与已支持行拉开视觉层级） */
.dv-formats-tag {
  font-family: var(--sv-font);
  font-size: 11px;
  padding: 0 8px;
  border: 1px solid var(--sv-border);
  border-radius: 999px;
  color: var(--sv-text-secondary);
}

.dv-formats-note {
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.dv-loading {
  margin-top: 4px;
  font-size: 13px;
  color: var(--sv-warning-bright);
}

/* ---- 已打开：状态条 + 三栏 ---- */
.dv-loaded {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.dv-status {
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

.dv-status-file {
  color: var(--sv-text-primary);
  font-weight: 600;
  font-family: var(--sv-font-mono);
}

.dv-status-counts {
  color: var(--sv-text-regular);
}

.dv-status-labeled {
  color: var(--sv-text-primary);
  font-weight: 600;
}

.dv-columns {
  flex: 1;
  display: flex;
  min-height: 0;
}

/* 列表与光栅共享的滚动容器（design-UX §1.1）：滚动是合成层行为，不触发 JS 重绘 */
.dv-scroll {
  flex: 1 1 auto;
  min-width: 0;
  overflow-y: auto;
  overflow-x: hidden;
  display: flex;
  align-items: flex-start;
  background: var(--sv-bg-canvas);
}

/* 状态条里的抽稀提示（design-UX §9：超 20 万点抽稀显示并提示） */
.dv-status-oversample {
  color: var(--sv-warning-bright);
}

/* 来源说明（桥 2）：仿真导出的 NWB 与真实文件在视觉上区分 */
.dv-status-sim {
  padding: 1px 10px;
  font-size: 13px;
  color: var(--sv-primary-hover);
  border: 1px solid var(--sv-primary);
  border-radius: 999px;
  background: var(--sv-bg-node);
}

/* 状态条里的"从仿真导入"小按钮与进行中提示 */
.dv-sim-mini {
  padding: 2px 10px;
  font-size: 12px;
  color: var(--sv-text-secondary);
  background: transparent;
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  cursor: pointer;
}

.dv-sim-mini:hover {
  border-color: var(--sv-primary);
  color: var(--sv-primary-hover);
}

.dv-sim-mini:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.dv-status-sim-importing {
  font-size: 13px;
  color: var(--sv-warning-bright);
}
</style>
