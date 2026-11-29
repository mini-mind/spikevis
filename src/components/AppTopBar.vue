<template>
  <!-- 顶栏（Q2）：fixed 48px，z-index 1500（高于编辑器浮层 1400、低于弹窗）。
       左区 = 汉堡菜单（FunctionMenu 子组件，只含菜单按钮+面板）+ 品牌按钮（logo + Spike Vis，
       点击回主页）；右区 = route 工具区（ROUTE_TOOLBARS 按当前 route 查表生成，home 无条目）
       + 通用区（打开文件 / 语言切换 / 文档，常驻所有 route）。 -->
  <div class="app-topbar">
    <div class="tb-left">
      <FunctionMenu
        @open-file="$emit('open-file', $event)"
        @switch-route="$emit('switch-route', $event)"
        @show-docs="$emit('show-docs')"
      />
      <button class="tb-brand" :title="t('menu.home')" @click="$emit('switch-route', ROUTE_HOME)">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" class="tb-brand-logo">
          <!-- 品牌 logo：动作电位波形（与 public/logo.svg 同款，内联以便 currentColor 联动主题） -->
          <path d="M 2 14 H 8 L 11.5 4 L 14 17 L 16.5 14 H 22" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <span class="tb-brand-text">Spike Vis</span>
      </button>
    </div>

    <div class="tb-right">
      <!-- route 工具区：条目按 ROUTE_TOOLBARS 查表生成（结构沿用原菜单配置表条目）；
           home 线无条目，整段隐藏 -->
      <template v-if="toolbarItems.length > 0">
        <button
          v-for="item in toolbarItems"
          :key="item.key"
          class="tb-tool"
          :class="{ 'tb-tool-active': item.active }"
          :disabled="item.disabled"
          :title="item.text"
          @click="onToolClick(item)"
        >
          <svg viewBox="0 0 24 24" fill="currentColor" class="tb-icon"><path :d="item.icon"/></svg>
          <span>{{ item.text }}</span>
        </button>
        <div class="tb-divider" />
      </template>

      <!-- 通用区：打开文件 / 语言切换 / 文档（常驻所有 route） -->
      <button class="tb-tool" :title="t('menu.openFile')" @click="openFileBrowser">
        <svg viewBox="0 0 24 24" fill="currentColor" class="tb-icon"><path :d="ICONS.open"/></svg>
        <span>{{ t('menu.openFile') }}</span>
      </button>
      <button class="tb-tool" :title="t('menu.language')" @click="toggleLocale">
        <svg viewBox="0 0 24 24" fill="currentColor" class="tb-icon"><path :d="ICONS.language"/></svg>
        <span>{{ t('menu.language') }}</span>
      </button>
      <button class="tb-tool" :title="t('menu.docs')" @click="$emit('show-docs')">
        <svg viewBox="0 0 24 24" fill="currentColor" class="tb-icon"><path :d="ICONS.docs"/></svg>
        <span>{{ t('menu.docs') }}</span>
      </button>
    </div>

    <!-- 隐藏的统一文件输入：选中原始 File 交 App 的 openFileAuto 按类型路由（与拖入同一管线） -->
    <input
      ref="fileInput"
      type="file"
      accept=".nir,.nwb,.hdf5,.h5,.json,.edf,.bdf,.rec,.onnx"
      style="display: none"
      @change="handleFileSelect"
    />
  </div>
</template>

<script>
/**
 * AppTopBar：全局顶栏（Q2）。职责：
 *  - 左区品牌按钮（回主页）+ 汉堡菜单（FunctionMenu 子组件）；
 *  - 右区 route 工具区：ROUTE_TOOLBARS 映射表按当前 route 查表生成条目，条目事件
 *    原样上报 App（编辑器：新建节点 / 连线模式 / 导出 .nir / 导出 JSON；NWB：导出打标
 *    结果；EDF：导出标注 TSV；home 无条目）。可用/高亮谓词沿用原菜单的
 *    hasDoc / hasDataFile / connectMode props；
 *  - 右区通用区：打开文件（本组件内的隐藏 input，选中后交 App 统一路由）、
 *    语言切换（直调 i18n setLocale）、文档（emit show-docs -> App 打开 DocsDialog）。
 * undo/redo/视图互切不在顶栏：undo/redo 走快捷键（三线 Ctrl+Z / Ctrl+Shift+Z 语义
 * 由 App 按 route 分派），视图互切由主页卡片与文件自动路由承担。
 */
import { t, locale, setLocale } from '../i18n/index.js'
import { ROUTE_EDITOR, ROUTE_NWB, ROUTE_EDF, ROUTE_HOME } from '../io/fileRouter.js'
import FunctionMenu from './FunctionMenu.vue'

// 条目/通用区图标（svg path 的 d 串；编辑器工具条目沿用原菜单条目的内联 path）
const ICONS = {
  newNode: 'M12,2A10,10 0 0,0 2,12A10,10 0 0,0 12,22A10,10 0 0,0 22,12A10,10 0 0,0 12,2M12,20A8,8 0 0,1 4,12A8,8 0 0,1 12,4A8,8 0 0,1 20,12A8,8 0 0,1 12,20M13,7H11V11H7V13H11V17H13V13H17V11H13V7Z',
  connect: 'M18.5,13A3.5,3.5 0 0,1 15,16.5H13V18.5A2.5,2.5 0 0,1 10.5,21H8A2.5,2.5 0 0,1 5.5,18.5V16A2.5,2.5 0 0,1 8,13.5H10V10.5H8A2.5,2.5 0 0,1 5.5,8V5.5A2.5,2.5 0 0,1 8,3H10.5A2.5,2.5 0 0,1 13,5.5V7.5H15A3.5,3.5 0 0,1 18.5,11V13Z',
  download: 'M5,20H19V18H5M19,9H15V3H9V9H5L12,16L19,9Z',
  open: 'M14,2H6A2,2 0 0,0 4,4V20A2,2 0 0,0 6,22H18A2,2 0 0,0 20,20V8L14,2M18,20H6V4H13V9H18V20Z',
  language: 'M12.87,15.07L10.33,12.56L10.36,12.53C12.1,10.59 13.12,8.36 13.5,7H16V5H10V3H8V5H2V7H11.57C11.18,8.24 10.36,9.94 9.12,11.5C8.32,10.5 7.62,9.42 7.07,8.5H5.07C5.75,9.79 6.63,11.14 7.67,12.44L3.38,16.7L4.79,18.11L9.06,13.84L11.75,16.53L12.87,15.07M17.5,10H15.5L11,22H13L14.12,19H18.88L20,22H22L17.5,10M14.88,17L16.5,12.67L18.12,17H14.88Z',
  docs: 'M21,5C19.5,4.35 17.86,4 16.16,4C14.46,4 12.82,4.35 11.32,5C9.82,4.35 8.18,4 6.5,4C4.8,4 3.16,4.35 1.66,5V19.65C3.16,19 4.8,18.65 6.5,18.65C8.18,18.65 9.82,19 11.32,19.65C12.82,19 14.46,18.65 16.16,18.65C17.86,18.65 19.5,19 21,19.65V5M3.5,17.14V7.04C4.63,6.7 5.79,6.5 7,6.5V17C5.79,17 4.63,17.2 3.5,17.54M20.5,17.14C19.37,16.8 18.21,16.5 17,16.5V6.5C18.21,6.5 19.37,6.7 20.5,7.04V17.14Z',
}

// route -> 顶栏工具条目配置表（Q2；结构沿用原 FunctionMenu 的 ROUTE_MENUS 条目）：
// 字段 emit=点击后上报的事件名；text(vm)=现算文案（t 读响应式 locale，切语言即时刷新）；
// disabled/active(vm)=可用/高亮谓词；home 线无条目（空数组 -> 工具区整段隐藏）。
// undo/redo 不进工具区：三线撤销重做走全局快捷键（App 按 route 分派）。
const ROUTE_TOOLBARS = {
  [ROUTE_EDITOR]: [
    { emit: 'new-node', icon: ICONS.newNode, text: (vm) => vm.t('menu.newNode'), disabled: (vm) => !vm.hasDoc },
    { emit: 'toggle-connect', icon: ICONS.connect, text: (vm) => (vm.connectMode ? vm.t('menu.connectModeOff') : vm.t('menu.connectMode')), active: (vm) => vm.connectMode },
    { emit: 'export-nir', icon: ICONS.download, text: (vm) => vm.t('menu.exportNir'), disabled: (vm) => !vm.hasDoc },
    { emit: 'export-json', icon: ICONS.download, text: (vm) => vm.t('menu.exportJson'), disabled: (vm) => !vm.hasDoc },
  ],
  [ROUTE_NWB]: [
    { emit: 'export-data', icon: ICONS.download, text: (vm) => vm.t('menu.exportLabels'), disabled: (vm) => !vm.hasDataFile },
  ],
  [ROUTE_EDF]: [
    { emit: 'export-data', icon: ICONS.download, text: (vm) => vm.t('menu.exportEvents'), disabled: (vm) => !vm.hasDataFile },
  ],
  [ROUTE_HOME]: [],
}

export default {
  name: 'AppTopBar',
  components: { FunctionMenu },
  props: {
    // 顶层 route：决定工具区条目（ROUTE_TOOLBARS 查表）
    route: {
      type: String,
      default: ROUTE_HOME
    },
    // 编辑器线是否已载入模型（管"新建节点/导出 .nir/导出 JSON"可用态）
    hasDoc: {
      type: Boolean,
      default: false
    },
    // 数据线是否已打开文件（管"导出打标结果/导出标注"可用态；页壳 label-state 上报）
    hasDataFile: {
      type: Boolean,
      default: false
    },
    // 编辑器连线模式（管"连线模式"条目文案与高亮态）
    connectMode: {
      type: Boolean,
      default: false
    }
  },
  emits: ['switch-route', 'open-file', 'show-docs', 'new-node', 'toggle-connect', 'export-nir', 'export-json', 'export-data'],
  computed: {
    ICONS() {
      return ICONS
    },
    ROUTE_HOME() {
      return ROUTE_HOME
    },
    // 当前 route 的工具条目（查表现算文案/谓词；locale 与 props 变化即时刷新）
    toolbarItems() {
      const entries = ROUTE_TOOLBARS[this.route] || []
      return entries.map((entry, i) => ({
        key: `${entry.emit}:${i}`,
        icon: entry.icon,
        text: entry.text(this),
        disabled: entry.disabled ? entry.disabled(this) : false,
        active: entry.active ? entry.active(this) : false,
        entry,
      }))
    },
  },
  methods: {
    t,
    // 模板里可直接调 t()
    onToolClick(item) {
      if (item.disabled) return
      this.$emit(item.entry.emit)
    },
    openFileBrowser() {
      this.$refs.fileInput.click()
    },
    // 选中文件只上报原始 File，不在这里解析——类型识别/路由/加载统一在 App 层
    handleFileSelect(event) {
      const file = event.target.files[0]
      if (file) {
        this.$emit('open-file', file)
      }
      // 清空 input 值，允许重复选择同一文件
      event.target.value = ''
    },
    // 语言切换（中/En toggle）：直调 i18n setLocale，全界面即时刷新
    toggleLocale() {
      setLocale(locale.value === 'zh' ? 'en' : 'zh')
    },
  }
}
</script>

<style scoped>
.app-topbar {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  height: 48px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 12px;
  background: var(--sv-bg-panel);
  border-bottom: 1px solid var(--sv-border-strong);
  box-shadow: var(--sv-inset-highlight);
  /* 高于编辑器浮层 1400、低于 Element Plus 弹窗（2000+） */
  z-index: 1500;
}

.tb-left {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.tb-right {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

/* 品牌按钮：logo + 产品名合为一个按钮，点击回主页 */
.tb-brand {
  display: flex;
  align-items: center;
  gap: 8px;
  height: 36px;
  padding: 0 10px;
  background: transparent;
  border: none;
  border-radius: var(--sv-radius);
  cursor: pointer;
  color: var(--sv-text-primary);
  transition: background-color 0.15s ease;
}

.tb-brand:hover {
  background: var(--sv-bg-node-hover);
}

.tb-brand-logo {
  width: 24px;
  height: 24px;
  color: var(--sv-primary-hover);
  flex: none;
}

.tb-brand-text {
  font-size: 15px;
  font-weight: 700;
  white-space: nowrap;
}

/* 工具/通用按钮：图标 + 文字的紧凑条目 */
.tb-tool {
  display: flex;
  align-items: center;
  gap: 6px;
  height: 32px;
  padding: 0 10px;
  background: transparent;
  border: 1px solid transparent;
  border-radius: var(--sv-radius);
  cursor: pointer;
  color: var(--sv-text-regular);
  font-family: var(--sv-font);
  font-size: 14px;
  white-space: nowrap;
  transition: background-color 0.15s ease, color 0.15s ease;
}

.tb-tool:hover {
  background: var(--sv-bg-node-hover);
  color: var(--sv-text-primary);
}

/* 连线模式等激活态：强调色描边 + 高亮文字 */
.tb-tool-active {
  background: var(--sv-bg-node-hover);
  border-color: var(--sv-primary);
  color: var(--sv-primary-hover);
}

/* 禁用态：弱化且不可点（title 仍给文案说明） */
.tb-tool:disabled {
  opacity: 0.45;
  cursor: not-allowed;
  background: transparent;
  color: var(--sv-text-regular);
}

.tb-icon {
  width: 16px;
  height: 16px;
  flex: none;
  color: var(--sv-text-secondary);
}

.tb-tool:hover .tb-icon,
.tb-tool-active .tb-icon {
  color: var(--sv-primary-hover);
}

/* 工具区与通用区之间的分隔线 */
.tb-divider {
  width: 1px;
  height: 20px;
  background: var(--sv-border-strong);
  margin: 0 4px;
  flex: none;
}

/* 窄屏：只留图标不折行（文字藏进 title 提示） */
@media (max-width: 900px) {
  .tb-tool span {
    display: none;
  }
  .tb-tool {
    padding: 0 8px;
  }
}
</style>
