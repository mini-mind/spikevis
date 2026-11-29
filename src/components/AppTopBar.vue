<template>
  <!-- 顶栏：fixed 48px，z-index 1500（高于编辑器浮层 1400、低于弹窗）。
       左区 = 品牌按钮（动作电位 logo + Spike Vis，点击回主页）；
       右区 = route 工具区（ROUTE_TOOLBARS 按当前 route 查表生成，home 无条目）
       + 齿轮配置菜单（打开文件 / 语言切换 / 文档——页面无关的通用动作收束于此）。
       有键位的按钮 title 标注快捷键（键位单一事实源在 keymaps.js，
       这里的标注是展示面，测试锁定与键位表一致）。 -->
  <div class="app-topbar">
    <div class="tb-left">
      <button class="tb-brand" :title="t('menu.home')" @click="$emit('switch-route', ROUTE_HOME)">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" class="tb-brand-logo">
          <!-- 品牌 logo：动作电位波形（与 public/logo.svg 同款，内联以便 currentColor 联动主题） -->
          <path d="M 2 14 H 8 L 11.5 4 L 14 17 L 16.5 14 H 22" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <span class="tb-brand-text">Spike Vis</span>
      </button>
    </div>

    <div class="tb-right">
      <!-- route 工具区：条目按 ROUTE_TOOLBARS 查表生成（home 线无条目，整段隐藏）；
           ONNX 来源徽标固定在编辑器工具区开头 -->
      <template v-if="toolbarItems.length > 0">
        <span v-if="onnxSource && route === ROUTE_EDITOR" class="tb-badge">{{ t('status.onnxSource') }}</span>
        <button
          v-for="item in toolbarItems"
          :key="item.key"
          class="tb-tool"
          :class="{ 'tb-tool-active': item.active }"
          :disabled="item.disabled"
          :title="item.title"
          @click="onToolClick(item)"
        >
          <component :is="item.icon" :size="18" :stroke-width="2" class="tb-icon" />
          <span>{{ item.text }}</span>
        </button>
        <div class="tb-divider" />
      </template>

      <!-- 配置菜单（齿轮）：页面无关的通用动作收束于此（打开文件/语言切换/文档），
           顶栏右区只留页面相关按钮 + 这一个常驻入口 -->
      <el-dropdown trigger="click" popper-class="tb-config-popper" @command="onConfigCommand">
        <button class="tb-tool" :title="t('menu.config')">
          <Settings :size="18" :stroke-width="2" class="tb-icon" />
          <span>{{ t('menu.config') }}</span>
        </button>
        <template #dropdown>
          <el-dropdown-menu>
            <el-dropdown-item command="open-file">
              <span class="tb-dd-label">{{ t('menu.openFile') }}</span>
              <span class="tb-dd-keys">Ctrl+O</span>
            </el-dropdown-item>
            <el-dropdown-item command="toggle-language">
              <span class="tb-dd-label">{{ t('menu.language') }}</span>
            </el-dropdown-item>
            <el-dropdown-item command="docs" divided>
              <span class="tb-dd-label">{{ t('menu.docs') }}</span>
              <span class="tb-dd-keys">?</span>
            </el-dropdown-item>
          </el-dropdown-menu>
        </template>
      </el-dropdown>
    </div>

    <!-- 隐藏的统一文件输入：选中原始 File 交 App 的 openFileAuto 按类型路由（与拖入同一管线） -->
    <input
      ref="fileInput"
      type="file"
      accept=".nir,.nwb,.hdf5,.h5,.edf,.bdf,.rec,.onnx"
      style="display: none"
      @change="handleFileSelect"
    />
  </div>
</template>

<script>
/**
 * AppTopBar：全局顶栏。职责：
 *  - 左区品牌按钮（动作电位 logo + "Spike Vis"，点击回主页）；
 *  - 右区 route 工具区：ROUTE_TOOLBARS 映射表按当前 route 查表生成条目，条目事件
 *    原样上报 App（编辑器：新建节点 / 连线模式 / 导出 .nir，工具区开头挂"由 ONNX
 *    转换"来源徽标；NWB：导出打标结果；EDF：导出标注 TSV；home 无条目）。可用/
 *    高亮谓词走 hasDoc / hasDataFile / connectMode props；有键位的条目 title 追加
 *    快捷键标注（keys 字段，与 keymaps.js 键位表一致）；
 *  - 右区齿轮配置菜单：页面无关的通用动作（打开文件 / 语言切换 / 文档）。打开文件
 *    走本组件内的隐藏 input，选中后交 App 统一路由（Ctrl+O 经 App 转发回本组件的
 *    openFileBrowser）；语言切换直调 i18n setLocale；文档 emit show-docs -> App
 *    打开 DocsDialog（? 键直达快捷键总表）。
 * undo/redo/视图互切不在顶栏：undo/redo 走快捷键（App 按 keymaps.js 分派），
 * 视图互切由主页卡片与文件自动路由承担。
 */
import { t, locale, setLocale } from '../i18n/index.js'
import { ROUTE_EDITOR, ROUTE_NWB, ROUTE_EDF, ROUTE_HOME } from '../io/fileRouter.js'
import { Plus, Cable, Download, Settings } from 'lucide-vue-next'

// 条目/齿轮图标（lucide 组件引用，tree-shaking 按需导入；stroke-width 2、颜色
// currentColor 走主题变量）
const ICONS = {
  newNode: Plus,
  connect: Cable,
  download: Download,
  config: Settings,
}

// route -> 顶栏工具条目配置表：
// 字段 emit=点击后上报的事件名；text(vm)=现算文案（t 读响应式 locale，切语言即时刷新）；
// disabled/active(vm)=可用/高亮谓词；keys=该条目的快捷键标注（无键位的条目不写）；
// home 线无条目（空数组 -> 工具区整段隐藏）。
// undo/redo 不进工具区：三线撤销重做走全局快捷键（App 按 keymaps.js 分派）。
const ROUTE_TOOLBARS = {
  [ROUTE_EDITOR]: [
    { emit: 'new-node', icon: ICONS.newNode, text: (vm) => vm.t('menu.newNode'), keys: 'N', disabled: (vm) => !vm.hasDoc },
    { emit: 'toggle-connect', icon: ICONS.connect, text: (vm) => (vm.connectMode ? vm.t('menu.connectModeOff') : vm.t('menu.connectMode')), active: (vm) => vm.connectMode },
    { emit: 'export-nir', icon: ICONS.download, text: (vm) => vm.t('menu.exportNir'), keys: 'Ctrl+S', disabled: (vm) => !vm.hasDoc },
  ],
  [ROUTE_NWB]: [
    { emit: 'export-data', icon: ICONS.download, text: (vm) => vm.t('menu.exportLabels'), keys: 'Ctrl+S', disabled: (vm) => !vm.hasDataFile },
  ],
  [ROUTE_EDF]: [
    { emit: 'export-data', icon: ICONS.download, text: (vm) => vm.t('menu.exportEvents'), keys: 'Ctrl+S', disabled: (vm) => !vm.hasDataFile },
  ],
  [ROUTE_HOME]: [],
}

export default {
  name: 'AppTopBar',
  props: {
    // 顶层 route：决定工具区条目（ROUTE_TOOLBARS 查表）
    route: {
      type: String,
      default: ROUTE_HOME
    },
    // 编辑器线是否已载入模型（管"新建节点/导出 .nir"可用态）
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
    },
    // 编辑器文档是否由 ONNX 转换而来（管"由 ONNX 转换"来源徽标）
    onnxSource: {
      type: Boolean,
      default: false
    }
  },
  emits: ['switch-route', 'open-file', 'show-docs', 'new-node', 'toggle-connect', 'export-nir', 'export-data'],
  computed: {
    ROUTE_HOME() {
      return ROUTE_HOME
    },
    // 徽标 v-if 用：route 常量必须挂到实例上，模板里才能引用（否则解析成 undefined）
    ROUTE_EDITOR() {
      return ROUTE_EDITOR
    },
    // 当前 route 的工具条目（查表现算文案/谓词；locale 与 props 变化即时刷新；
    // title = 文案 + 快捷键标注（有键位的才标，如"导出 .nir（Ctrl+S）"））
    toolbarItems() {
      const entries = ROUTE_TOOLBARS[this.route] || []
      return entries.map((entry, i) => {
        const text = entry.text(this)
        return {
          key: `${entry.emit}:${i}`,
          icon: entry.icon,
          text,
          title: entry.keys ? `${text}（${entry.keys}）` : text,
          disabled: entry.disabled ? entry.disabled(this) : false,
          active: entry.active ? entry.active(this) : false,
          entry,
        }
      })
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
    // 齿轮配置菜单分派（页面无关的通用动作：打开文件 / 语言切换 / 文档）
    onConfigCommand(command) {
      if (command === 'open-file') this.openFileBrowser()
      else if (command === 'toggle-language') this.toggleLocale()
      else if (command === 'docs') this.$emit('show-docs')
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

/* 来源徽标：文档由 ONNX 转换而来时，editor 工具区开头的小徽标（只标来源不做通知） */
.tb-badge {
  display: inline-flex;
  align-items: center;
  height: 22px;
  padding: 0 10px;
  border: 1px solid var(--sv-primary);
  border-radius: 999px;
  color: var(--sv-primary-hover);
  font-family: var(--sv-font);
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
  flex: none;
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
  /* lucide 组件经 :size="18" 定尺寸，这里约束盒宽高与颜色（currentColor 走主题变量） */
  width: 18px;
  height: 18px;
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

/* 窄屏：只留图标不折行（文字藏进 title 提示）；来源徽标一并收起（信息在 title 语义内，
 * 且窄屏下徽标+图标条目单行放不下） */
@media (max-width: 900px) {
  .tb-tool span {
    display: none;
  }
  .tb-tool {
    padding: 0 8px;
  }
  .tb-badge {
    display: none;
  }
}
</style>

<!-- 齿轮配置菜单的弹层样式：el-dropdown 的 popper teleport 到 body，
     scoped 样式覆盖不到，用非 scoped 块 + popper-class 限定 -->
<style>
.tb-config-popper.el-dropdown__popper {
  background: var(--sv-bg-overlay);
  border: 1px solid var(--sv-border-strong);
  box-shadow: var(--sv-shadow-pop);
  border-radius: var(--sv-radius);
}
.tb-config-popper .el-dropdown-menu {
  background: transparent;
  padding: 4px;
  min-width: 200px;
}
.tb-config-popper .el-dropdown-menu__item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  color: var(--sv-text-regular);
  border-radius: var(--sv-radius-sm);
  padding: 7px 10px;
  font-family: var(--sv-font);
  font-size: 14px;
}
.tb-config-popper .el-dropdown-menu__item:not(.is-disabled):hover,
.tb-config-popper .el-dropdown-menu__item:not(.is-disabled):focus {
  background: var(--sv-bg-node-hover);
  color: var(--sv-text-primary);
}
.tb-config-popper .tb-dd-label {
  flex: 1;
}
.tb-config-popper .tb-dd-keys {
  color: var(--sv-text-muted);
  font-family: var(--sv-font-mono);
  font-size: 12px;
}
.tb-config-popper .el-popper__arrow::before {
  border-color: var(--sv-border-strong);
  background: var(--sv-bg-overlay);
}
</style>
