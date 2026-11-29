<template>
  <div class="function-menu">
    <!-- 汉堡按钮（挂在 AppTopBar 左区，不再悬浮页面左上角） -->
    <button class="menu-button" :class="{ 'active': isOpen }" :title="t('menu.title')" @click="toggleMenu">
      <svg viewBox="0 0 24 24" fill="currentColor" class="menu-icon">
        <path d="M3 18h18v-2H3v2zm0-5h18v-2H3v2zm0-7v2h18V6H3z"/>
      </svg>
    </button>

    <!-- 菜单面板（Q2 精简）：恰四条——打开文件 / 主页 / 语言切换 / 文档。
         原线段条目（undo/redo/导出/新建/连线/互切/帮助/关于）已收编：
         工具类条目进 AppTopBar 的 route 工具区，帮助与关于合并进"文档"弹窗。 -->
    <div class="menu-panel" :class="{ 'expanded': isOpen }">
      <!-- 打开文件：点开文件选择器，选中后交 App 按类型自动路由（与拖入同一管线） -->
      <div class="menu-item" @click="openAnyFile">
        <svg viewBox="0 0 24 24" fill="currentColor" class="item-icon">
          <path d="M14,2H6A2,2 0 0,0 4,4V20A2,2 0 0,0 6,22H18A2,2 0 0,0 20,20V8L14,2M18,20H6V4H13V9H18V20Z"/>
        </svg>
        <span>{{ t('menu.openFile') }}</span>
      </div>

      <!-- 主页：回主页（switch-route 携带 ROUTE_HOME） -->
      <div class="menu-item" @click="goHome">
        <svg viewBox="0 0 24 24" fill="currentColor" class="item-icon">
          <path d="M12,3L2,12H5V20H11V14H13V20H19V12H22L12,3Z"/>
        </svg>
        <span>{{ t('menu.home') }}</span>
      </div>

      <!-- 语言切换：中/En toggle（直调 i18n setLocale） -->
      <div class="menu-item" @click="toggleLocale">
        <svg viewBox="0 0 24 24" fill="currentColor" class="item-icon">
          <path d="M12.87,15.07L10.33,12.56L10.36,12.53C12.1,10.59 13.12,8.36 13.5,7H16V5H10V3H8V5H2V7H11.57C11.18,8.24 10.36,9.94 9.12,11.5C8.32,10.5 7.62,9.42 7.07,8.5H5.07C5.75,9.79 6.63,11.14 7.67,12.44L3.38,16.7L4.79,18.11L9.06,13.84L11.75,16.53L12.87,15.07M17.5,10H15.5L11,22H13L14.12,19H18.88L20,22H22L17.5,10M14.88,17L16.5,12.67L18.12,17H14.88Z"/>
        </svg>
        <span>{{ t('menu.language') }}</span>
      </div>

      <!-- 文档：打开 DocsDialog（六标签：快速上手 / EEG / NWB / NIR 编辑器 / ONNX 导入 / 关于与许可） -->
      <div class="menu-item" @click="showDocs">
        <svg viewBox="0 0 24 24" fill="currentColor" class="item-icon">
          <path d="M21,5C19.5,4.35 17.86,4 16.16,4C14.46,4 12.82,4.35 11.32,5C9.82,4.35 8.18,4 6.5,4C4.8,4 3.16,4.35 1.66,5V19.65C3.16,19 4.8,18.65 6.5,18.65C8.18,18.65 9.82,19 11.32,19.65C12.82,19 14.46,18.65 16.16,18.65C17.86,18.65 19.5,19 21,19.65V5M3.5,17.14V7.04C4.63,6.7 5.79,6.5 7,6.5V17C5.79,17 4.63,17.2 3.5,17.54M20.5,17.14C19.37,16.8 18.21,16.5 17,16.5V6.5C18.21,6.5 19.37,6.7 20.5,7.04V17.14Z"/>
        </svg>
        <span>{{ t('menu.docs') }}</span>
      </div>
    </div>

    <!-- 隐藏的统一文件输入：选中原始 File 上报 App（经 AppTopBar 转发），不在这里解析 -->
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
 * FunctionMenu：汉堡菜单（Q2 起为 AppTopBar 左区的子组件，只含"菜单按钮 + 面板"）。
 * 菜单面板恰四条：打开文件 / 主页 / 语言切换 / 文档。
 *  - 工具类条目（新建节点 / 连线模式 / 导出 / undo/redo / 视图互切）已收编到
 *    AppTopBar 的 route 工具区（ROUTE_TOOLBARS）或全局快捷键；
 *  - 帮助与关于合并为 DocsDialog，从"文档"条目打开。
 * props：无（四条都是常驻项，不需要 route/hasDoc 等谓词）。
 * emits：open-file(File，原始文件交 App 统一路由) / switch-route('home') / show-docs。
 */
import { t, locale, setLocale } from '../i18n/index.js'
import { ROUTE_HOME } from '../io/fileRouter.js'

export default {
  name: 'FunctionMenu',
  emits: ['open-file', 'switch-route', 'show-docs'],
  data() {
    return {
      isOpen: false
    }
  },
  methods: {
    // 模板里可直接调 t()
    t,
    toggleMenu() {
      this.isOpen = !this.isOpen
    },
    goHome() {
      this.isOpen = false
      this.$emit('switch-route', ROUTE_HOME)
    },
    toggleLocale() {
      setLocale(locale.value === 'zh' ? 'en' : 'zh')
      this.isOpen = false
    },
    // 打开文件：点开本组件内的文件选择器（类型识别与路由在 App.openFileAuto）
    openAnyFile() {
      this.$refs.fileInput.click()
      this.isOpen = false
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
    showDocs() {
      this.isOpen = false
      this.$emit('show-docs')
    }
  }
}
</script>

<style scoped lang="scss">
.function-menu {
  position: relative;
}

.menu-button {
  width: 36px;
  height: 36px;
  background: transparent;
  border: 1px solid transparent;
  border-radius: var(--sv-radius);
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: background-color 0.15s ease;

  &:hover {
    background: var(--sv-bg-node-hover);
  }

  &.active {
    background: var(--sv-bg-node-hover);
    border-color: var(--sv-primary);
  }
}

.menu-icon {
  width: 22px;
  height: 22px;
  color: var(--sv-text-regular);
  transition: transform 0.3s ease;
}

.menu-button.active .menu-icon {
  transform: rotate(90deg);
  color: var(--sv-primary-hover);
}

.menu-panel {
  position: absolute;
  top: 44px;
  left: 0;
  width: 220px;
  background: var(--sv-bg-overlay);
  border: 1px solid var(--sv-border-strong);
  border-radius: var(--sv-radius-lg);
  box-shadow: var(--sv-inset-highlight), var(--sv-shadow-pop);
  overflow: hidden;
  transform-origin: top left;
  transform: scaleY(0);
  opacity: 0;
  transition: all 0.15s cubic-bezier(0.4, 0, 0.2, 1);
  /* 菜单按钮在顶栏内，面板随顶栏层级（1500）浮在页面内容之上 */
  z-index: 1600;

  &.expanded {
    transform: scaleY(1);
    opacity: 1;
  }
}

.menu-item {
  display: flex;
  align-items: center;
  padding: 12px 16px;
  cursor: pointer;
  transition: background-color 0.15s ease;
  color: var(--sv-text-regular);

  &:hover {
    background: var(--sv-bg-node-hover);
    color: var(--sv-text-primary);
  }

  &:first-child {
    border-radius: var(--sv-radius-lg) var(--sv-radius-lg) 0 0;
  }

  &:last-child {
    border-radius: 0 0 var(--sv-radius-lg) var(--sv-radius-lg);
  }

  &:only-child {
    border-radius: var(--sv-radius-lg);
  }
}

.item-icon {
  width: 20px;
  height: 20px;
  margin-right: 12px;
  color: var(--sv-text-secondary);
}

.menu-item span {
  font-size: 14px;
  font-weight: 500;
}
</style>
