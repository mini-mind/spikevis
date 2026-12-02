/**
 * shell 模块对外入口（ComfyUI 风格工作台壳层）。
 *
 * LeftToolbar：左侧细图标工具栏与滑出抽屉；
 * RightDock：右侧可折叠、可拖拽宽度的多标签侧栏。
 * 模块内部不依赖任何功能模块，由 App.vue 通过插槽装配各功能模块。
 */
export { default as LeftToolbar } from './LeftToolbar.vue';
export { default as RightDock } from './RightDock.vue';
