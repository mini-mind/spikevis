/**
 * editor 模块对外入口（分层轮约定：模块内部文件不对外，装配只经本文件）。
 *
 * 本模块没有单一"页壳"组件——编辑器树是 App.vue 模板里的多根片段（浮层 + 画布 +
 * 侧栏 + 对话框共用 App 层文档状态，刻意不抽页壳，理由见 App.vue 模板 B5 注释）。
 * 因此入口导出的是 App 装配编辑器树所需的界面件全集；模块内部的互相耦合
 * （NetworkCanvas <-> NodePalette、ModelSidebar -> WeightHeatmap 等）不出模块。
 */
export { default as NetworkCanvas } from './NetworkCanvas.vue';
export { default as ModelSidebar } from './ModelSidebar.vue';
export { default as NodePalette } from './NodePalette.vue';
export { default as NodeSearchModal } from './NodeSearchModal.vue';
export { default as PruneDialog } from './PruneDialog.vue';
export { default as SubgraphBar } from './SubgraphBar.vue';
export { default as CompatPanel } from './CompatPanel.vue';
export { default as SnippetDialog } from './SnippetDialog.vue';
export { default as OnnxImportDialog } from './OnnxImportDialog.vue';
