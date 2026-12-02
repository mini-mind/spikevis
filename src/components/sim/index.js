/**
 * sim 模块对外入口（分层轮约定：模块内部文件不对外，装配只经本文件）。
 *
 * SimPanel：仿真能力面板（App 装配到编辑器树右侧）；
 * firingRatesOf / buildSimDiff：仿真结果分析（App 层把结果映射成画布着色输入）。
 */
export { default as SimPanel } from './SimPanel.vue';
export { firingRatesOf, buildSimDiff } from './analysis.js';
