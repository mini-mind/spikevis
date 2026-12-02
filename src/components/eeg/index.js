/**
 * eeg 模块对外入口（分层轮约定：模块内部文件不对外，装配只经本文件）。
 *
 * EegView：EDF/EEG 波形浏览与标注视图页壳。页壳契约：openFile(file) 打开本线文件、
 * exportEvents() 导出标注结果。
 */
export { default as EegView } from './EegView.vue';
