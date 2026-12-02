/**
 * nwb 模块对外入口（分层轮约定：模块内部文件不对外，装配只经本文件）。
 *
 * NwbView：NWB 数据打标视图页壳。页壳契约：openFile(file) 打开本线文件、
 * exportLabels() 导出打标结果；会话只读适配器经 src/app 的 nwbService 对外供给
 * （不再经 props/事件外带）。
 */
export { default as NwbView } from './NwbView.vue';
