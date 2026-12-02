/**
 * useLabelState — 数据线 label-state 分槽同步（从 App.vue 原样拆出；分层轮）。
 *
 * 每条数据线一个槽（route -> 撤销/重做/有无文件状态）。两条线共用一个槽时，
 * 切视图瞬间菜单读数会短暂显示别线的撤销状态；分槽后菜单按当前 route 只读
 * 本线槽，页壳又在 onActivated 时重发一次当前状态（NwbView/EegView），切回
 * 视图读数立即正确。
 */

import { reactive, computed } from 'vue';
import { ROUTE_NWB, ROUTE_EDF } from '../../io/fileRouter.js';

/**
 * @param {{ route: import('vue').Ref<string>, activeViewRef: import('vue').Ref<Object|null> }} deps
 */
export function useLabelState({ route, activeViewRef }) {
  const EMPTY_LABEL_STATE = { canUndo: false, canRedo: false, undoLabel: '', redoLabel: '', hasFile: false };
  const dataLabelStates = reactive({
    [ROUTE_NWB]: { ...EMPTY_LABEL_STATE },
    [ROUTE_EDF]: { ...EMPTY_LABEL_STATE },
  });
  const makeLabelStateHandler = (r) => (state) => {
    dataLabelStates[r] = { ...EMPTY_LABEL_STATE, ...state };
  };
  const handleNwbLabelState = makeLabelStateHandler(ROUTE_NWB);
  const handleEegLabelState = makeLabelStateHandler(ROUTE_EDF);
  // 菜单"导出打标结果 / 导出标注"可用态读当前 route 的槽（编辑器线不消费该 prop）
  const currentLabelState = computed(() => dataLabelStates[route.value] || EMPTY_LABEL_STATE);
  // 菜单"导出打标结果 / 导出标注"：交给当前数据线页壳（确认框、组装、下载都在页壳内）。
  // 能力探测分派（不按 route 硬编码分支）：NwbView.exportLabels（phy zip）与
  // EegView.exportEvents（标注 TSV）二选一，谁在前景谁接住。
  const handleExportData = () => {
    const dv = activeViewRef.value;
    if (!dv) return;
    if (typeof dv.exportLabels === 'function') {
      dv.exportLabels();
    } else if (typeof dv.exportEvents === 'function') {
      dv.exportEvents();
    }
  };

  return { dataLabelStates, handleNwbLabelState, handleEegLabelState, currentLabelState, handleExportData };
}
