/**
 * useSimResults — 仿真运行结果与画布着色输入（从 App.vue 原样拆出；分层轮）。
 *
 * 服务连接（客户端/状态/导出）在 simulationService；这里只持有"运行结果"
 * （本页参考 + 各后端）与偏差阈值，并把结果现算成画布着色输入（发放率/偏差
 * 映射到当前层局部名）。结果对象用 shallowRef 整体替换——内部的 Float32Array
 * 不做深度响应式代理。
 */

import { ref, shallowRef, computed } from 'vue';
import { firingRatesOf, buildSimDiff } from '../../components/sim/index.js';

/**
 * @param {{ selectedNode: import('vue').Ref<Object|null>,
 *           qualifyLocal: (name:string)=>string, localOfQualified: (q:string)=>string|null }} deps
 */
export function useSimResults({ selectedNode, qualifyLocal, localOfQualified }) {
  const simVisible = ref(false);
  const simLocalResult = shallowRef(null); // 本页 JS 引擎结果（对比的参考）
  const simBackendRuns = shallowRef([]); // [{ backend, result }]
  const simDiffThreshold = ref(1e-3); // 偏差阈值（对比表高亮与画布虚线框共用）
  // 探针节点名：画布选中同步，带当前层前缀（引擎的 records 键是全路径名）
  const simProbeName = computed(() => (selectedNode.value ? qualifyLocal(selectedNode.value.id) : ''));

  // 本页运行结果回存（面板跑完 JS 引擎后上报）
  const onSimLocalResult = (result) => {
    simLocalResult.value = result || null;
  };
  // 后端结果回存：同一后端重跑覆盖旧记录，新后端追加
  const onSimBackendRun = ({ backend, result }) => {
    const kept = simBackendRuns.value.filter((run) => run.backend !== backend);
    kept.push({ backend, result });
    simBackendRuns.value = kept;
  };
  // 换了文件：旧文件的仿真结果与新图对不上，一并清掉（着色/探针/对比从零开始）
  const resetSimResults = () => {
    simLocalResult.value = null;
    simBackendRuns.value = [];
  };

  // 画布着色输入：发放率/偏差从结果现算，并把全路径名映射到当前层局部名
  // （与校验问题标记同一做法；当前层没有的节点不着色）
  const simRatesView = computed(() => {
    const result = simLocalResult.value;
    if (!result || !result.records) return null;
    const rates = firingRatesOf(result);
    const out = {};
    for (const [name, r] of Object.entries(rates)) {
      const local = localOfQualified(name);
      if (local) out[local] = r;
    }
    return Object.keys(out).length > 0 ? out : null;
  });
  const simDiffView = computed(() => {
    const diff = buildSimDiff(simLocalResult.value, simBackendRuns.value);
    if (!diff) return null;
    const out = {};
    for (const [name, d] of Object.entries(diff)) {
      const local = localOfQualified(name);
      if (local) out[local] = d;
    }
    return Object.keys(out).length > 0 ? out : null;
  });

  return {
    simVisible,
    simLocalResult,
    simBackendRuns,
    simDiffThreshold,
    simProbeName,
    simRatesView,
    simDiffView,
    onSimLocalResult,
    onSimBackendRun,
    resetSimResults,
  };
}
