/**
 * 仿真结果分析小工具（sim 模块内公共件）：后端偏差对比与画布着色输入的纯函数。
 *
 * 约定与引擎契约一致：
 * - records = { [节点名]: { shape, output: Float32Array(steps*N), v? } }；
 * - 发放率按 output > 0.5 记一次脉冲（与探针图光栅同一口径）。
 *
 * 分层轮说明：文档图查询（collectNodes/inputNodesOf/nodeAt）挪到了 io/nirIO.js
 * （io/nwbExportClient 与界面件共用）；format3Sig/rateColor 挪到了 io/simFormat.js
 * （editor 画布与 sim 共用一份口径）。本文件只留"仿真运行结果"的分析。
 */

/**
 * 一次运行结果里各节点的发放率（0–1，画布冷热着色用）：
 * 有脉冲的图按"脉冲占比"（output > 0.5 的元素比例）；
 * 全网都没有脉冲时（纯模拟输出，如 LI），退化为"平均输出 / 全网最大平均输出"。
 * 非有限值一律记 0。
 */
export function firingRatesOf(result) {
  const rates = {};
  if (!result || !result.records) return rates;
  const means = {};
  let anySpike = false;
  let maxMean = 0;
  for (const [name, rec] of Object.entries(result.records)) {
    const out = rec.output;
    let spikes = 0;
    let sum = 0;
    if (out && out.length) {
      for (let i = 0; i < out.length; i += 1) {
        if (out[i] > 0.5) spikes += 1;
        sum += out[i];
      }
    }
    const count = out && out.length ? out.length : 1;
    rates[name] = Number.isFinite(spikes / count) ? spikes / count : 0;
    means[name] = Number.isFinite(sum / count) ? sum / count : 0;
    if (spikes > 0) anySpike = true;
    if (means[name] > maxMean) maxMean = means[name];
  }
  // 无脉冲退化口径：模拟输出按均值归一（最大者为 1，其余按比例）
  if (!anySpike && maxMean > 0) {
    for (const name of Object.keys(rates)) rates[name] = means[name] / maxMean;
  }
  return rates;
}

/**
 * 两个同形状输出数组的相对最大偏差：max|a−b| / max(1, max|b|)。
 * b 是参考（本页 JS 引擎结果），a 是被比的后端结果。
 * 形状不一致（元素数不同）返回 NaN，对比表按"形状不一致"显示。
 */
export function relativeDeviation(a, b) {
  if (!a || !b || !a.length || !b.length || a.length !== b.length) return NaN;
  let maxDiff = 0;
  let maxB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxDiff) maxDiff = d;
    const ab = Math.abs(b[i]);
    if (ab > maxB) maxB = ab;
  }
  return maxDiff / Math.max(1, maxB);
}

/**
 * 多后端结果相对本页参考的逐节点最大偏差：{ [节点名]: 偏差 }。
 * 同一节点在多个后端上都有记录时取最差（最大）偏差——画布标红按最坏情况。
 * 没有参考结果（本页没跑过）返回 null。
 */
export function buildSimDiff(localResult, backendRuns) {
  if (!localResult || !localResult.records || !Array.isArray(backendRuns) || backendRuns.length === 0) return null;
  const diff = {};
  for (const run of backendRuns) {
    if (!run || !run.result || !run.result.records) continue;
    for (const [name, rec] of Object.entries(run.result.records)) {
      const ref = localResult.records[name];
      const dev = relativeDeviation(rec.output, ref && ref.output);
      if (!Number.isFinite(dev)) continue;
      if (!(name in diff) || dev > diff[name]) diff[name] = dev;
    }
  }
  return Object.keys(diff).length > 0 ? diff : null;
}
