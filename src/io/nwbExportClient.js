/**
 * 仿真 -> NWB 导出（桥 2 客户端侧薄包装）。
 *
 * 把当前编辑器文档在本机仿真服务上跑一遍，服务端把发放型节点的脉冲写成 NWB 2.x
 * 文件（/units 表），返回字节；调用方用 new File([bytes], name) 包一层即可走
 * NwbView.openBytes / NwbSession.open 的既有打开路径。
 *
 * 这里只做参数兜底与请求转发：真正的工作（序列化 .nir、f32 base64、超时与错误
 * 归类）都在 simClient 的闭包私有 request 里，所以 simClient.createSimClient 上
 * 追加了同形的 exportNwb(doc, opts) 方法（/export-nwb），本模块不复制那套逻辑。
 *
 * opts 全部可省，省略时的缺省（与 SimPanel 面板缺省口径一致）：
 *   backend 'reference'（服务端永远可用）；dt 1e-3；steps 1000；
 *   inputs 未给时按文档 Input 端口生成泊松刺激（500 Hz、幅值 20、固定种子
 *   20261130，与测试夹具同一配方，保证发放型节点真的有脉冲可看）；
 *   probes 未给时走服务端缺省（全部 Output 节点，与 /run 一致——直通记录不带
 *   v/spikes 观测量时会得到 400 no-units，要全图单元请显式传 ['*']）。
 *
 * 错误：SimClientError 原样抛出（code 供界面查文案），本模块不加包装。
 */

import { poisson } from '../core/sim/stimuli.js';
import { inputNodesOf } from './nirIO.js';

/** 缺省运行参数（冻结值，与 server/tests/test_nwb_export.py 的夹具配方同源） */
export const SIM_NWB_DEFAULTS = Object.freeze({
  backend: 'reference',
  dt: 1e-3,
  steps: 1000,
  poissonRateHz: 500,
  poissonAmp: 20,
  seed: 20261130,
});

/**
 * 导出当前文档的仿真脉冲为 NWB 字节。
 * @param {ReturnType<import('./simClient.js').createSimClient>} client 已连接的本机服务客户端
 * @param {object} doc 编辑器文档（App 层的核心文档模型）
 * @param {{ backend?: string, dt?: number, steps?: number,
 *           inputs?: Record<string, Float32Array>, probes?: string[],
 *           timeoutMs?: number }} opts
 * @returns {Promise<Uint8Array>} NWB 文件字节
 */
export async function exportSimulationNwb(client, doc, opts = {}) {
  if (!client || typeof client.exportNwb !== 'function') {
    throw new TypeError('exportSimulationNwb 需要 createSimClient 返回的客户端');
  }
  if (!doc) {
    throw new TypeError('exportSimulationNwb 需要编辑器文档');
  }
  const dt = Number.isFinite(opts.dt) && opts.dt > 0 ? Number(opts.dt) : SIM_NWB_DEFAULTS.dt;
  const steps = Number.isInteger(opts.steps) && opts.steps > 0
    ? Number(opts.steps)
    : SIM_NWB_DEFAULTS.steps;
  const inputs = opts.inputs || defaultPoissonInputs(doc, { dt, steps });
  return client.exportNwb(doc, {
    backend: opts.backend || SIM_NWB_DEFAULTS.backend,
    dt,
    steps,
    inputs,
    ...(opts.probes ? { probes: opts.probes } : {}),
    ...(Number.isFinite(opts.timeoutMs) ? { timeoutMs: Number(opts.timeoutMs) } : {}),
  });
}

/**
 * 缺省刺激：文档每个 Input 端口一份泊松 0/1 脉冲（固定种子，同文档同参数可复现）。
 * 幅值放大到 SIM_NWB_DEFAULTS.poissonAmp：下游线性层权重小时 0/1 电流积累不过
 * 阈值，放大后发放型节点才有脉冲可写进 /units。
 */
function defaultPoissonInputs(doc, { dt, steps }) {
  const inputs = {};
  for (const input of inputNodesOf(doc)) {
    const spikes = poisson({
      steps,
      n: input.n,
      rate: SIM_NWB_DEFAULTS.poissonRateHz,
      seed: SIM_NWB_DEFAULTS.seed,
      dt,
    });
    for (let i = 0; i < spikes.length; i += 1) spikes[i] *= SIM_NWB_DEFAULTS.poissonAmp;
    inputs[input.name] = spikes;
  }
  return inputs;
}
