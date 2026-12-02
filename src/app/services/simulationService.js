/**
 * simulationService — 本机仿真服务的连接与调用（App 层实现；分层轮新增）。
 *
 * 收拢原先的四处直连：App provide 的 'spikevis:simClient'/'spikevis:simStatus'、
 * App 持有的连接状态（版本/后端能力清单）、SimPanel 与 NwbView 各自
 * import 的 io/nwbExportClient（桥 2 客户端）。跨模块通信只经本服务——
 * NwbView 的"从仿真导入"与 SimPanel 的"导出为 NWB"都走 exportNwb。
 *
 * connect/disconnect/run/check 的行为与原 App.onSimConnect/onSimDisconnect、
 * 原面板直连调用逐字一致（错误归类在 io/simClient.js）。
 *
 * @typedef {Object} SimulationService
 * @property {import('vue').Ref<'off'|'connecting'|'online'|'bad-token'|'offline'>} status 连接状态灯
 * @property {import('vue').Ref<string>} serverVersion 服务版本（capabilities 返回；未连接为空）
 * @property {import('vue').Ref<Array<{name:string, installed:boolean, version?:string, error?:string, notes?:string}>>} backends 后端能力清单
 * @property {import('vue').ShallowRef<Object|null>} client createSimClient 实例（null = 未连接）
 * @property {(p:{baseUrl:string, token:string})=>Promise<void>} connect 连接并取能力清单（失败归成状态灯，不抛）
 * @property {()=>void} disconnect 断开（运行结果不在这里，清空后探针/对比数据保留在持有方）
 * @property {(doc:Object, backend:string)=>Promise<Object>} check /check：目标后端对当前文档的支持实测
 * @property {(doc:Object, opts:Object)=>Promise<Object>} run /run：在指定后端上仿真
 * @property {(doc:Object, opts?:Object)=>Promise<Uint8Array>} exportNwb 仿真脉冲导出为 NWB 字节（桥 2 客户端；缺省配方见 exportNwbDefaults）
 * @property {{backend:string, dt:number, steps:number, poissonRateHz:number, poissonAmp:number, seed:number}} exportNwbDefaults 导出缺省配方（"来自仿真"徽标展示用）
 */

import { ref, shallowRef } from 'vue';
import { createSimClient } from '../../io/simClient.js';
import { exportSimulationNwb, SIM_NWB_DEFAULTS } from '../../io/nwbExportClient.js';

/** @returns {SimulationService} */
export function createSimulationService() {
  // off 未连接 | connecting 连接中 | online 已连接 | bad-token 令牌错误 | offline 无法连接
  const status = ref('off');
  const serverVersion = ref('');
  const backends = ref([]);
  const client = shallowRef(null);

  // 连接本机服务：capabilities 一次拿到版本 + 后端清单；失败按错误码归成状态灯
  async function connect({ baseUrl, token }) {
    status.value = 'connecting';
    const c = createSimClient({ baseUrl, token });
    try {
      const caps = await c.capabilities();
      client.value = c;
      backends.value = Array.isArray(caps.backends) ? caps.backends : [];
      serverVersion.value = caps.version ? String(caps.version) : '';
      status.value = 'online';
    } catch (e) {
      client.value = null;
      backends.value = [];
      serverVersion.value = '';
      status.value = e && e.code === 'bad-token' ? 'bad-token' : 'offline';
    }
  }

  // 断开：客户端与能力清单一并清掉（运行结果保留在持有方，探针/对比还能看）
  function disconnect() {
    client.value = null;
    backends.value = [];
    serverVersion.value = '';
    status.value = 'off';
  }

  /** /check（调用方先确认在线，与兼容性面板的守卫一致） */
  function check(doc, backend) {
    return client.value.check(doc, backend);
  }

  /** /run */
  function run(doc, opts = {}) {
    return client.value.run(doc, opts);
  }

  /** /export-nwb（桥 2 客户端薄包装；opts 可全部省略走缺省配方） */
  function exportNwb(doc, opts = {}) {
    return exportSimulationNwb(client.value, doc, opts);
  }

  return {
    status,
    serverVersion,
    backends,
    client,
    connect,
    disconnect,
    check,
    run,
    exportNwb,
    exportNwbDefaults: SIM_NWB_DEFAULTS,
  };
}
