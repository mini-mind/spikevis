/**
 * nwbService — 当前 NWB 会话的只读访问 + 内存 NWB 字节打开入口（App 层实现；分层轮新增）。
 *
 * 收拢原先的两条跨模块通道：
 *  - App 从 NwbView 实例上捕会话（activeViewRef.sessionRaw 反射）再包成只读适配器
 *    传给 SimPanel 的 :nwb-source prop——现在 NwbView 自己把适配器推进本服务
 *    （setSession，时机与原 label-state 事件驱动的捕获一致），消费方经
 *    stimulusService（桥 1）取用，SimPanel 不知道 NWB 的存在；
 *  - NwbView.openBytes 原先是组件内部方法——现在挂到本服务成为对外入口（桥 2：
 *    任何模块拿到 NWB 字节都能请求数据线打开它），NwbView 挂载时 attach 实现。
 *
 * 会话适配器是浅引用（shallowRef）：内部的 Float64Array 不做深度响应式代理。
 * @typedef {Object} NwbSpikeSource
 * @property {number} unitsCount 单元数
 * @property {number[]} unitIds 单元 id（按行号对齐）
 * @property {number} durationS 录入时长（秒）
 * @property {(unitRow:number)=>Float64Array} getSpikeTimes 读某单元的放电时刻（秒，升序）
 * @typedef {Object} NwbService
 * @property {import('vue').ShallowRef<NwbSpikeSource|null>} session 当前会话只读适配器（null = 没有已打开的 NWB）
 * @property {(page:{openBytes:(bytes:Uint8Array, name?:string)=>Promise<void>})=>void} attach 页壳（NwbView）注册打开入口
 * @property {()=>void} detach 页壳注销（连同会话适配器一并清空）
 * @property {(adapter:NwbSpikeSource|null)=>void} setSession 页壳上报会话适配器（换文件/关闭时置 null 或新值）
 * @property {(bytes:Uint8Array, name?:string)=>Promise<void>} openBytes 打开内存中的 NWB 字节（走数据线页壳既有打开路径）
 */

import { shallowRef } from 'vue';

/** @returns {NwbService} */
export function createNwbService() {
  const session = shallowRef(null);
  let openBytesImpl = null;

  function attach(page) {
    openBytesImpl = page.openBytes;
  }

  function detach() {
    openBytesImpl = null;
    session.value = null;
  }

  function setSession(adapter) {
    session.value = adapter || null;
  }

  async function openBytes(bytes, name = 'simulation.nwb') {
    if (!openBytesImpl) {
      throw new Error('nwbService: NWB 页壳未挂载，无法打开内存中的 NWB 字节');
    }
    return openBytesImpl(bytes, name);
  }

  return { session, attach, detach, setSession, openBytes };
}
