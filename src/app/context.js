/**
 * 应用服务容器（分层轮新增；不引第三方依赖，只用 Vue 的 provide/inject）。
 *
 * App.vue 是唯一的装配点：它创建全部服务实例并 provideAppContext；功能模块
 * 只经 useService/useAppContext 取用具名服务，彼此之间不直接 import
 * （组件模块能 import 的 app 层文件只有本文件）。服务接口（JSDoc 类型）定义在
 * 各服务文件里，见 docs/dev/README.md 的服务表。
 */

import { provide, inject } from 'vue';

/** inject 键（带 spikevis: 前缀防撞名） */
const APP_CONTEXT_KEY = 'spikevis:appContext';

/**
 * 组装应用上下文。services = { document, simulation, nwb, stimulus }，
 * 键名即服务名（useService(name) 用）。冻结防装配外的改写。
 * @param {Record<string, object>} services
 * @returns {Readonly<Record<string, object>>}
 */
export function createAppContext(services) {
  return Object.freeze({ ...services });
}

/** 在装配组件（App.vue）的 setup 里挂上下文；只能在 setup 期调用 */
export function provideAppContext(ctx) {
  provide(APP_CONTEXT_KEY, ctx);
  return ctx;
}

/** 取整个上下文；未装配（测试外裸用组件）时抛错，不做静默降级 */
export function useAppContext() {
  const ctx = inject(APP_CONTEXT_KEY, null);
  if (!ctx) {
    throw new Error('useAppContext: 应用上下文未装配（服务容器只在 App.vue setup 里创建）');
  }
  return ctx;
}

/** 按名取服务 */
export function useService(name) {
  const ctx = useAppContext();
  const svc = ctx[name];
  if (!svc) {
    throw new Error(`useService: 上下文里没有名为 "${name}" 的服务（可用: ${Object.keys(ctx).join(', ')}）`);
  }
  return svc;
}
