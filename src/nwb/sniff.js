/**
 * 文件类型内容嗅探（自动识别轮）：临时起一个 NWB worker，把文件字节写 MEMFS
 * 试开 HDF5，检查根级是否含 /units 或 /general 组（NWB 顶层结构标记）。
 *
 * 用途：扩展名定不了路由的文件（.h5 / .hdf5 / 未知扩展名）在切视图前先嗅探；
 * 路由映射本身在 src/io/fileRouter.js（纯函数），本文件只负责"把 File 变成嗅探结果"。
 * worker 用完即 terminate（一次性，不与 NwbSession 共享——嗅探在选路阶段，
 * 正式打开仍走 DataView.openFile 的既有会话路径，不重写加载器）。
 */

import { NwbWorkerClient } from './worker/client.js';

/**
 * 嗅探文件内容。返回 { hdf5, isNwbLike, detail? }：
 *  - hdf5: h5wasm 能否按 HDF5 打开（打不开不是错误，是嗅探结论之一）；
 *  - isNwbLike: 根级含 /units 或 /general 组（Group）；
 *  - detail: 人读的补充说明（失败原因等，可缺省）。
 * worker 起不来 / 超时等基础设施故障也归一为 hdf5:false（上层按 NIR 试读，
 * 两条都失败时统一报"无法识别的文件类型"），原始错误进 detail 供控制台排查。
 */
export async function sniffFileHdf5(file) {
  const client = new NwbWorkerClient();
  try {
    await client.init();
    const res = await client.sniffBytes(file);
    return {
      hdf5: res.hdf5 === true,
      isNwbLike: res.isNwbLike === true,
      ...(res.detail ? { detail: String(res.detail) } : {}),
    };
  } catch (e) {
    console.error('[sniff] 嗅探 worker 失败，按非 HDF5 处理:', e);
    return { hdf5: false, isNwbLike: false, detail: e?.message ?? String(e) };
  } finally {
    client.terminate();
  }
}
