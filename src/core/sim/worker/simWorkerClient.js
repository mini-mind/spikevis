/**
 * 仿真 Worker 客户端：把 runSimulation 放到 module worker 中运行，支持取消；
 * 若当前环境不支持 Worker 或 Worker 启动/运行失败，自动回落到主线程并标注 fallback。
 */
import { runSimulation, SimError } from '../engine.js'

let nextId = 1

/**
 * 发起一次仿真任务，返回 { promise, cancel }。
 * promise 解析为 { result, fallback: boolean }；取消时 reject SimError('cancelled', ...)。
 */
export function startSimTask(doc, opts) {
  let worker = null
  let settled = false
  let rejectFn = null

  const cancel = () => {
    if (settled) return
    settled = true
    if (worker) {
      worker.terminate()
      worker = null
    }
    if (rejectFn) {
      rejectFn(new SimError('cancelled', 'simulation cancelled'))
    }
  }

  const runOnMainThread = () => {
    const result = runSimulation(doc, opts)
    return { result, fallback: true }
  }

  const promise = new Promise((resolve, reject) => {
    rejectFn = reject
    if (typeof Worker === 'undefined') {
      try {
        const out = runOnMainThread()
        settled = true
        resolve(out)
      } catch (e) {
        settled = true
        reject(e)
      }
      return
    }

    try {
      worker = new Worker(new URL('./simWorker.js', import.meta.url), { type: 'module' })
    } catch (e) {
      try {
        const out = runOnMainThread()
        settled = true
        resolve(out)
      } catch (err) {
        settled = true
        reject(err)
      }
      return
    }

    const id = nextId++
    worker.onmessage = (event) => {
      const msg = event.data || {}
      if (msg.id !== id || settled) return
      settled = true
      if (worker) {
        worker.terminate()
        worker = null
      }
      if (msg.ok) {
        resolve({ result: msg.result, fallback: false })
      } else {
        reject(new SimError(msg.code || 'local-failed', msg.message || 'simulation failed'))
      }
    }

    worker.onerror = () => {
      if (settled) return
      if (worker) {
        worker.terminate()
        worker = null
      }
      // Worker 运行异常：回落主线程
      try {
        const out = runOnMainThread()
        settled = true
        resolve(out)
      } catch (err) {
        settled = true
        reject(err)
      }
    }

    try {
      worker.postMessage({ id, doc, opts })
    } catch (e) {
      // 结构化克隆失败等：回落主线程
      if (worker) {
        worker.terminate()
        worker = null
      }
      try {
        const out = runOnMainThread()
        settled = true
        resolve(out)
      } catch (err) {
        settled = true
        reject(err)
      }
    }
  })

  return { promise, cancel }
}
