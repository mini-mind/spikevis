/**
 * 仿真引擎 Web Worker（module worker）：在独立线程里跑 runSimulation，避免长步数仿真卡住界面。
 */
import { runSimulation } from '../engine.js'

self.onmessage = (event) => {
  const { id, doc, opts } = event.data || {}
  try {
    const result = runSimulation(doc, opts)
    self.postMessage({ id, ok: true, result })
  } catch (e) {
    self.postMessage({
      id,
      ok: false,
      code: (e && e.code) || 'local-failed',
      message: (e && e.message) ? String(e.message) : String(e),
    })
  }
}
