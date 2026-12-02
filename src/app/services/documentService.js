/**
 * documentService — 编辑器文档状态服务（App 层实现；分层轮新增）。
 *
 * 收拢原先散在三处的文档状态传递：App provide 的 'spikevis:editorDoc'、
 * SimPanel/CompatDialog/PruneDialog 的 :doc prop、SimPanel 的 :file-name prop。
 * ref 本体由 App.vue 的编辑器文档管理逻辑读写（载入/撤销/编辑都整体替换 .value），
 * 消费方只读。文档变更通知 = ref 响应式本身，不另设事件。
 *
 * @typedef {Object} DocumentService
 * @property {import('vue').Ref<Object|null>} doc 当前核心文档模型（不可变对象；null = 未载入）
 * @property {import('vue').Ref<string>} fileName 当前文档名（导出文件名 / "从仿真导入"展示用）
 */

import { ref } from 'vue';

/** @returns {DocumentService} */
export function createDocumentService() {
  /** doc:核心文档模型(不可变);载入/撤销/编辑由 App 层整体替换 */
  const doc = ref(null);
  const fileName = ref('');
  return { doc, fileName };
}
