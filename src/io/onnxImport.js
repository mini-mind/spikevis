/**
 * ONNX 导入的用户侧装配：错误对象 -> 双语文案行。
 *
 * 核心层（src/core/onnx/）只抛 OnnxConversionError{code, params, message}（message
 * 是中文正典）；本模块按 code 出当前语言的文案，并把 params.ops / dtype / tensor
 * 逐个列进行清单。用户可见处不出现内部术语（说"以下算子暂不支持导入"并列算子名，
 * 不说"NIR 原语缺失"这类内部表述；NIR 只作为格式/模式词出现）。
 *
 * 两个调用点：App.vue 的解析阶段失败（parseOnnxModel 抛错，弹窗展示）与
 * OnnxImportDialog 的转换阶段失败（convertOnnxToNir 抛错，对话框内联展示）。
 * 渲染时才调 t()（locale 响应式），本模块不缓存文案。
 */

import { t } from '../i18n/index.js';
import { isOnnxConversionError } from '../core/onnx/index.js';

/** 单个错误对象 -> 文案行（不带标题）；未知 code 回退通用文案 */
function linesForCode(code, params) {
  switch (code) {
    case 'unsupported-ops': {
      // 任务书指定形态："以下算子暂不支持导入" + 算子名清单逐个列
      const ops = Array.isArray(params.ops) ? params.ops.map(String) : [];
      return [t('onnx.errUnsupportedOps'), ...ops];
    }
    case 'unsupported-dtype':
      return [t('onnx.errUnsupportedDtype', { dtype: String(params.dtype ?? '?'), tensor: String(params.tensor ?? '?') })];
    case 'external-data':
      return [t('onnx.errExternalData', { tensor: String(params.tensor ?? '?') })];
    case 'unsupported-feature':
      return [t('onnx.errUnsupportedFeature', { feature: String(params.feature ?? '?') })];
    case 'attr-unsupported':
      return [t('onnx.errAttrUnsupported', { op: String(params.op ?? '?'), attr: String(params.attr ?? '?') })];
    case 'add-not-fusable':
      return [t('onnx.errAddNotFusable')];
    case 'bn-unfoldable':
      return [t('onnx.errBnUnfoldable')];
    case 'matmul-nonconst-weight':
      return [t('onnx.errMatmulNonconstWeight')];
    case 'unsupported-pattern':
      return [t('onnx.errUnsupportedPattern')];
    case 'shape-failed':
      return [t('onnx.errShapeFailed')];
    case 'invalid-doc': {
      // 转换产物没过一致性检查：逐条列出检查问题（与编辑器载入后的校验清单同源）
      const issues = Array.isArray(params.issues) ? params.issues : [];
      const items = issues.slice(0, 8).map((i) => (i && i.message) ? String(i.message) : JSON.stringify(i));
      return [t('onnx.errInvalidDoc'), ...items];
    }
    case 'not-onnx':
      return [t('onnx.errNotOnnx')];
    case 'bad-proto':
      return [t('onnx.errBadProto')];
    default:
      return [t('onnx.errGeneric')];
  }
}

/**
 * 错误 -> { title, lines }（调用点直接渲染）。
 * 非转换错误（读取失败等）也归一成通用文案，附原始 message 便于排查。
 */
export function onnxErrorLines(err) {
  if (isOnnxConversionError(err)) {
    return { title: t('onnx.errTitle'), lines: linesForCode(err.code, err.params || {}) };
  }
  const detail = err && err.message ? String(err.message) : '';
  return { title: t('onnx.errTitle'), lines: detail ? [t('onnx.errGeneric'), detail] : [t('onnx.errGeneric')] };
}
