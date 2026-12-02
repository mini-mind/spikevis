/**
 * ONNX -> NIR 导入转换层（纯逻辑层：零 Vue / 零 DOM / 零 npm 依赖，node 可测，可整目录搬迁）。
 *
 * 模块分工：
 * - errors.js   错误结构 {code, params}（OnnxConversionError），码表见该文件头注释
 * - proto.js    protobuf wire format 手写解析（parseOnnxModel；字段号对照 onnx 1.23.2 的 onnx.proto）
 * - graph.js    拓扑排序 / 生产者-消费者索引 / 形状传播 / 不支持算子收集
 * - map.js      ONNX 算子 -> NIR 原语映射表（单一事实源，UI 展示支持范围直接读它）
 * - convert.js  convertOnnxToNir(graph, opts) -> NirDocument（必过 validateDocument，否则抛错）
 *
 * 对 core/nir 的消费全部经由 ../nir/index.js 桶出口，不直引具体文件（含复用
 * calculateConvOutput 的卷积输出公式，保证与 NIR 侧推断同一实现）。
 *
 * 入口用法：
 *   import { parseOnnxModel, convertOnnxToNir } from '.../core/onnx/index.js';
 *   const { graph } = parseOnnxModel(new Uint8Array(arrayBuffer));
 *   const doc = convertOnnxToNir(graph, { reluAsLif: false, vThreshold: 1.0, tau: 0.02 });
 *   // doc 可直接走 core/nir 的 writeNir / validateDocument / 编辑管线
 *
 * 明确不支持（见 map.js 的 UNSUPPORTED_COMMON_OPS 与 proto.js 的错误码）：
 * external data、sparse_initializer、segment 分块、FLOAT16 及以下位宽、非张量类型、
 * Sigmoid/Tanh/Softmax/Reshape 等无 NIR 原语的算子（MaxPool 默认拒绝，maxPoolAsAvg
 * 选项开启时替换为 AvgPool2d 并在文档顶层 warnings 明示）、动态形状输入。
 * BatchNormalization 按推理模式折叠进唯一前驱 Conv/Gemm/MatMul；不满足折叠前提
 * 报 bn-unfoldable（见 convert.js 3d 与 errors.js 码表）。
 */

export { OnnxConversionError, isOnnxConversionError, conversionError } from './errors.js';
export {
  parseOnnxModel,
  WireReader,
  forEachField,
  ONNX_DTYPES,
} from './proto.js';
export {
  topologicalOrder,
  collectUnsupported,
  propagateShapes,
  buildProducerIndex,
  buildConsumerIndex,
} from './graph.js';
export { ONNX_OP_MAP, SUPPORTED_OPS, UNSUPPORTED_COMMON_OPS } from './map.js';
export { convertOnnxToNir, DEFAULT_CONVERT_OPTS } from './convert.js';
export { estimateActivationScales, readRateScalesFromNir } from './rateScale.js';
