/**
 * ONNX 导入转换的错误结构。
 *
 * 对齐项目模式 {code, params}：UI 层拿到 error.code / error.params 即可出本地化文案，
 * message 是中文正典（与 src/core/nir/validate.js 的 issue 约定一致）。
 *
 * 约定码：
 * - not-onnx              字节根本不是可解析的 ONNX protobuf（含空输入、HDF5 误选等）
 * - bad-proto             wire 层能读但内容不合法（缺 graph、node 无 op_type、维度对不上、环等）
 * - unsupported-ops       有不在映射表里的算子，params.ops 是去重清单（保持首次出现顺序）
 * - unsupported-dtype     initializer 张量用了不支持的数据类型，params.dtype / params.tensor
 * - external-data         initializer 数据在外部文件（ONNX external data），不支持
 * - unsupported-feature   明确不做的 ONNX 特性（segment 分块存储、sparse_initializer 等）
 * - attr-unsupported      算子属性取值超出可映射范围（transA=1、非 same/valid 的 pads 等）
 * - add-not-fusable       Add 无法按 bias 融合模式并入前驱 MatMul/Gemm
 * - bn-unfoldable         BatchNormalization 不满足推理折叠前提（非 1:1 消费、前驱不可折叠、
 *                          参数非常量/缺项、training_mode 等），params.{node, reason}
 * - matmul-nonconst-weight MatMul/Gemm 的权重输入不是常量 initializer
 * - unsupported-pattern   图模式超出受限子集（常量被当激活用、多输出等）
 * - shape-failed          需要形状的地方推不出来（批量剥离后的形状未知等）
 * - invalid-doc           转换产物没过 validateDocument（绝外交出坏文档），params.issues
 */

export class OnnxConversionError extends Error {
  constructor(code, params = {}, message = undefined) {
    super(message || `${code} ${JSON.stringify(params)}`);
    this.name = 'OnnxConversionError';
    this.code = code;
    this.params = params;
  }
}

/** 是否为本模块的错误（UI/测试据此区分转换错误与其他异常） */
export function isOnnxConversionError(e) {
  return e instanceof OnnxConversionError;
}

/** 抛出转换错误的便捷函数（throw conversionError(...)） */
export function conversionError(code, params, message) {
  return new OnnxConversionError(code, params, message);
}
