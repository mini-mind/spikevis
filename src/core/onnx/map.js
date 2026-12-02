/**
 * ONNX 算子 -> NIR 原语映射表（单一事实源，导出给 UI 展示支持范围用）。
 *
 * 对照 operatorTable.js 的 SERIALIZABLE_TYPES（= 官方 nir 1.0.8 的 __all_ir，19 种）调整：
 * 任务书草拟的 MaxPool / Sigmoid / Tanh 在 NIR 1.0.8 里**没有对应可序列化原语**
 * （池化只有 AvgPool2d / SumPool2d，二者语义与 max/逻辑函数都不同，不能假替），
 * 因此这三个算子进拒绝清单（UNSAFE 常用算子的原因见 UNSUPPORTED_COMMON_OPS）。
 * Flatten 恰好 NIR 有原语，按 direct 映射；Identity / Constant / Add 走内联/融合。
 *
 * status 取值：
 * - 'direct'       单节点直接映射成 NIR 原语；
 * - 'needs-fusion' 只有在与相邻算子构成融合模式时才可转换（Add 并入前驱的 bias）；
 * - 'optional-lif' 有 reluAsLif 分支：默认出 Threshold，选项开时出 LIF。
 *
 * 不在本表的算子一律拒绝（collectUnsupported）；本表但模式不满足
 * （如 MatMul 的权重输入不是常量 initializer）在转换期抛具体错误。
 */

/** 映射表本体：{ onnxOp, nirType, weightMapping, attrMapping, status } */
export const ONNX_OP_MAP = [
  {
    onnxOp: 'Gemm',
    nirType: 'Affine',
    status: 'direct',
    weightMapping: 'weight = (transB=0 时转置 B，否则原样)*alpha -> [out,in]；bias = beta*C(+融合进来的 Add b)，无 C/b 时补零',
    attrMapping: 'alpha/beta 乘入权重与偏置；transB 0/1 决定权重取向；transA=1 拒绝（NIR 无转置原语）',
  },
  {
    onnxOp: 'MatMul',
    nirType: 'Linear',
    status: 'direct',
    weightMapping: 'weight = B 转置 -> [out,in]（B 必须是常量 initializer）；后接可融合 Add 时改出 Affine(weight, bias=b)',
    attrMapping: '无属性；仅支持二维权重输入',
  },
  {
    onnxOp: 'Conv',
    nirType: 'Conv1d / Conv2d',
    status: 'direct',
    weightMapping: 'weight 原样 [C_out, C_in, k...]；bias [C_out]（缺则补零）；input_shape 取激活输入的空间形状',
    attrMapping: 'pads 全 0 -> valid；对称且 = floor((k-1)/2) 且 stride/dilation=1 -> same；auto_pad=VALID 同 valid；group/dilation/stride 需各维一致（NIR 侧为标量）；其余取值拒绝（NIR padding 只有 same/valid 两个字符串）',
  },
  {
    onnxOp: 'AveragePool',
    nirType: 'AvgPool2d',
    status: 'direct',
    weightMapping: 'kernel_size/stride/padding 按 [h, w] 数组写入（strides 缺省=kernel；ONNX pads 须上下对称）',
    attrMapping: 'ceil_mode=1 拒绝（NIR 公式是 floor）；仅支持 2d 池（kernel_shape 长度 2）',
  },
  {
    onnxOp: 'ReLU',
    nirType: 'Threshold / IF / LIF',
    status: 'optional-lif',
    weightMapping: '默认 reluMode=threshold 出 Threshold(threshold=0)；reluMode=if-rate 出速率形态 IF（r=1/rateDt、v_threshold=1、v_reset=0，上游线性层权重/偏置按激活尺度 λ 归一化，尺度表写入节点与图 metadata）；reluAsLif 开时改出 LIF',
    attrMapping: '无属性',
  },
  {
    onnxOp: 'Flatten',
    nirType: 'Flatten',
    status: 'direct',
    weightMapping: 'input_type = 激活输入形状（剥批量维）；start_dim = max(axis-1, 0)（批量剥离对齐）；end_dim = -1',
    attrMapping: 'axis 缺省 1',
  },
  {
    onnxOp: 'Identity',
    nirType: null,
    status: 'direct',
    weightMapping: '内联：删节点，消费端直连其输入张量（边直连）',
    attrMapping: '无属性',
  },
  {
    onnxOp: 'Constant',
    nirType: null,
    status: 'direct',
    weightMapping: '内联：value 张量属性并入常量表（initializer 同等对待），节点删除',
    attrMapping: '仅支持 tensor 型 value；value_float/value_int 等标量形式拒绝',
  },
  {
    onnxOp: 'Add',
    nirType: null,
    status: 'needs-fusion',
    weightMapping: 'bias 融合：一路输入须是前驱 MatMul/Gemm 的输出，另一路须是常量向量 [N] 或 [1,N]；融合后前驱 Gemm bias=C+b、MatMul 改出 Affine',
    attrMapping: '无属性；两路都是计算张量（残差相加等）不融合 -> 报错',
  },
  {
    onnxOp: 'BatchNormalization',
    nirType: null,
    status: 'needs-fusion',
    weightMapping: '推理折叠进唯一前驱 Conv/Gemm/MatMul（1:1 消费）：W\'=W·γ/√(var+eps)（按输出通道），b\'=(b−mean)·γ/√(var+eps)+β，无 bias 先补零；折叠后 BN 节点删除、输出直通',
    attrMapping: 'eps 参与折叠（缺省 1e-5）；输入须恰 5 个（training_mode 拒绝）；非 1:1 消费 / 前驱不可折叠 / 参数非常量 -> 报错码 bn-unfoldable',
  },
];

/** 受支持算子的 Set（collectUnsupported 与转换层共用） */
export const SUPPORTED_OPS = new Set(ONNX_OP_MAP.map((e) => e.onnxOp));

/**
 * 常见但明确拒绝的算子与原因（文档性质，UI 可直接展示；拒绝本身由
 * "不在 SUPPORTED_OPS"这一事实决定，与本清单无关）。
 */
export const UNSUPPORTED_COMMON_OPS = [
  { op: 'MaxPool', reason: 'NIR 1.0.8 没有最大池化原语（只有 AvgPool2d/SumPool2d）；默认拒绝；maxPoolAsAvg 选项开启时替换为 AvgPool2d（数值语义已变化，界面须明示）' },
  { op: 'Sigmoid', reason: 'NIR 1.0.8 没有可序列化的 Sigmoid 原语' },
  { op: 'Tanh', reason: 'NIR 1.0.8 没有可序列化的 Tanh 原语' },
  { op: 'Softmax', reason: 'NIR 1.0.8 没有对应原语' },
  { op: 'Reshape', reason: 'NIR 无 reshape 原语；旁路直连会造成边两端形状不一致（校验不过），MVP 拒绝' },
  { op: 'Gather', reason: 'NIR 无对应原语' },
  { op: 'Concat', reason: 'NIR 单端口节点不支持多路拼接' },
  { op: 'Transpose', reason: 'NIR 无转置原语' },
];
