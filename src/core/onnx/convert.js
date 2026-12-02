/**
 * ONNX 图 -> NirDocument 转换（受限子集，算子清单见 map.js）。
 *
 * 关键约定（也是与官方 NIR 生态对齐的地方）：
 * - 批量维剥离：ONNX 激活张量第 0 维按批量维处理，NIR 侧形状剥掉它（NIR Linear/Affine
 *   的类型推导天然不带批量维，与 nirtorch 从 PyTorch 转出的约定一致）。ONNX 输入
 *   rank>=2 剥，rank<=1 原样保留。
 * - Gemm/MatMul 的权重输入（B）、Conv 的 W/b 必须来自 initializer 或 Constant 内联；
 *   非常量权重报 matmul-nonconst-weight。
 * - Gemm 语义 alpha*trans(A)*trans(B) + beta*C：transA=1 拒绝（NIR 无转置原语）；
 *   alpha 乘进权重、beta 乘进 C；融合进来的 Add 向量不参与 beta 缩放（ONNX 语义里
 *   它在 Gemm 之后单独相加）。无 C 且无融合向量时 bias 补零（严格等价）。
 * - MatMul 无融合 bias 出 Linear，有则出 Affine。
 * - Add 只作为 bias 融合：一路是前驱 MatMul/Gemm 的输出、另一路是常量向量 [N]/[1,N]；
 *   融合后 Add 的输出张量改接到前驱输出（多个消费者同享）。
 * - BatchNormalization 只按推理模式折叠进唯一前驱 Conv/Gemm/MatMul（1:1 消费）：
 *   W' = W·γ/√(var+eps)（按输出通道），b' = (b−mean)·γ/√(var+eps) + β（无 bias 先补零）。
 *   折叠后 BN 节点删除、输出直通；任一折叠前提不满足即抛 bn-unfoldable（不保留 BN 节点，
 *   NIR 无对应原语）。Add 直接跟在 BN 后（Gemm->BN->Add）不受支持：bias 融合先于折叠，
 *   Add 的即时前驱是 BN 时抛 add-not-fusable。
 * - MaxPool 默认拒绝（NIR 无最大池化原语）；maxPoolAsAvg 选项开启时替换成 AvgPool2d
 *   （kernel/stride/padding 同 AveragePool 约束，ceil_mode/非对称 pads/3d/ dilation 拒绝），
 *   并在返回文档顶层只读 warnings 数组追加 {code:'maxpool-as-avg', node, nir}——语义已变化，
 *   界面必须明示。
 * - ReLU -> Threshold(threshold=zeros(形状))；reluAsLif 开 -> LIF，参数数组形状 = 该点
 *   输入形状（剥批量维；NIR 的类型推导按参数数组形状来，必须逐点匹配）。
 * - ONNX graph inputs（不在常量表里的）-> NIR Input 节点，graph outputs -> NIR Output
 *   节点；形状未知报 shape-failed（NIR 推断要求 Input 形状已知）。
 * - 节点命名：ONNX 名可能为空/重复/含 HDF5 非法字符（'/' 会变成嵌套组），统一
 *   sanitize + 去重（后缀 _1、_2...），空名回退为算子小写名。
 * - 产物必须过 validateDocument，不过抛 invalid-doc（带 issue 列表），绝不交出坏文档。
 *
 * 对 core/nir 的消费全部经由 ../nir/index.js 桶出口（无直引）。图记录构造用
 * makeNodeRecord + 直接填 fields——makeNodeRecord 本就是"新建可变记录"的出口，而
 * setNodeField/setEdges 是对已有文档做不可变编辑的路径，构造期逐字段走文档变换是
 * O(n^2) 克隆，故不走那条路（分工见 nir/document.js 头注释）。
 * 本模块不修改传入的 graph（parse 结果保持可复用）；预处理在内部副本上做。
 */

import { OnnxConversionError } from './errors.js';
import { SUPPORTED_OPS } from './map.js';
import { collectUnsupported, topologicalOrder, propagateShapes, buildProducerIndex } from './graph.js';
import {
  makeNodeRecord,
  createDocument,
  validateDocument,
  numericValue,
  stringValue,
} from '../nir/index.js';

/** convertOnnxToNir 的默认选项 */
export const DEFAULT_CONVERT_OPTS = {
  reluMode: 'threshold', // 'threshold' | 'if-rate'（默认 'threshold' 向后兼容；'if-rate' 时 ReLU -> IF 速率形态）
  reluAsLif: false,      // reluMode='threshold' 时有效：ReLU -> LIF（true）还是 Threshold（false，默认）
  vThreshold: 1.0,       // reluAsLif 时 LIF 的 v_threshold
  tau: 0.02,             // reluAsLif 时 LIF 的 tau（r=1、v_leak=0、v_reset=0）
  rateScales: null,      // reluMode='if-rate' 时各 ReLU 节点尺度 λ（{name: λ} / estimateActivationScales 返回值 / 数组；缺省全 1.0）
  rateSteps: 64,         // reluMode='if-rate' 推荐仿真步数 T（写入 metadata 与返回 rateScales 表）
  rateDt: 1.0,           // reluMode='if-rate' 参考步长 dt（IF 节点 r=1/rateDt，使每步增量 = 归一化电流）
  maxPoolAsAvg: false,   // MaxPool -> AvgPool2d 语义替换开关（默认拒绝 MaxPool）
  version: '1.0.8',      // 写进 NirDocument 的版本串（官方库可读）
};

const VALID_RELU_MODES = new Set(['threshold', 'if-rate']);

// ---- 小工具 ----

function f32(shape, fill) {
  const data = new Float32Array(shape.reduce((a, b) => a * b, 1));
  if (fill !== undefined) data.fill(fill);
  return numericValue('f32', shape, data);
}

function i64Scalar(n) {
  return numericValue('i64', [], BigInt64Array.from([BigInt(n)]));
}

function i64Array(values) {
  return numericValue('i64', [values.length], BigInt64Array.from(values.map((n) => BigInt(n))));
}

/** ONNX 形状 -> NIR 形状：批量维剥离（rank>=2 剥第 0 维）。接受数组或 propagateShapes 的 {dims} */
function nirShape(shape, where) {
  const dims = Array.isArray(shape) ? shape : (shape ? shape.dims : null);
  if (!dims || dims.some((d) => d == null)) {
    throw new OnnxConversionError('shape-failed', { where },
      `${where} 的形状未知（ONNX 侧没有 value_info 且传播不出），NIR 需要确切形状`);
  }
  return dims.length >= 2 ? dims.slice(1) : [...dims];
}

/** 2D 张量转置（同 dtype 新 TypedArray） */
function transpose2d(tensor) {
  const [d0, d1] = tensor.dims;
  const out = new tensor.data.constructor(d0 * d1);
  for (let i = 0; i < d0; i += 1) {
    for (let j = 0; j < d1; j += 1) out[j * d0 + i] = tensor.data[i * d1 + j];
  }
  return { ...tensor, dims: [d1, d0], data: out };
}

/** 向量逐元素加（同 dtype；本层只做精确值合并，不引入浮点新语义） */
function addVectors(a, b, where) {
  if (a.data.length !== b.data.length || a.dtype !== b.dtype) {
    throw new OnnxConversionError('add-not-fusable', { where },
      `融合偏置相加时形状/类型不一致：[${a.data.length}] ${a.dtype} vs [${b.data.length}] ${b.dtype}`);
  }
  const out = new a.data.constructor(a.data.length);
  for (let i = 0; i < a.data.length; i += 1) out[i] = a.data[i] + b.data[i];
  return numericValue(a.dtype, [out.length], out);
}

/** 标量乘（alpha/beta 缩放；非浮点 dtype 直接拒绝） */
function scaleVector(value, factor, where) {
  if (factor === 1) return value;
  if (value.dtype !== 'f32' && value.dtype !== 'f64') {
    throw new OnnxConversionError('attr-unsupported', { where, dtype: value.dtype },
      `${where} 要求缩放系数!=1，但数据是 ${value.dtype}，非浮点不支持缩放`);
  }
  const out = new value.data.constructor(value.data.length);
  for (let i = 0; i < value.data.length; i += 1) out[i] = value.data[i] * factor;
  return numericValue(value.dtype, [...value.shape], out);
}

/** dims 全维乘积（空 dims = 标量 = 1） */
function productOf(dims) {
  return dims.reduce((a, b) => a * b, 1);
}

/**
 * 沿指定轴按每切片因子数组缩放张量（BN 折叠用）：factors[axisIndex] 逐切片乘。
 * 因子在 float64 域计算后写回原 dtype（单次舍入，与 numpy float64 参考实现逐位对齐）。
 * 返回保持 parse 侧 TensorValue 约定（.dims；constTensors 的消费方都按 .dims 读），
 * 原张量不动——常量表条目可能是共享 initializer 的引用，替换只发生在本模块副本上。
 */
function scaleAlongAxis(tensor, axis, factors) {
  const outer = productOf(tensor.dims.slice(0, axis));
  const n = tensor.dims[axis];
  const inner = productOf(tensor.dims.slice(axis + 1));
  const out = new tensor.data.constructor(tensor.data.length);
  for (let o = 0; o < outer; o += 1) {
    for (let c = 0; c < n; c += 1) {
      const f = factors[c];
      const base = (o * n + c) * inner;
      for (let i = 0; i < inner; i += 1) out[base + i] = tensor.data[base + i] * f;
    }
  }
  return { name: tensor.name, dtype: tensor.dtype, dtypeOnnx: tensor.dtypeOnnx, dims: [...tensor.dims], data: out };
}

/** 属性读取器（kind 不符即抛 attr-unsupported） */
function makeAttrReader(node) {
  const label = node.name || node.opType;
  const fail = (attr, expect) => {
    throw new OnnxConversionError('attr-unsupported', { op: node.opType, attr, node: label },
      `算子 '${label}'(${node.opType}) 的属性 '${attr}' 不是 ${expect}`);
  };
  return {
    float(name, dflt) {
      const a = node.attrs[name];
      if (!a) return dflt;
      if (a.kind !== 'float') fail(name, 'float');
      return a.value;
    },
    int(name, dflt) {
      const a = node.attrs[name];
      if (!a) return dflt;
      if (a.kind !== 'int') fail(name, 'int');
      return a.value;
    },
    ints(name, dflt) {
      const a = node.attrs[name];
      if (!a) return dflt;
      if (a.kind !== 'ints') fail(name, 'ints');
      return [...a.value];
    },
    string(name, dflt) {
      const a = node.attrs[name];
      if (!a) return dflt;
      if (a.kind !== 'string') fail(name, 'string');
      return a.value;
    },
  };
}

/**
 * convertOnnxToNir(graph, opts) -> NirDocument
 *
 * graph: parseOnnxModel(bytes).graph；opts 见 DEFAULT_CONVERT_OPTS。
 * 抛 OnnxConversionError（码见 errors.js 头注释）；成功返回已冻结、validateDocument
 * 全过的文档。
 */
/**
 * 图预处理（不修改传入 graph）：检查白名单、拓扑排序、形状传播、Constant/Identity 内联、
 * Add 偏置融合、BN 推理折叠、以及节点 NIR 命名。供 convertOnnxToNir 与
 * estimateActivationScales 共享，保证两处节点名与折叠权重逐位一致。
 */
export function prepareOnnxGraph(graph, options) {
  // 1. 拒绝清单：不在映射表里的算子一律先拦下（错误清单 = 去重的 opType 首现序列）。
  //    MaxPool 仅在 maxPoolAsAvg 开启时放进白名单（语义替换，见 buildMaxPoolAsAvg）；
  //    默认关闭 = MaxPool 照旧进拒绝清单。
  const supportedOps = options.maxPoolAsAvg ? new Set([...SUPPORTED_OPS, 'MaxPool']) : SUPPORTED_OPS;
  const unsupported = collectUnsupported(graph, supportedOps);
  if (unsupported.length > 0) {
    throw new OnnxConversionError('unsupported-ops', { ops: unsupported },
      `模型含不受支持的算子（NIR 1.0.8 无对应原语或未纳入映射表）：${unsupported.join(', ')}`);
  }

  // 2. 拓扑序与形状传播（ONNX 不保证节点顺序；形状给 Threshold/LIF/IF 参数与 Output 用）
  const order = topologicalOrder(graph);
  const shapes = propagateShapes(graph);

  // 3. 工作副本（按对象身份索引，ONNX 节点名可空可重复，不能按名找）
  const nodes = graph.nodes.map((n) => ({
    ...n,
    inputs: [...n.inputs],
    removed: false,
    biasAdds: [], // 融合进本节点的偏置向量（TensorValue 数组）
    nirName: null,
  }));
  const workOf = new Map();
  graph.nodes.forEach((n, i) => workOf.set(n, nodes[i]));
  const producer = buildProducerIndex(graph);
  const graphOutputs = graph.outputs.map((vi) => ({ ...vi })); // 拷贝，避免改 parse 结果
  const constTensors = { ...graph.initializers }; // initializer + Constant 内联，名字 -> TensorValue

  const activeProducerOf = (tensor) => {
    const p = producer.get(tensor);
    if (!p) return null;
    const w = workOf.get(p);
    return w && !w.removed ? w : null;
  };

  // 3a. Constant 内联：value 张量并入常量表，节点删除
  for (const w of nodes) {
    if (w.opType !== 'Constant') continue;
    const attr = w.attrs.value;
    if (!attr || attr.kind !== 'tensor' || !attr.value) {
      throw new OnnxConversionError('attr-unsupported', { op: 'Constant', attr: 'value', node: w.name || 'Constant' },
        `Constant 节点 '${w.name || '(unnamed)'}' 只有 tensor 型 value 属性受支持（value_float/value_int 等标量形式拒绝）`);
    }
    for (const t of w.outputs) constTensors[t] = attr.value;
    w.removed = true;
  }

  // 3b. Identity 内联（不动点迭代处理链式 Identity）：消费端与图输出改读其输入张量
  let changed = true;
  while (changed) {
    changed = false;
    for (const w of nodes) {
      if (w.removed || w.opType !== 'Identity') continue;
      const src = w.inputs[0];
      const alias = w.outputs[0];
      for (const m of nodes) {
        if (m.removed) continue;
        m.inputs = m.inputs.map((t) => (t === alias ? src : t));
      }
      for (const vi of graphOutputs) {
        if (vi.name === alias) vi.name = src;
      }
      w.removed = true;
      changed = true;
    }
  }

  // 3c. Add 融合：前驱 MatMul/Gemm 输出 + 常量向量 -> 并入 bias；Add 输出改接前驱输出
  for (const orig of order) {
    const w = workOf.get(orig);
    if (w.opType !== 'Add' || w.removed) continue;
    const [a, b] = w.inputs;
    const pa = activeProducerOf(a);
    const pb = activeProducerOf(b);
    const src = pa && (pa.opType === 'MatMul' || pa.opType === 'Gemm') ? pa
      : (pb && (pb.opType === 'MatMul' || pb.opType === 'Gemm') ? pb : null);
    if (!src) {
      throw new OnnxConversionError('add-not-fusable', { node: w.name || 'Add' },
        `Add '${w.name || '(unnamed)'}' 的两路输入都不是可融合的 MatMul/Gemm 输出（残差相加等模式不受支持）`);
    }
    const otherTensor = src === pa ? b : a;
    const vec = constTensors[otherTensor];
    if (!vec) {
      throw new OnnxConversionError('add-not-fusable', { node: w.name || 'Add' },
        `Add '${w.name || '(unnamed)'}' 的偏置输入 '${otherTensor}' 不是常量 initializer/Constant`);
    }
    const outDims = shapes.get(src.outputs[0]);
    const nOut = outDims && !outDims.dims.some((d) => d == null) ? outDims.dims[outDims.dims.length - 1] : null;
    const vecN = vec.dims.length === 1 ? vec.dims[0]
      : (vec.dims.length === 2 && vec.dims[0] === 1 ? vec.dims[1] : null);
    if (!nOut || !vecN || vecN !== nOut) {
      throw new OnnxConversionError('add-not-fusable', { node: w.name || 'Add' },
        `Add '${w.name || '(unnamed)'}' 的偏置形状 [${vec.dims}] 与前驱 ${src.opType} 输出末维 ${nOut ?? '(未知)'} 不匹配`);
    }
    // 融合：偏置向量记到前驱名下；Add 的输出张量全部改接前驱输出
    src.biasAdds.push(vec);
    const alias = w.outputs[0];
    const srcOut = src.outputs[0];
    for (const m of nodes) {
      if (m.removed) continue;
      m.inputs = m.inputs.map((t) => (t === alias ? srcOut : t));
    }
    for (const vi of graphOutputs) {
      if (vi.name === alias) vi.name = srcOut;
    }
    w.removed = true;
  }

  // 3d. BatchNormalization 推理折叠：折进唯一前驱 Conv/Gemm/MatMul 的 weight/bias。
  //
  // 折叠数学（推理模式，按输出通道 c，s 在 float64 域计算后写回张量 dtype）：
  //   s[c]    = gamma[c] / sqrt(var[c] + eps)
  //   W'[c]   = W[c] * s[c]
  //   b'[c]   = (b[c] - mean[c]) * s[c] + beta[c]   （前驱无 b 视 b = 0）
  // Conv 的 W/b 通过替换常量表条目实现（b 缺失时新建条目并接到 inputs[2]）；
  // Gemm/MatMul 的权重同样替换常量表条目，已有 C 输入与已融合的 biasAdds 逐个按通道
  // 缩放（副本替换，原张量不动），平移项 beta - mean*s 作为新的 biasAdd 追加——
  // MatMul 因 biasAdds 非空自动升级成 Affine（带 bias）。
  //
  // 折叠前提（任一不满足即抛 bn-unfoldable，绝不保留 BN 节点交出半成品）：
  //   - 输入恰 5 个（第 6 个 training_mode = 训练模式，拒绝）；
  //   - gamma/beta/mean/var 全是常量、同浮点 dtype、一维 [C]；
  //   - 前驱是 Conv/Gemm/MatMul，且 BN 是其输出的唯一消费者（1:1；前驱输出同时是
  //     图输出也算多消费者）；前驱 weight/bias/C 张量没有被其他存活节点共享；
  //   - C 与前驱输出通道数一致。
  const BN_FOLDABLE_PREDS = new Set(['Conv', 'Gemm', 'MatMul']);
  const liveConsumersOf = (tensor) => {
    const out = [];
    for (const m of nodes) {
      if (!m.removed && m.inputs.includes(tensor)) out.push(m);
    }
    return out;
  };
  const sharedByOtherLive = (tensor, self) => liveConsumersOf(tensor).some((m) => m !== self);

  for (const orig of order) {
    const bn = workOf.get(orig);
    if (bn.removed || bn.opType !== 'BatchNormalization') continue;
    const label = bn.name || 'BatchNormalization';
    const unfold = (reason) => {
      throw new OnnxConversionError('bn-unfoldable', { node: label, reason },
        `BatchNormalization '${label}' 不可折叠（${reason}）。本转换器只支持推理模式折叠：BN 折进唯一前驱 Conv/Gemm/MatMul 的权重与偏置；请先离线折叠 BN 再导入，或改用含可折叠 BN 的导出`);
    };

    if (bn.inputs.length !== 5) {
      unfold(bn.inputs.length > 5
        ? '带 training_mode 等额外输入（非推理模式）'
        : `输入个数 ${bn.inputs.length} != 5（X/scale/bias/mean/var）`);
    }
    const [xName, gammaName, betaName, meanName, varName] = bn.inputs;
    const gamma = constTensors[gammaName];
    const beta = constTensors[betaName];
    const mean = constTensors[meanName];
    const variance = constTensors[varName];
    if (!gamma || !beta || !mean || !variance) {
      unfold('gamma/beta/mean/var 存在非常量输入（必须是 initializer/Constant）');
    }
    const paramDtypes = new Set([gamma.dtype, beta.dtype, mean.dtype, variance.dtype]);
    if ([gamma, beta, mean, variance].some((t) => t.dtype !== 'f32' && t.dtype !== 'f64')) {
      unfold('gamma/beta/mean/var 存在非浮点 dtype');
    }
    if (paramDtypes.size !== 1) {
      unfold(`gamma/beta/mean/var dtype 不一致（${[...paramDtypes].join('/')}）`);
    }
    const cOut = gamma.dims.length === 1 ? gamma.dims[0] : null;
    if (!cOut || beta.dims.length !== 1 || beta.dims[0] !== cOut
      || mean.dims.length !== 1 || mean.dims[0] !== cOut
      || variance.dims.length !== 1 || variance.dims[0] !== cOut) {
      unfold(`BN 参数不是一维 [C]（gamma=${JSON.stringify(gamma.dims)}, beta=${JSON.stringify(beta.dims)}, mean=${JSON.stringify(mean.dims)}, var=${JSON.stringify(variance.dims)}）`);
    }

    // 前驱与消费关系检查：BN 必须是前驱输出的唯一消费者（1:1），且 BN 自己的
    // 输出至多一个消费者（多消费者 BN 不折叠，任务书明确的 unfoldable 条件；
    // 前驱输出同时是图输出 = 两个消费者，同样不折叠）
    const pred = activeProducerOf(xName);
    if (!pred || !BN_FOLDABLE_PREDS.has(pred.opType)) {
      unfold('前驱不是 Conv/Gemm/MatMul（或没有前驱）');
    }
    const others = liveConsumersOf(pred.outputs[0]).filter((m) => m !== bn);
    if (others.length > 0) {
      unfold(`前驱输出被 ${others.length + 1} 个节点消费（要求 1:1，另有 ${others.map((m) => m.name || m.opType).join(', ')}）`);
    }
    if (graphOutputs.some((vi) => vi.name === pred.outputs[0])) {
      unfold('前驱输出同时是图输出（要求 1:1 消费）');
    }
    const bnConsumers = liveConsumersOf(bn.outputs[0]);
    if (bnConsumers.length > 1) {
      unfold(`BN 输出被 ${bnConsumers.length} 个节点消费（要求至多 1 个：${bnConsumers.map((m) => m.name || m.opType).join(', ')}）`);
    }

    // eps（float 属性，kind 不符由 reader 抛 attr-unsupported）；旧 opset 的 spatial 属性只认 1
    const eps = makeAttrReader(bn).float('eps', 1e-5);
    const spatialAttr = bn.attrs.spatial;
    if (spatialAttr && spatialAttr.kind === 'int' && spatialAttr.value !== 1) {
      unfold('spatial!=1（opset<9 的按激活维归一化语义）');
    }

    // 前驱输出通道数（从权重张量直接推导，比形状传播更稳）
    const weightTensor = constTensors[pred.inputs[1]];
    if (!weightTensor) unfold(`前驱 '${pred.name || pred.opType}' 的权重输入不是常量`);
    const predC = pred.opType === 'Conv' ? weightTensor.dims[0]
      : (pred.opType === 'Gemm' && makeAttrReader(pred).int('transB', 0) === 1
        ? weightTensor.dims[0]
        : weightTensor.dims[weightTensor.dims.length - 1]);
    if (predC !== cOut) {
      unfold(`BN 通道数 ${cOut} 与前驱输出通道数 ${predC} 不一致`);
    }

    // 因子 s = gamma / sqrt(var + eps)（float64 域）
    const s = new Float64Array(cOut);
    for (let c = 0; c < cOut; c += 1) {
      s[c] = gamma.data[c] / Math.sqrt(Number(variance.data[c]) + eps);
    }

    if (pred.opType === 'Conv') {
      // 权重按输出通道（第 0 轴）缩放；共享检查在前（constTensors 替换是全局可见的）
      if (sharedByOtherLive(pred.inputs[1], pred)) {
        unfold(`前驱 Conv 的权重张量 '${pred.inputs[1]}' 被其他节点共享`);
      }
      let biasName = pred.inputs[2];
      let origBias = null;
      if (biasName) {
        origBias = constTensors[biasName];
        if (!origBias) unfold(`前驱 Conv 的 bias 输入 '${biasName}' 不是常量`);
        if (origBias.dims.length !== 1 || origBias.dims[0] !== cOut) {
          unfold(`前驱 Conv 的 bias 形状 ${JSON.stringify(origBias.dims)} 不是 [${cOut}]`);
        }
        if (sharedByOtherLive(biasName, pred)) {
          unfold(`前驱 Conv 的 bias 张量 '${biasName}' 被其他节点共享`);
        }
      } else {
        // 无 bias：b 视为 0，新建常量表条目并接到 Conv 的第 3 个输入
        biasName = `__bn_folded_bias_${nodes.indexOf(bn)}`;
        pred.inputs[2] = biasName;
      }
      constTensors[pred.inputs[1]] = scaleAlongAxis(weightTensor, 0, s);
      // b' = (b − mean)·s + β（b 缺失视为 0）；存 parse 侧 TensorValue 约定（.dims）
      const folded = new gamma.data.constructor(cOut);
      for (let c = 0; c < cOut; c += 1) {
        folded[c] = ((origBias ? origBias.data[c] : 0) - mean.data[c]) * s[c] + beta.data[c];
      }
      constTensors[biasName] = {
        name: biasName, dtype: gamma.dtype, dtypeOnnx: gamma.dtypeOnnx, dims: [cOut], data: folded,
      };
    } else {
      // Gemm / MatMul：权重沿输出通道轴缩放（transB=1 的 B [N,K] 缩第 0 轴，其余缩末轴）
      const weightAxis = pred.opType === 'Gemm' && makeAttrReader(pred).int('transB', 0) === 1
        ? 0
        : weightTensor.dims.length - 1;
      if (sharedByOtherLive(pred.inputs[1], pred)) {
        unfold(`前驱 ${pred.opType} 的权重张量 '${pred.inputs[1]}' 被其他节点共享`);
      }
      constTensors[pred.inputs[1]] = scaleAlongAxis(weightTensor, weightAxis, s);
      if (pred.opType === 'Gemm' && pred.inputs[2]) {
        const cTensor = constTensors[pred.inputs[2]];
        if (!cTensor) unfold(`前驱 Gemm 的 C 输入 '${pred.inputs[2]}' 不是常量`);
        if (sharedByOtherLive(pred.inputs[2], pred)) {
          unfold(`前驱 Gemm 的 C 张量 '${pred.inputs[2]}' 被其他节点共享`);
        }
        // C 是 [N] 或 [1,N]：沿末轴缩放，使 beta*C 语义变为 s⊙(beta*C)
        constTensors[pred.inputs[2]] = scaleAlongAxis(cTensor, cTensor.dims.length - 1, s);
      }
      // 已融合的 biasAdds 逐个按通道缩放（列表项换成缩放副本，原向量不动——
      // 同一常量向量可能被别处引用）
      pred.biasAdds = pred.biasAdds.map((v) => scaleAlongAxis(v, v.dims.length - 1, s));
      // 平移项 beta - mean*s 追加为新的 biasAdd（构建期按 ONNX 语义在 beta*C 与各
      // 融合向量之后相加，数学上与 b' = (b−mean)s + β 逐项等价）；biasAdds 条目
      // 与 constTensors 同约定（.dims），buildLinearLike 按 dims 读
      const shift = new gamma.data.constructor(cOut);
      for (let c = 0; c < cOut; c += 1) shift[c] = beta.data[c] - mean.data[c] * s[c];
      pred.biasAdds.push({ name: '', dtype: gamma.dtype, dtypeOnnx: gamma.dtypeOnnx, dims: [cOut], data: shift });
    }

    // 折叠收尾：BN 输出张量直通前驱输出，BN 节点删除（与 Add 融合同一套改接法）
    const alias = bn.outputs[0];
    const srcOut = pred.outputs[0];
    for (const m of nodes) {
      if (m.removed) continue;
      m.inputs = m.inputs.map((t) => (t === alias ? srcOut : t));
    }
    for (const vi of graphOutputs) {
      if (vi.name === alias) vi.name = srcOut;
    }
    bn.removed = true;
  }

  // 4. 命名：sanitize + 去重（保留原名可读性；空名回退算子小写），顺序与构建期一致
  const used = new Set();
  const uniqueName = (raw, fallback) => {
    const base = (raw || '').replace(/[^A-Za-z0-9_.-]/g, '_') || fallback;
    if (!used.has(base)) {
      used.add(base);
      return base;
    }
    let i = 1;
    while (used.has(`${base}_${i}`)) i += 1;
    const name = `${base}_${i}`;
    used.add(name);
    return name;
  };

  const inputNirNames = new Map();
  for (const vi of graph.inputs) {
    if (constTensors[vi.name]) continue;
    inputNirNames.set(vi.name, uniqueName(vi.name, 'input'));
  }
  for (const orig of order) {
    const w = workOf.get(orig);
    if (w.removed) continue;
    w.nirName = uniqueName(w.name, w.opType.toLowerCase());
  }
  const outputNirNames = graphOutputs.map((vi) => uniqueName(vi.name, 'output'));

  return {
    order,
    shapes,
    nodes,
    workOf,
    producer,
    activeProducerOf,
    graphOutputs,
    constTensors,
    inputNirNames,
    outputNirNames,
  };
}

/**
 * convertOnnxToNir(graph, opts) -> NirDocument
 *
 * graph: parseOnnxModel(bytes).graph；opts 见 DEFAULT_CONVERT_OPTS。
 * 抛 OnnxConversionError（码见 errors.js 头注释）；成功返回已冻结、validateDocument
 * 全过的文档。
 */
export function convertOnnxToNir(graph, opts = {}) {
  const options = { ...DEFAULT_CONVERT_OPTS, ...opts };
  if (!VALID_RELU_MODES.has(options.reluMode)) {
    throw new OnnxConversionError('attr-unsupported', { op: 'ReLU', attr: 'reluMode', value: options.reluMode },
      `reluMode 只支持 'threshold' 或 'if-rate'，得到 '${options.reluMode}'`);
  }
  const isIfRate = options.reluMode === 'if-rate';
  if (isIfRate) {
    if (!Number.isInteger(options.rateSteps) || options.rateSteps <= 0) {
      throw new OnnxConversionError('attr-unsupported', { op: 'ReLU', attr: 'rateSteps', value: options.rateSteps },
        `rateSteps 必须是正整数，得到 ${options.rateSteps}`);
    }
    if (typeof options.rateDt !== 'number' || !Number.isFinite(options.rateDt) || options.rateDt <= 0) {
      throw new OnnxConversionError('attr-unsupported', { op: 'ReLU', attr: 'rateDt', value: options.rateDt },
        `rateDt 必须是有限正数，得到 ${options.rateDt}`);
    }
  }

  const {
    order,
    shapes,
    nodes,
    workOf,
    activeProducerOf,
    graphOutputs,
    constTensors,
    inputNirNames,
    outputNirNames,
  } = prepareOnnxGraph(graph, options);
  const warnings = []; // 文档顶层只读返回（maxPoolAsAvg 语义替换等，界面明示用）

  const children = {};
  const edgePairs = [];
  const edgeSeen = new Set();
  const addEdge = (src, dst) => {
    const key = `${src}\u0000${dst}`;
    if (edgeSeen.has(key)) return;
    edgeSeen.add(key);
    edgePairs.push([src, dst]);
  };

  // 张量 -> 产出它的 NIR 节点名（激活数据流；常量不在其中）
  const tensorSource = new Map();

  // if-rate 速率转换上下文：解析每个 ReLU 的尺度 λ，并沿线性层传播权重/偏置归一化系数。
  // 数学约定（Diehl 2015 / Rueckauer 2017 数据归一化）：
  //   设输入张量当前信号尺度 s_in（仿真时间平均 = analog / s_in），目标输出尺度 s_out：
  //   - 若线性/卷积层输出（经齐次算子 AveragePool/MaxPool/Flatten）全部流向同一 ReLU_l，
  //     取 s_out = λ_l，并将该层权重乘 (s_in / s_out)、偏置除以 s_out；
  //     随后 IF_l 取 r = 1/rateDt、v_threshold = 1.0、v_reset = 0.0，每步 Δv = a_l / λ_l，
  //     发放率 ≈ ReLU(a_l) / λ_l，输出尺度 = λ_l。
  //   - 若 ReLU_l 上游并非可吸收的线性层（例如 Input -> ReLU），s_in != λ_l，
  //     IF_l 取 v_threshold = λ_l / s_in，发放率同样 ≈ ReLU(a_l) / λ_l。
  //   - 最后一个 IF_L 之后的读出层（s_in = λ_L, s_out = 1.0）权重乘 λ_L、偏置不变，
  //     因此输出时间平均直接等于原模拟 logits，无需外部再乘尺度。
  const reluLambdas = new Map(); // workNode -> lambda
  const tensorScale = new Map(); // tensorName -> current signal scale
  const rateNodeTable = {};
  const outputScaleTable = {};
  const HOMOGENEOUS_OPS = new Set(['AveragePool', 'MaxPool', 'Flatten']);
  const liveConsumersOfTensor = (tensor) => {
    const out = [];
    for (const m of nodes) {
      if (!m.removed && m.inputs.includes(tensor)) out.push(m);
    }
    return out;
  };
  const isGraphOutputTensor = (tensor) => graphOutputs.some((vi) => vi.name === tensor);

  if (isIfRate) {
    const rawScales = options.rateScales;
    let reluIdx = 0;
    for (const orig of order) {
      const w = workOf.get(orig);
      if (w.removed || w.opType !== 'ReLU') continue;
      let lam = 1.0;
      if (Array.isArray(rawScales)) {
        if (reluIdx < rawScales.length) lam = rawScales[reluIdx];
      } else if (rawScales && typeof rawScales === 'object') {
        if (rawScales.scales && w.nirName in rawScales.scales) lam = rawScales.scales[w.nirName];
        else if (rawScales.byOnnxName && w.name && w.name in rawScales.byOnnxName) lam = rawScales.byOnnxName[w.name];
        else if (w.nirName in rawScales) lam = rawScales[w.nirName];
        else if (w.name && w.name in rawScales) lam = rawScales[w.name];
      }
      if (typeof lam !== 'number' || !Number.isFinite(lam) || lam <= 0) {
        throw new OnnxConversionError('attr-unsupported',
          { op: 'ReLU', attr: 'rateScales', node: w.name || w.nirName, value: lam },
          `ReLU '${w.name || w.nirName}' 的速率尺度 λ 必须是有限正数，得到 ${lam}`);
      }
      reluLambdas.set(w, lam);
      reluIdx += 1;
    }
  }

  /** 沿齐次无偏置算子向前追踪：若张量所有下游终点都是同一个 ReLU，返回该 ReLU，否则 null */
  const findUniqueDownstreamRelu = (tensor) => {
    if (isGraphOutputTensor(tensor)) return null;
    const consumers = liveConsumersOfTensor(tensor);
    if (consumers.length === 0) return null;
    let target = null;
    for (const c of consumers) {
      let leaf = null;
      if (c.opType === 'ReLU') {
        leaf = c;
      } else if (HOMOGENEOUS_OPS.has(c.opType)) {
        leaf = findUniqueDownstreamRelu(c.outputs[0]);
      } else {
        return null;
      }
      if (!leaf) return null;
      if (target && target !== leaf) return null;
      target = leaf;
    }
    return target;
  };

  // 4a. NIR Input 节点：graph inputs 里非常量的（常量输入只是权重来源，不建节点）
  for (const vi of graph.inputs) {
    if (constTensors[vi.name]) continue; // ONNX 允许 input 同时是 initializer（常量输入）
    const shape = nirShape(vi.shape, `graph input '${vi.name}'`);
    const node = makeNodeRecord('Input');
    node.fields.shape = i64Array(shape);
    const nirName = inputNirNames.get(vi.name);
    children[nirName] = node;
    tensorSource.set(vi.name, nirName);
    if (isIfRate) tensorScale.set(vi.name, 1.0);
  }

  // 激活输入的 NIR 来源（计算节点输出或 NIR Input 节点）
  const activationOf = (w, tensor) => {
    const p = activeProducerOf(tensor);
    if (p) {
      if (!p.nirName) {
        throw new OnnxConversionError('bad-proto', { node: w.name || w.opType, tensor },
          `节点 '${w.name || w.opType}' 的输入 '${tensor}' 的产出者还没有 NIR 节点（内部错误）`);
      }
      return p.nirName;
    }
    if (tensorSource.has(tensor)) return tensorSource.get(tensor);
    if (constTensors[tensor]) {
      throw new OnnxConversionError('unsupported-pattern', { node: w.name || w.opType, tensor },
        `常量张量 '${tensor}' 被当作激活输入（节点 '${w.name || w.opType}'），NIR 无常量源节点，该模式不受支持`);
    }
    throw new OnnxConversionError('bad-proto', { node: w.name || w.opType, tensor },
      `节点 '${w.name || w.opType}' 的输入 '${tensor}' 找不到产出者`);
  };

  // ---- 各算子的 NIR 字段构造 ----

  const buildLinearLike = (w) => {
    const attrs = makeAttrReader(w);
    const weightTensor = constTensors[w.inputs[1]];
    if (!weightTensor) {
      throw new OnnxConversionError('matmul-nonconst-weight', { node: w.name || w.opType, input: w.inputs[1] },
        `节点 '${w.name || w.opType}' 的权重输入 '${w.inputs[1]}' 不是常量 initializer/Constant（动态权重不受支持）`);
    }
    if (weightTensor.dims.length !== 2) {
      throw new OnnxConversionError('attr-unsupported', { op: w.opType, attr: 'weight', node: w.name || w.opType },
        `节点 '${w.name || w.opType}' 的权重是 ${weightTensor.dims.length} 维（${JSON.stringify(weightTensor.dims)}），目前只支持二维`);
    }
    // NIR weight 语义 [out, in]（与 torch Linear / nirtorch 一致）：
    // B [K,N]（transB=0 的 Gemm、所有 MatMul）要转置；B [N,K]（transB=1 的 Gemm）原样。
    const transB = w.opType === 'Gemm' ? attrs.int('transB', 0) : 0;
    if (w.opType === 'Gemm' && attrs.int('transA', 0) !== 0) {
      throw new OnnxConversionError('attr-unsupported', { op: 'Gemm', attr: 'transA', node: w.name || w.opType },
        `Gemm '${w.name || w.opType}' 的 transA=1 不受支持（NIR 无转置原语）`);
    }
    let weight = transB === 0 ? transpose2d(weightTensor) : { ...weightTensor };

    // bias 合成顺序按 ONNX 语义：先 beta*C，再加融合向量（融合向量不缩放），最后都没有则补零
    const alpha = w.opType === 'Gemm' ? attrs.float('alpha', 1) : 1;
    const beta = w.opType === 'Gemm' ? attrs.float('beta', 1) : 1;
    let bias = null;
    if (w.opType === 'Gemm' && w.inputs[2]) {
      const c = constTensors[w.inputs[2]];
      if (!c) {
        throw new OnnxConversionError('matmul-nonconst-weight', { node: w.name || w.opType, input: w.inputs[2] },
          `Gemm '${w.name || w.opType}' 的 C 输入 '${w.inputs[2]}' 不是常量`);
      }
      let dims = c.dims;
      let data = c.data;
      if (dims.length === 2 && dims[0] === 1) {
        dims = [dims[1]];
        data = data.slice(0, dims[1]);
      }
      if (dims.length !== 1) {
        throw new OnnxConversionError('attr-unsupported', { op: 'Gemm', attr: 'C', node: w.name || w.opType },
          `Gemm '${w.name || w.opType}' 的 C 形状 [${c.dims}] 不是 [N] 或 [1,N]，无法当 bias`);
      }
      bias = scaleVector(numericValue(c.dtype, dims, data), beta, `Gemm '${w.name || w.opType}' 的 beta`);
    }
    for (const vec of w.biasAdds) {
      const dims = vec.dims.length === 2 ? [vec.dims[1]] : [...vec.dims];
      const data = vec.dims.length === 2 ? vec.data.slice(0, vec.dims[1]) : vec.data;
      const v = numericValue(vec.dtype, dims, data);
      bias = bias ? addVectors(bias, v, w.name || w.opType) : v;
    }
    if (!bias) bias = f32([weight.dims[0]], 0);

    weight = scaleVector(
      numericValue(weight.dtype, [...weight.dims], weight.data),
      alpha, `Gemm '${w.name || w.opType}' 的 alpha`,
    );
    return { weight, bias };
  };

  const buildConv = (w) => {
    const attrs = makeAttrReader(w);
    const weightTensor = constTensors[w.inputs[1]];
    if (!weightTensor) {
      throw new OnnxConversionError('matmul-nonconst-weight', { node: w.name || w.opType, input: w.inputs[1] },
        `Conv '${w.name || w.opType}' 的权重输入 '${w.inputs[1]}' 不是常量`);
    }
    const rank = weightTensor.dims.length;
    if (rank !== 3 && rank !== 4) {
      throw new OnnxConversionError('attr-unsupported', { op: 'Conv', attr: 'weight', node: w.name || w.opType },
        `Conv '${w.name || w.opType}' 的权重是 ${rank} 维（NIR Conv1d/Conv2d 分别要 3/4 维 [C_out, C_in, k...]）`);
    }
    const nirType = rank === 3 ? 'Conv1d' : 'Conv2d';
    const ndim = rank - 2;
    const kernel = weightTensor.dims.slice(2);
    const strides = attrs.ints('strides', Array(ndim).fill(1));
    const dilations = attrs.ints('dilations', Array(ndim).fill(1));
    const group = attrs.int('group', 1);
    const autoPad = attrs.string('auto_pad', 'NOT_SET');

    // NIR 侧参数存储（对照官方 all_types 实测）：Conv1d 的 stride/dilation 是标量，
    // Conv2d 是 [h, w] 数组（标量存储会让形状推断的逐维取值失败）；groups 一律标量。
    const strideValue = () => (nirType === 'Conv1d' ? i64Scalar(strides[0]) : i64Array(strides));
    const dilationValue = () => (nirType === 'Conv1d' ? i64Scalar(dilations[0]) : i64Array(dilations));

    // padding 映射：NIR 卷积 padding 只有 'same' / 'valid' 两个字符串
    let padding = null;
    if (autoPad === 'VALID') {
      padding = 'valid';
    } else if (autoPad === 'SAME_UPPER' || autoPad === 'SAME_LOWER') {
      if (strides[0] !== 1 || dilations[0] !== 1) {
        throw new OnnxConversionError('attr-unsupported', { op: 'Conv', attr: 'auto_pad', node: w.name || w.opType },
          `Conv '${w.name || w.opType}' 的 auto_pad=${autoPad} 且 stride/dilation!=1：NIR 'same' 语义只覆盖 stride=1，拒绝`);
      }
      padding = 'same';
    } else if (autoPad !== 'NOT_SET') {
      throw new OnnxConversionError('attr-unsupported', { op: 'Conv', attr: 'auto_pad', node: w.name || w.opType },
        `Conv '${w.name || w.opType}' 的 auto_pad='${autoPad}' 不受支持`);
    } else {
      const pads = attrs.ints('pads', Array(ndim * 2).fill(0));
      if (pads.length !== ndim * 2) {
        throw new OnnxConversionError('attr-unsupported', { op: 'Conv', attr: 'pads', node: w.name || w.opType },
          `Conv '${w.name || w.opType}' 的 pads=${JSON.stringify(pads)} 长度不是 ${ndim * 2}`);
      }
      if (pads.every((p) => p === 0)) {
        padding = 'valid';
      } else {
        const begin = pads.slice(0, ndim);
        const end = pads.slice(ndim);
        const uniformStride = strides.every((s) => s === strides[0]);
        const uniformDilation = dilations.every((d) => d === dilations[0]);
        const sameOk = uniformStride && uniformDilation && strides[0] === 1 && dilations[0] === 1
          && begin.every((p, i) => p === end[i] && p === Math.floor((kernel[i] - 1) / 2));
        if (!sameOk) {
          throw new OnnxConversionError('attr-unsupported', { op: 'Conv', attr: 'pads', node: w.name || w.opType },
            `Conv '${w.name || w.opType}' 的 pads=${JSON.stringify(pads)} 无法映射成 'same'/'valid'（NIR 卷积 padding 只有这两个字符串）`);
        }
        padding = 'same';
      }
    }

    // bias [C_out]：缺则补零
    const cOut = weightTensor.dims[0];
    let bias;
    if (w.inputs[2]) {
      const b = constTensors[w.inputs[2]];
      if (!b || b.dims.length !== 1 || b.dims[0] !== cOut) {
        throw new OnnxConversionError('attr-unsupported', { op: 'Conv', attr: 'bias', node: w.name || w.opType },
          `Conv '${w.name || w.opType}' 的 bias 形状 [${b ? b.dims : '?'}] 不是 [${cOut}]`);
      }
      bias = numericValue(b.dtype, [...b.dims], b.data);
    } else {
      bias = f32([cOut], 0);
    }

    const node = makeNodeRecord(nirType);
    const spatial = nirShape(shapes.get(w.inputs[0]), `Conv '${w.name || w.opType}' 的输入`).slice(-ndim);
    node.fields.input_shape = nirType === 'Conv1d' ? i64Scalar(spatial[0]) : i64Array(spatial);
    node.fields.weight = numericValue(weightTensor.dtype, [...weightTensor.dims], weightTensor.data);
    node.fields.stride = strideValue();
    node.fields.padding = stringValue([], padding);
    node.fields.dilation = dilationValue();
    node.fields.groups = i64Scalar(group);
    node.fields.bias = bias;
    return node;
  };

  const buildAvgPool = (w) => {
    const attrs = makeAttrReader(w);
    const kernel = attrs.ints('kernel_shape', null);
    if (!kernel || kernel.length !== 2) {
      throw new OnnxConversionError('attr-unsupported', { op: 'AveragePool', attr: 'kernel_shape', node: w.name || w.opType },
        `AveragePool '${w.name || w.opType}' 只支持 2d 池（kernel_shape=${JSON.stringify(kernel || [])}）`);
    }
    if (attrs.int('ceil_mode', 0) !== 0) {
      throw new OnnxConversionError('attr-unsupported', { op: 'AveragePool', attr: 'ceil_mode', node: w.name || w.opType },
        `AveragePool '${w.name || w.opType}' 的 ceil_mode=1 不受支持（NIR 形状公式是 floor）`);
    }
    const strides = attrs.ints('strides', [...kernel]);
    const pads = attrs.ints('pads', [0, 0, 0, 0]);
    if (strides.length !== 2) {
      throw new OnnxConversionError('attr-unsupported', { op: 'AveragePool', attr: 'strides', node: w.name || w.opType },
        `AveragePool '${w.name || w.opType}' 的 strides=${JSON.stringify(strides)} 长度不是 2`);
    }
    if (pads.length !== 4 || pads[0] !== pads[2] || pads[1] !== pads[3]) {
      throw new OnnxConversionError('attr-unsupported', { op: 'AveragePool', attr: 'pads', node: w.name || w.opType },
        `AveragePool '${w.name || w.opType}' 的 pads=${JSON.stringify(pads)} 上下不对称，NIR padding 数组只存 [h, w]`);
    }
    const node = makeNodeRecord('AvgPool2d');
    node.fields.kernel_size = i64Array(kernel);
    node.fields.stride = i64Array(strides);
    node.fields.padding = i64Array([pads[0], pads[1]]);
    return node;
  };

  // MaxPool -> AvgPool2d 语义替换（maxPoolAsAvg 开启时；默认此分支不可达，
  // MaxPool 在拒绝清单就被拦下）。约束与 AveragePool 相同，另加 dilation 检查
  // （opset 11+ 的 MaxPool 有 dilation，AvgPool2d 无对应字段）。
  // 语义已变化：调用方必须在界面上明示（返回文档顶层 warnings 有 maxpool-as-avg）。
  const buildMaxPoolAsAvg = (w) => {
    const attrs = makeAttrReader(w);
    const kernel = attrs.ints('kernel_shape', null);
    if (!kernel || kernel.length !== 2) {
      throw new OnnxConversionError('attr-unsupported', { op: 'MaxPool', attr: 'kernel_shape', node: w.name || w.opType },
        `MaxPool '${w.name || w.opType}' 只支持 2d 池（kernel_shape=${JSON.stringify(kernel || [])}）`);
    }
    if (attrs.int('ceil_mode', 0) !== 0) {
      throw new OnnxConversionError('attr-unsupported', { op: 'MaxPool', attr: 'ceil_mode', node: w.name || w.opType },
        `MaxPool '${w.name || w.opType}' 的 ceil_mode=1 不受支持（NIR AvgPool2d 形状公式是 floor）`);
    }
    const dilations = attrs.ints('dilations', [1, 1]);
    if (dilations.length !== 2 || dilations.some((d) => d !== 1)) {
      throw new OnnxConversionError('attr-unsupported', { op: 'MaxPool', attr: 'dilations', node: w.name || w.opType },
        `MaxPool '${w.name || w.opType}' 的 dilations=${JSON.stringify(dilations)} 不受支持（AvgPool2d 无 dilation 字段）`);
    }
    const strides = attrs.ints('strides', [...kernel]);
    if (strides.length !== 2) {
      throw new OnnxConversionError('attr-unsupported', { op: 'MaxPool', attr: 'strides', node: w.name || w.opType },
        `MaxPool '${w.name || w.opType}' 的 strides=${JSON.stringify(strides)} 长度不是 2`);
    }
    const pads = attrs.ints('pads', [0, 0, 0, 0]);
    if (pads.length !== 4 || pads[0] !== pads[2] || pads[1] !== pads[3]) {
      throw new OnnxConversionError('attr-unsupported', { op: 'MaxPool', attr: 'pads', node: w.name || w.opType },
        `MaxPool '${w.name || w.opType}' 的 pads=${JSON.stringify(pads)} 上下不对称，NIR padding 数组只存 [h, w]`);
    }
    const node = makeNodeRecord('AvgPool2d');
    node.fields.kernel_size = i64Array(kernel);
    node.fields.stride = i64Array(strides);
    node.fields.padding = i64Array([pads[0], pads[1]]);
    return node;
  };

  const buildReLU = (w) => {
    const shape = nirShape(shapes.get(w.inputs[0]), `ReLU '${w.name || w.opType}' 的输入`);
    if (isIfRate) {
      const lam = reluLambdas.get(w);
      const sIn = tensorScale.get(w.inputs[0]) ?? 1.0;
      const node = makeNodeRecord('IF');
      node.fields.r = f32(shape, 1 / options.rateDt);
      node.fields.v_threshold = f32(shape, lam / sIn);
      node.fields.v_reset = f32(shape, 0);
      // 1D 数组写入 NIR metadata（h5py 对 0D 标量不支持 gzip 压缩；官方 nir.read/write 均兼容）
      node.metadata.rate_scale = f32([1], lam);
      node.metadata.rate_steps = i64Array([options.rateSteps]);
      node.metadata.rate_dt = f32([1], options.rateDt);
      rateNodeTable[w.nirName] = Object.freeze({
        lambda: lam,
        T: options.rateSteps,
        dt: options.rateDt,
        onnxNode: w.name || '',
      });
      tensorScale.set(w.outputs[0], lam);
      return node;
    }
    if (options.reluAsLif) {
      const node = makeNodeRecord('LIF');
      node.fields.tau = f32(shape, options.tau);
      node.fields.r = f32(shape, 1);
      node.fields.v_leak = f32(shape, 0);
      node.fields.v_threshold = f32(shape, options.vThreshold);
      node.fields.v_reset = f32(shape, 0);
      return node;
    }
    const node = makeNodeRecord('Threshold');
    node.fields.threshold = f32(shape, 0);
    return node;
  };

  /** if-rate 模式下按 (sIn/sOut, 1/sOut) 归一化线性/卷积节点的 weight 与 bias */
  const applyIfRateLinearScaling = (w, node) => {
    if (!isIfRate) return;
    const sIn = tensorScale.get(w.inputs[0]) ?? 1.0;
    const targetRelu = findUniqueDownstreamRelu(w.outputs[0]);
    const sOut = targetRelu ? reluLambdas.get(targetRelu) : 1.0;
    const wFactor = sIn / sOut;
    const bFactor = 1.0 / sOut;
    if (node.fields.weight && wFactor !== 1) {
      node.fields.weight = scaleVector(node.fields.weight, wFactor, `${w.nirName} rate weight scale`);
    }
    if (node.fields.bias && bFactor !== 1) {
      node.fields.bias = scaleVector(node.fields.bias, bFactor, `${w.nirName} rate bias scale`);
    }
    tensorScale.set(w.outputs[0], sOut);
  };

  const buildFlatten = (w) => {
    const attrs = makeAttrReader(w);
    const axis = attrs.int('axis', 1);
    const inShape = nirShape(shapes.get(w.inputs[0]), `Flatten '${w.name || w.opType}' 的输入`);
    // 批量剥离对齐：ONNX axis 以含批量维的形状计，剥掉批量维后位置减一
    const startDim = Math.max(axis - 1, 0);
    const node = makeNodeRecord('Flatten');
    node.fields.input_type = i64Array(inShape);
    node.fields.start_dim = i64Scalar(startDim);
    node.fields.end_dim = i64Scalar(-1);
    return node;
  };

  // 4b. 计算节点（按拓扑序）建 NIR 记录
  for (const orig of order) {
    const w = workOf.get(orig);
    if (w.removed) continue;
    let node;
    switch (w.opType) {
      case 'Gemm': {
        const { weight, bias } = buildLinearLike(w);
        node = makeNodeRecord('Affine');
        node.fields.weight = weight;
        node.fields.bias = bias;
        applyIfRateLinearScaling(w, node);
        break;
      }
      case 'MatMul': {
        const { weight, bias } = buildLinearLike(w);
        if (w.biasAdds.length > 0) {
          node = makeNodeRecord('Affine'); // MatMul+Add 融合后带 bias，出 Affine
          node.fields.weight = weight;
          node.fields.bias = bias;
        } else {
          node = makeNodeRecord('Linear');
          node.fields.weight = weight;
        }
        applyIfRateLinearScaling(w, node);
        break;
      }
      case 'Conv':
        node = buildConv(w);
        applyIfRateLinearScaling(w, node);
        break;
      case 'AveragePool':
        node = buildAvgPool(w);
        if (isIfRate) tensorScale.set(w.outputs[0], tensorScale.get(w.inputs[0]) ?? 1.0);
        break;
      case 'MaxPool':
        // 仅 maxPoolAsAvg 开启时到达（默认在拒绝清单被拦）；语义替换必须在
        // warnings 里明示
        node = buildMaxPoolAsAvg(w);
        if (isIfRate) tensorScale.set(w.outputs[0], tensorScale.get(w.inputs[0]) ?? 1.0);
        break;
      case 'ReLU':
        node = buildReLU(w);
        break;
      case 'Flatten':
        node = buildFlatten(w);
        if (isIfRate) tensorScale.set(w.outputs[0], tensorScale.get(w.inputs[0]) ?? 1.0);
        break;
      case 'Add':
        // 在映射表里但融合模式不满足；融合步骤（3c）已先抛错，这里保底
        throw new OnnxConversionError('add-not-fusable', { node: w.name || 'Add' },
          `Add '${w.name || '(unnamed)'}' 未能融合成 bias`);
      default:
        throw new OnnxConversionError('unsupported-ops', { ops: [w.opType] },
          `算子 '${w.opType}' 不在转换器支持范围内`);
    }
    children[w.nirName] = node;
    tensorSource.set(w.outputs[0], w.nirName);
    if (w.opType === 'MaxPool') {
      warnings.push({ code: 'maxpool-as-avg', node: w.name || w.opType, nir: w.nirName });
    }
  }

  // 4c. 边（计算节点先，输出节点后——只影响 edgePairs 数组顺序，不影响语义）
  for (const orig of order) {
    const w = workOf.get(orig);
    if (w.removed || !w.nirName) continue;
    const src = activationOf(w, w.inputs[0]);
    addEdge(src, w.nirName);
  }
  graphOutputs.forEach((vi, idx) => {
    const dims = (() => {
      const s = shapes.get(vi.name);
      if (s && s.dims && !s.dims.some((d) => d == null)) return s.dims;
      return vi.shape && !vi.shape.some((d) => d == null) ? vi.shape : null;
    })();
    const shape = nirShape(dims, `graph output '${vi.name}'`);
    const node = makeNodeRecord('Output');
    node.fields.shape = i64Array(shape);
    const nirName = outputNirNames[idx];
    children[nirName] = node;
    const src = tensorSource.get(vi.name);
    if (src) addEdge(src, nirName);
    if (isIfRate) {
      const outScale = tensorScale.get(vi.name) ?? 1.0;
      outputScaleTable[nirName] = outScale;
      if (outScale !== 1.0) {
        node.metadata.rate_scale = f32([1], outScale);
      }
    }
    // src 不存在 = 图输出直接是常量：无入边，官方 infer_types 会自动补 input_ 节点
  });

  // 5. 组装文档并校验
  const root = makeNodeRecord('NIRGraph');
  root.children = children;
  root.edgePairs = edgePairs;
  if (isIfRate) {
    root.metadata.rate_conversion = stringValue([], 'if-rate');
    root.metadata.rate_steps = i64Array([options.rateSteps]);
    root.metadata.rate_dt = f32([1], options.rateDt);
  }
  const base = createDocument(options.version, root);
  const validation = validateDocument(base);
  if (!validation.ok) {
    const summary = validation.issues.map((i) => i.message).join('; ');
    throw new OnnxConversionError('invalid-doc', { issues: validation.issues },
      `转换产物未通过 NIR 校验（不交出坏文档）：${summary}`);
  }
  // warnings 作为文档顶层只读字段返回（graph 子树保持 createDocument 的深冻结状态）：
  // 默认 reluMode='threshold' 时保持与之前完全一致的 { version, graph, warnings } 形态；
  // reluMode='if-rate' 时附加只读 rateScales 尺度表（同时已写入 NIR 节点/图 metadata）。
  if (isIfRate) {
    return Object.freeze({
      version: base.version,
      graph: base.graph,
      warnings: Object.freeze([...warnings]),
      rateScales: Object.freeze({
        mode: 'if-rate',
        T: options.rateSteps,
        dt: options.rateDt,
        nodes: Object.freeze(rateNodeTable),
        outputScales: Object.freeze(outputScaleTable),
      }),
    });
  }
  return Object.freeze({ version: base.version, graph: base.graph, warnings: Object.freeze([...warnings]) });
}
