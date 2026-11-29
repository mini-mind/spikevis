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
  reluAsLif: false,   // ReLU -> LIF（true）还是 Threshold（false，默认）
  vThreshold: 1.0,    // reluAsLif 时 LIF 的 v_threshold
  tau: 0.02,          // reluAsLif 时 LIF 的 tau（r=1、v_leak=0、v_reset=0）
  version: '1.0.8',   // 写进 NirDocument 的版本串（官方库可读）
};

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
export function convertOnnxToNir(graph, opts = {}) {
  const options = { ...DEFAULT_CONVERT_OPTS, ...opts };

  // 1. 拒绝清单：不在映射表里的算子一律先拦下（错误清单 = 去重的 opType 首现序列）
  const unsupported = collectUnsupported(graph, SUPPORTED_OPS);
  if (unsupported.length > 0) {
    throw new OnnxConversionError('unsupported-ops', { ops: unsupported },
      `模型含不受支持的算子（NIR 1.0.8 无对应原语或未纳入映射表）：${unsupported.join(', ')}`);
  }

  // 2. 拓扑序与形状传播（ONNX 不保证节点顺序；形状给 Threshold/LIF 参数与 Output 用）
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

  // 4. 命名：sanitize + 去重（保留原名可读性；空名回退算子小写）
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

  // 4a. NIR Input 节点：graph inputs 里非常量的（常量输入只是权重来源，不建节点）
  for (const vi of graph.inputs) {
    if (constTensors[vi.name]) continue; // ONNX 允许 input 同时是 initializer（常量输入）
    const shape = nirShape(vi.shape, `graph input '${vi.name}'`);
    const node = makeNodeRecord('Input');
    node.fields.shape = i64Array(shape);
    const nirName = uniqueName(vi.name, 'input');
    children[nirName] = node;
    tensorSource.set(vi.name, nirName);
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

  const buildReLU = (w) => {
    const shape = nirShape(shapes.get(w.inputs[0]), `ReLU '${w.name || w.opType}' 的输入`);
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
        break;
      }
      case 'Conv':
        node = buildConv(w);
        break;
      case 'AveragePool':
        node = buildAvgPool(w);
        break;
      case 'ReLU':
        node = buildReLU(w);
        break;
      case 'Flatten':
        node = buildFlatten(w);
        break;
      case 'Add':
        // 在映射表里但融合模式不满足；融合步骤（3c）已先抛错，这里保底
        throw new OnnxConversionError('add-not-fusable', { node: w.name || 'Add' },
          `Add '${w.name || '(unnamed)'}' 未能融合成 bias`);
      default:
        throw new OnnxConversionError('unsupported-ops', { ops: [w.opType] },
          `算子 '${w.opType}' 不在转换器支持范围内`);
    }
    w.nirName = uniqueName(w.name, w.opType.toLowerCase());
    children[w.nirName] = node;
    tensorSource.set(w.outputs[0], w.nirName);
  }

  // 4c. 边（计算节点先，输出节点后——只影响 edgePairs 数组顺序，不影响语义）
  for (const orig of order) {
    const w = workOf.get(orig);
    if (w.removed || !w.nirName) continue;
    const src = activationOf(w, w.inputs[0]);
    addEdge(src, w.nirName);
  }
  for (const vi of graphOutputs) {
    const dims = (() => {
      const s = shapes.get(vi.name);
      if (s && s.dims && !s.dims.some((d) => d == null)) return s.dims;
      return vi.shape && !vi.shape.some((d) => d == null) ? vi.shape : null;
    })();
    const shape = nirShape(dims, `graph output '${vi.name}'`);
    const node = makeNodeRecord('Output');
    node.fields.shape = i64Array(shape);
    const nirName = uniqueName(vi.name, 'output');
    children[nirName] = node;
    const src = tensorSource.get(vi.name);
    if (src) addEdge(src, nirName);
    // src 不存在 = 图输出直接是常量：无入边，官方 infer_types 会自动补 input_ 节点
  }

  // 5. 组装文档并校验
  const root = makeNodeRecord('NIRGraph');
  root.children = children;
  root.edgePairs = edgePairs;
  const doc = createDocument(options.version, root);
  const validation = validateDocument(doc);
  if (!validation.ok) {
    const summary = validation.issues.map((i) => i.message).join('; ');
    throw new OnnxConversionError('invalid-doc', { issues: validation.issues },
      `转换产物未通过 NIR 校验（不交出坏文档）：${summary}`);
  }
  return doc;
}
