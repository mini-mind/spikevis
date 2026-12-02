/**
 * NIR 图参考仿真引擎（纯 JS，零数值库依赖，batch 固定为 1）。
 *
 * ===== 仿真语义（对拍脚本与文档以此为准）=====
 *
 * 1. 单步内按 order 顺序求值；一个节点有多条入边时输入相加；没有任何入边的节点
 *    输入为 0。Input 节点的输入来自 runSimulation 的 opts.inputs（按 Input 节点名
 *    索引）；未提供数据的 Input 节点输入按全 0 处理。
 *
 * 2. 求值顺序：对（展平后的）图做 Kahn 拓扑排序，就绪集合中每次取名字典序最小的
 *    节点，保证顺序确定；成环遗留的节点按名字字典序接在后面。任何一条边若其源节点
 *    在 order 中晚于目标节点（即环上的回边），本步读取上一步的源输出（相当于一步
 *    延迟）；第 0 步读到的是初始值 0。
 *
 * 3. 神经元更新用分段恒定电流的精确指数解。输入 x 的语义是步内恒定电流，不是每步
 *    已积分的电荷（NIR 方程 τ·v̇ = (v_leak − v) + R·I，I 在步内恒定）。衰减系数与
 *    输入系数都在 float64 里算（a = exp(−dt/τ)，1 − a = −expm1(−dt/τ)，用 expm1
 *    避免 dt≪τ 时 1−a 的抵消损失），存成 float32 后再参与运算：
 *      LI/LIF:  v ← v_leak + (v − v_leak)·a + R·x·(1 − a)
 *      CubaLI/CubaLIF:
 *        i ← i·a_syn + w_in·x·(1 − a_syn)
 *        v ← v_leak + (v − v_leak)·a_mem + R·i·(1 − a_mem)
 *      I/IF:  无时间常数，v̇ = R·I 步内精确积分即线性增长：
 *        v ← v + R·x·dt（dt 取 float32）
 *    发放判定是严格大于阈值（v > v_threshold）；发放后 v ← v_reset（硬复位），
 *    输出 z = 1，否则 z = 0。初始 v = v_leak（I/IF 初始 0），初始 i = 0。
 *
 * 4. Linear/Affine：y = W·x (+b)，weight 形状 [out, in]（只支持二维权重）。
 *    Scale 逐元素乘。Threshold：x > thr ? 1 : 0（严格大于）。
 *    Input/Output 恒等。Flatten 按 start_dim/end_dim 重排形状，元素顺序不变
 *    （flat 布局不变，只改 shape；start_dim 允许 0）。
 *    Delay：逐元素步数 d_i = floor(delay_i/dt + 0.5)（即四舍五入，.5 恒向上，
 *    避免 JS 与 Python 银行家舍入不一致），用环形缓冲延迟 d_i 步（d_i=0 即恒等，
 *    缓冲初值 0）。
 *
 * 5. Conv1d/Conv2d：直接卷积，支持 stride/dilation/groups/bias。padding 取值为
 *    'same' / 'valid' / 整数（Conv1d）/ 整数或二元组（Conv2d）。'valid' 每维两侧
 *    填充都是 0；整数 p 表示每维两侧各填 p；'same' 每维总填充 = dilation·(k−1)，
 *    输出空间维 = ceil(n/stride)，左侧取 floor(总/2)、右侧取余下（步长 1 时左右
 *    对称，与 PyTorch padding=k/2 一致）。AvgPool2d/SumPool2d：kernel/stride/
 *    padding 为 (H, W) 数组，整数 padding 表示每维两侧各填 p；填充的 0 计入平均
 *    （count_include_pad）。池化/卷积的输出形状公式沿用官方 calculate_conv_output。
 *    注意官方 nir 1.0.8 的一个形状推断缺陷：Conv2d 推断时把 weight.shape[2]（第
 *    一空间维核尺寸）当成所有空间维的核尺寸用，非方形核会推出与真实卷积不一致的
 *    形状。本引擎的形状推断与执行都用真实核尺寸逐维计算（与 src/core/nir/shape.js
 *    的推断一致）；因此对非方形核模型，引擎算出的输出形状可能与官方 input_shape
 *    推断链的声明不同，以引擎实际计算为准。
 *
 * 6. NIRGraph 子图节点：递归展平。子图内部 Input 节点收外部指向子图的边（多条外
 *    部边都接到每个内部 Input 节点上，按求和语义）；子图内部第一个（名字字典序）
 *    Output 节点的值作为子图的输出，接到子图外部指向的节点。展平后的节点名用点号
 *    限定（如 'blk.lif'）。
 *
 * 7. 全程 float32 计算：节点参数读入即转 float32；每步的算术在 float64 寄存器里
 *    算，写回状态/输出前舍入到 float32；阈值比较按 float32 值比较。未知节点类型
 *    抛 SimError('unsupported-type')。
 *
 * ===== 记录约定 =====
 * - 输出布局 [t*N + i]，N = prod(shapeOut)，行主序展平。
 * - v 记录的是本步更新+复位之后的状态（即带入下一步的值）。
 * - 脉冲节点（IF/LIF/CubaLIF）的 z 与 output 是同一个数组。
 *
 * ===== 错误码 =====
 * - 'unsupported-type'：未知节点类型。
 * - 'bad-params'：节点参数缺失/非法（如缺 weight）、子图没有内部 Input/Output
 *   节点、边引用了不存在的节点、权重不是二维等。
 * - 'shape-mismatch'：图中相连节点的形状对不上（含参数形状与入边形状冲突、多入边
 *   形状互不一致）。
 * - 'no-order'：编译出的图没有任何节点（空图，无法给出求值顺序）。
 * - 'bad-input'：runSimulation 的 opts 问题（dt/steps 非法、输入数组长度不匹配、
 *   probes/inputs 里出现未知名字）与 nirdata 解析失败。
 *
 * ===== 对拍辅助 =====
 * 引擎代码里有三处单点语义标记，供阴性对照做文本级改错（改完必须使结果偏离参照）：
 * - SPIKE-CMP  神经元发放判定（严格大于）
 * - SPIKE-RESET 发放后的硬复位
 * - THR-CMP    Threshold 节点的阶跃判定（严格大于）
 */

import { calculateConvOutput, calcFlattenOutput } from '../nir/operatorTable.js';

/** 仿真层错误：code 用于 i18n（'unsupported-type'|'bad-input'|'shape-mismatch'|'no-order'|'bad-params'） */
export class SimError extends Error {
  constructor(code, message, params = {}) {
    super(message);
    this.name = 'SimError';
    this.code = code;
    this.params = params;
  }
}

const F32 = Float32Array;

// ---------------------------------------------------------------------------
// 基础工具
// ---------------------------------------------------------------------------

function prodOf(shape) {
  let p = 1;
  for (let i = 0; i < shape.length; i += 1) p *= shape[i];
  return p;
}

function shapesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/** NirValue 的数值数据 → float32 数组（BigInt 元素按 Number 转换） */
function toF32(data) {
  const out = new F32(data.length);
  for (let i = 0; i < data.length; i += 1) out[i] = data[i];
  return out;
}

/** NirValue 的整数数组/标量 → number[]（标量也包成长度 1） */
function toIntList(value, what, nodeName) {
  if (!value || value.data === undefined) {
    throw new SimError('bad-params', `节点 '${nodeName}' 缺少 ${what} 字段`, { node: nodeName, field: what });
  }
  const out = [];
  for (let i = 0; i < value.data.length; i += 1) out.push(Number(value.data[i]));
  return out;
}

/** NirValue 的浮点参数 → { data: Float32Array, shape: number[] }，缺字段抛 bad-params */
function floatParam(fields, name, nodeName, opts = {}) {
  const v = fields[name];
  if (!v || v.data === undefined) {
    if (opts.optional) return null;
    throw new SimError('bad-params', `节点 '${nodeName}' (${fields.__type || '?'}) 缺少参数 '${name}'`, {
      node: nodeName, field: name,
    });
  }
  return { data: toF32(v.data), shape: [...v.shape] };
}

/** 字符串参数（padding='same'/'valid'），返回字符串或 null */
function strParam(fields, name, nodeName) {
  const v = fields[name];
  if (!v || v.data === undefined) return null;
  if (typeof v.data === 'string') return v.data;
  if (Array.isArray(v.data) && typeof v.data[0] === 'string') return v.data[0];
  return null;
}

// ---------------------------------------------------------------------------
// 图展平：子图递归展开成带点号限定名的平面图
// ---------------------------------------------------------------------------

/**
 * 深度优先收集平面节点与边。
 * flat = { nodes: Map(限定名 -> 节点记录), edges: [源, 目标][] , subgraphs: Map(限定名 -> {inputs, output}) }
 */
function flattenGraph(graphNode, prefix, flat) {
  if (!graphNode || graphNode.type !== 'NIRGraph' || !graphNode.children) {
    throw new SimError('bad-params', 'compileGraph 的对象必须是 NIRGraph 节点（doc.graph 或其子图）');
  }
  const edgePairs = graphNode.edgePairs || [];
  const childNames = Object.keys(graphNode.children);
  if (childNames.length === 0) {
    throw new SimError('no-order', '图为空（没有任何节点），无法给出求值顺序');
  }

  for (const [name, child] of Object.entries(graphNode.children)) {
    const q = prefix ? `${prefix}.${name}` : name;
    if (child.type === 'NIRGraph') {
      flattenGraph(child, q, flat);
      const innerInputs = Object.keys(child.children)
        .filter((n) => child.children[n].type === 'Input').sort();
      const innerOutputs = Object.keys(child.children)
        .filter((n) => child.children[n].type === 'Output').sort();
      if (innerInputs.length === 0) {
        throw new SimError('bad-params', `子图 '${q}' 没有内部 Input 节点，外部输入无处接入`, { node: q });
      }
      if (innerOutputs.length === 0) {
        throw new SimError('bad-params', `子图 '${q}' 没有内部 Output 节点，子图输出无从引出`, { node: q });
      }
      flat.subgraphs.set(q, {
        inputs: innerInputs.map((n) => `${q}.${n}`),
        output: `${q}.${innerOutputs[0]}`,
      });
    } else {
      flat.nodes.set(q, child);
    }
  }

  for (const [a, b] of edgePairs) {
    const aIsSub = flat.subgraphs.has(prefix ? `${prefix}.${a}` : a);
    const bIsSub = flat.subgraphs.has(prefix ? `${prefix}.${b}` : b);
    const qa = prefix ? `${prefix}.${a}` : a;
    const qb = prefix ? `${prefix}.${b}` : b;
    const srcName = aIsSub ? flat.subgraphs.get(qa).output : qa;
    const dstNames = bIsSub ? flat.subgraphs.get(qb).inputs : [qb];
    if (!flat.nodes.has(srcName)) {
      throw new SimError('bad-params', `边 (${a}, ${b}) 的源 '${a}' 不存在于当前图中`, { edge: [a, b] });
    }
    for (const dst of dstNames) {
      if (!flat.nodes.has(dst)) {
        throw new SimError('bad-params', `边 (${a}, ${b}) 的目标 '${b}' 不存在于当前图中`, { edge: [a, b] });
      }
      flat.edges.push([srcName, dst]);
    }
  }
}

// ---------------------------------------------------------------------------
// 拓扑排序：Kahn，就绪集合按名字字典序取最小；剩余（环上）节点按字典序接尾
// ---------------------------------------------------------------------------

function topologicalOrder(names, edges) {
  const nameSet = new Set(names);
  // 去重边（文档层已保证无重复，这里兜底防手搭结构）
  const seen = new Set();
  const uniqEdges = [];
  for (const [a, b] of edges) {
    const key = `${a}->${b}`;
    if (seen.has(key)) continue;
    seen.add(key);
    uniqEdges.push([a, b]);
  }
  const indeg = new Map(names.map((n) => [n, 0]));
  const outMap = new Map(names.map((n) => [n, []]));
  for (const [a, b] of uniqEdges) {
    indeg.set(b, indeg.get(b) + 1);
    outMap.get(a).push(b);
  }
  const order = [];
  let ready = names.filter((n) => indeg.get(n) === 0).sort();
  while (ready.length > 0) {
    const n = ready.shift(); // ready 保持有序，取字典序最小
    order.push(n);
    for (const m of outMap.get(n)) {
      indeg.set(m, indeg.get(m) - 1);
      if (indeg.get(m) === 0) {
        ready.push(m);
        ready.sort();
      }
    }
  }
  const leftover = names.filter((n) => !order.includes(n)).sort();
  order.push(...leftover);
  return { order, uniqEdges };
}

// ---------------------------------------------------------------------------
// 单节点编译：抽取参数、按类型整理
// ---------------------------------------------------------------------------

/** 卷积/池化的 padding、stride、dilation 参数整理成统一形态 */
function convParamSpec(fields, nodeName) {
  const paddingStr = strParam(fields, 'padding', nodeName);
  let padding;
  if (paddingStr !== null) {
    if (paddingStr !== 'same' && paddingStr !== 'valid') {
      throw new SimError('bad-params', `节点 '${nodeName}' 的 padding 字符串只允许 'same'/'valid'，得到 '${paddingStr}'`, {
        node: nodeName, field: 'padding',
      });
    }
    padding = paddingStr;
  } else {
    const p = toIntList(fields.padding, 'padding', nodeName);
    padding = p.length === 1 ? p[0] : p;
  }
  const stride = toIntList(fields.stride, 'stride', nodeName);
  const dilation = toIntList(fields.dilation, 'dilation', nodeName);
  return { padding, stride, dilation };
}

/**
 * 计算 'same' 的逐维（左, 右）填充与输出空间维。
 * 总填充 = dilation·(k−1)，输出 = ceil(n/stride)，左 = floor(总/2)。
 */
function samePadSpec(n, stride, dilation, k) {
  const total = dilation * (k - 1);
  const left = Math.floor(total / 2);
  const right = total - left;
  const out = Math.ceil(n / stride);
  return { left, right, out };
}

/** 'valid' 或整数 padding 的输出空间维（官方 calculate_conv_output 公式） */
function paddedOutDim(n, padPerSide, dilation, k, stride) {
  return Math.floor((n + 2 * padPerSide - dilation * (k - 1) - 1) / stride + 1);
}

/** 编译单个节点：返回节点描述（type/params/shapeIn/shapeOut/内部字段） */
function compileNode(qname, record, inShapesKnown) {
  const type = record.type;
  const fields = record.fields || {};
  const node = { name: qname, type, params: {}, shapeIn: null, shapeOut: null, srcs: null };

  const paramShapes = {}; // 该节点参数给出的形状（用于 identity 类校验与形状种子）

  switch (type) {
    case 'Input': {
      const shape = toIntList(fields.shape, 'shape', qname);
      node.params.shape = shape;
      paramShapes.io = shape;
      node.shapeOut = shape;
      break;
    }
    case 'Output': {
      const shape = toIntList(fields.shape, 'shape', qname);
      node.params.shape = shape;
      paramShapes.io = shape;
      break;
    }
    case 'Linear':
    case 'Affine': {
      const w = floatParam(fields, 'weight', qname);
      const wDims = [...w.shape];
      if (wDims.length !== 2) {
        throw new SimError('bad-params', `节点 '${qname}' (${type}) 只支持二维权重 [out,in]，得到 [${wDims}]`, { node: qname });
      }
      node.params.weight = w.data;
      node.weightDims = wDims;
      if (type === 'Affine') {
        const b = floatParam(fields, 'bias', qname);
        if (b.data.length !== wDims[0]) {
          throw new SimError('shape-mismatch', `节点 '${qname}' (Affine) bias 长度 ${b.data.length} 与权重输出维 ${wDims[0]} 不一致`, { node: qname });
        }
        node.params.bias = b.data;
      }
      break;
    }
    case 'Scale': {
      const s = floatParam(fields, 'scale', qname);
      node.params.scale = s.data;
      paramShapes.identity = s.shape;
      break;
    }
    case 'Threshold': {
      const thr = floatParam(fields, 'threshold', qname);
      node.params.threshold = thr.data;
      paramShapes.identity = thr.shape;
      break;
    }
    case 'Delay': {
      const d = floatParam(fields, 'delay', qname);
      node.params.delay = d.data;
      paramShapes.identity = d.shape;
      break;
    }
    case 'I': {
      const r = floatParam(fields, 'r', qname);
      node.params.r = r.data;
      paramShapes.identity = r.shape;
      break;
    }
    case 'IF': {
      const r = floatParam(fields, 'r', qname);
      const vThr = floatParam(fields, 'v_threshold', qname);
      const vReset = floatParam(fields, 'v_reset', qname, { optional: true })
        || { data: new F32(vThr.data.length), shape: [...vThr.shape] }; // 官方缺省 = zeros_like(v_threshold)
      node.params = { r: r.data, v_threshold: vThr.data, v_reset: vReset.data };
      paramShapes.identity = r.shape;
      break;
    }
    case 'LI': {
      const tau = floatParam(fields, 'tau', qname);
      const r = floatParam(fields, 'r', qname);
      const vLeak = floatParam(fields, 'v_leak', qname);
      node.params = { tau: tau.data, r: r.data, v_leak: vLeak.data };
      paramShapes.identity = r.shape;
      break;
    }
    case 'LIF': {
      const tau = floatParam(fields, 'tau', qname);
      const r = floatParam(fields, 'r', qname);
      const vLeak = floatParam(fields, 'v_leak', qname);
      const vThr = floatParam(fields, 'v_threshold', qname);
      const vReset = floatParam(fields, 'v_reset', qname, { optional: true })
        || { data: new F32(vThr.data.length), shape: [...vThr.shape] };
      node.params = { tau: tau.data, r: r.data, v_leak: vLeak.data, v_threshold: vThr.data, v_reset: vReset.data };
      paramShapes.identity = r.shape;
      break;
    }
    case 'CubaLI': {
      const tauSyn = floatParam(fields, 'tau_syn', qname);
      const tauMem = floatParam(fields, 'tau_mem', qname);
      const r = floatParam(fields, 'r', qname);
      const vLeak = floatParam(fields, 'v_leak', qname);
      const wIn = floatParam(fields, 'w_in', qname, { optional: true })
        || { data: new F32(vLeak.data.length).fill(1), shape: [...vLeak.shape] }; // 官方缺省 w_in = 1
      node.params = { tau_syn: tauSyn.data, tau_mem: tauMem.data, r: r.data, v_leak: vLeak.data, w_in: wIn.data };
      paramShapes.identity = vLeak.shape;
      break;
    }
    case 'CubaLIF': {
      const tauSyn = floatParam(fields, 'tau_syn', qname);
      const tauMem = floatParam(fields, 'tau_mem', qname);
      const r = floatParam(fields, 'r', qname);
      const vLeak = floatParam(fields, 'v_leak', qname);
      const vThr = floatParam(fields, 'v_threshold', qname);
      const vReset = floatParam(fields, 'v_reset', qname, { optional: true })
        || { data: new F32(vThr.data.length), shape: [...vThr.shape] };
      const wIn = floatParam(fields, 'w_in', qname, { optional: true })
        || { data: new F32(vThr.data.length).fill(1), shape: [...vThr.shape] };
      node.params = {
        tau_syn: tauSyn.data, tau_mem: tauMem.data, r: r.data, v_leak: vLeak.data,
        v_threshold: vThr.data, v_reset: vReset.data, w_in: wIn.data,
      };
      paramShapes.identity = vThr.shape;
      break;
    }
    case 'Conv1d':
    case 'Conv2d': {
      const w = floatParam(fields, 'weight', qname);
      const wDims = [...w.shape];
      const spec = convParamSpec(fields, qname);
      const bias = floatParam(fields, 'bias', qname);
      node.params = {
        weight: w.data,
        bias: bias.data,
        stride: spec.stride.length === 1 ? spec.stride[0] : spec.stride,
        padding: spec.padding,
        dilation: spec.dilation.length === 1 ? spec.dilation[0] : spec.dilation,
        groups: fields.groups ? toIntList(fields.groups, 'groups', qname)[0] : 1,
      };
      node.weightDims = wDims;
      break;
    }
    case 'SumPool2d':
    case 'AvgPool2d': {
      const kernel = toIntList(fields.kernel_size, 'kernel_size', qname);
      const stride = toIntList(fields.stride, 'stride', qname);
      const padding = toIntList(fields.padding, 'padding', qname);
      node.params = {
        kernel_size: kernel.length === 1 ? kernel[0] : kernel,
        stride: stride.length === 1 ? stride[0] : stride,
        padding: padding.length === 1 ? padding[0] : padding,
      };
      break;
    }
    case 'Flatten': {
      const startDim = fields.start_dim ? toIntList(fields.start_dim, 'start_dim', qname)[0] : 1;
      const endDim = fields.end_dim ? toIntList(fields.end_dim, 'end_dim', qname)[0] : -1;
      node.params.start_dim = startDim;
      node.params.end_dim = endDim;
      break;
    }
    default:
      throw new SimError('unsupported-type', `未知节点类型 '${type}'（节点 '${qname}'）`, { node: qname, type });
  }

  node.paramShapes = paramShapes;
  return node;
}

/**
 * 按节点类型从（已知的）输入形状推导输出形状，并做形状核对。
 * 返回 { shape: number[]|null, expectedIn: number[]|null }。
 * expectedIn 非空时表示该类型对输入形状有硬性要求（核对失败抛 shape-mismatch）。
 */
function deriveNodeShape(node, inShape) {
  const t = node.type;
  const ident = node.paramShapes.identity || null;
  switch (t) {
    case 'Input':
      // Input 的 shape 字段是种子；若有内部入边（子图 Input 也收内部边），形状必须一致
      if (inShape && !shapesEqual(inShape, node.params.shape)) {
        throw new SimError('shape-mismatch',
          `节点 '${node.name}' (Input) 声明形状 [${node.params.shape}] 与入边形状 [${inShape}] 不一致`,
          { node: node.name });
      }
      return { shape: [...node.params.shape], expectedIn: null };
    case 'Output':
      // Output 是恒等出口：以实际流入形状为准，不按声明形状硬校验
      //（官方 1.0.8 对非方形核 Conv2d 的形状推断有缺陷，声明形状可能偏小）
      return { shape: inShape ? [...inShape] : [...node.params.shape], expectedIn: null };
    case 'Delay':
    case 'Threshold':
    case 'Scale':
    case 'I':
    case 'IF':
    case 'LI':
    case 'LIF':
    case 'CubaLI':
    case 'CubaLIF': {
      // 恒等形节点：形状由参数给；入边形状必须一致
      const shape = ident;
      if (inShape && shape && !shapesEqual(inShape, shape)) {
        throw new SimError('shape-mismatch',
          `节点 '${node.name}' (${t}) 参数形状 [${shape}] 与入边形状 [${inShape}] 不一致`,
          { node: node.name });
      }
      return { shape: shape || (inShape ? [...inShape] : null), expectedIn: null };
    }
    case 'Linear':
    case 'Affine': {
      const [outD, inD] = node.weightDims;
      if (inShape) {
        if (prodOf(inShape) !== inD) {
          throw new SimError('shape-mismatch',
            `节点 '${node.name}' (${t}) 期望输入元素数 ${inD}，实际入边形状 [${inShape}]（元素数 ${prodOf(inShape)}）`,
            { node: node.name });
        }
        return { shape: [outD], expectedIn: [inD] };
      }
      return { shape: null, expectedIn: [inD] };
    }
    case 'Conv1d': {
      const w = node.weightDims; // [Cout, CinG, K]
      if (!inShape) return { shape: null, expectedIn: null };
      if (inShape.length !== 2) {
        throw new SimError('shape-mismatch', `节点 '${node.name}' (Conv1d) 输入应为 [C,L]，得到 [${inShape}]`, { node: node.name });
      }
      const groups = node.params.groups;
      if (inShape[0] !== w[1] * groups) {
        throw new SimError('shape-mismatch',
          `节点 '${node.name}' (Conv1d) 输入通道 ${inShape[0]} 与 weight 通道 ${w[1]}×groups(${groups}) 不一致`,
          { node: node.name });
      }
      const [c, n] = inShape;
      const dim = (typeof node.params.padding === 'string' && node.params.padding === 'same')
        ? samePadSpec(n, asNum(node.params.stride, 0), asNum(node.params.dilation, 0), w[2]).out
        : paddedOutDim(n, padPerSide(node.params.padding, 0), asNum(node.params.dilation, 0), w[2], asNum(node.params.stride, 0));
      return { shape: [w[0], dim], expectedIn: null };
    }
    case 'Conv2d': {
      const w = node.weightDims; // [Cout, CinG, kH, kW]
      if (!inShape) return { shape: null, expectedIn: null };
      if (inShape.length !== 3) {
        throw new SimError('shape-mismatch', `节点 '${node.name}' (Conv2d) 输入应为 [C,H,W]，得到 [${inShape}]`, { node: node.name });
      }
      const groups = node.params.groups;
      if (inShape[0] !== w[1] * groups) {
        throw new SimError('shape-mismatch',
          `节点 '${node.name}' (Conv2d) 输入通道 ${inShape[0]} 与 weight 通道 ${w[1]}×groups(${groups}) 不一致`,
          { node: node.name });
      }
      const [c, h, wd] = inShape;
      const sH = asNum(node.params.stride, 0, 1);
      const sW = asNum(node.params.stride, 1, 1);
      const dH = asNum(node.params.dilation, 0, 1);
      const dW = asNum(node.params.dilation, 1, 1);
      let outH; let outW;
      if (node.params.padding === 'same') {
        outH = samePadSpec(h, sH, dH, w[2]).out;
        outW = samePadSpec(wd, sW, dW, w[3]).out;
      } else if (node.params.padding === 'valid') {
        outH = paddedOutDim(h, 0, dH, w[2], sH);
        outW = paddedOutDim(wd, 0, dW, w[3], sW);
      } else {
        outH = paddedOutDim(h, padPerSide(node.params.padding, 0), dH, w[2], sH);
        outW = paddedOutDim(wd, padPerSide(node.params.padding, 1), dW, w[3], sW);
      }
      return { shape: [w[0], outH, outW], expectedIn: null };
    }
    case 'SumPool2d':
    case 'AvgPool2d': {
      if (!inShape) return { shape: null, expectedIn: null };
      if (inShape.length !== 3) {
        throw new SimError('shape-mismatch', `节点 '${node.name}' (${t}) 输入应为 [C,H,W]，得到 [${inShape}]`, { node: node.name });
      }
      const [c, h, wd] = inShape;
      const kH = asNum(node.params.kernel_size, 0, 1);
      const kW = asNum(node.params.kernel_size, 1, 1);
      const sH = asNum(node.params.stride, 0, 1);
      const sW = asNum(node.params.stride, 1, 1);
      const pH = padPerSide(node.params.padding, 0);
      const pW = padPerSide(node.params.padding, 1);
      return { shape: [c, paddedOutDim(h, pH, 1, kH, sH), paddedOutDim(wd, pW, 1, kW, sW)], expectedIn: null };
    }
    case 'Flatten': {
      if (!inShape) return { shape: null, expectedIn: null };
      const out = calcFlattenOutput(inShape, node.params.start_dim, node.params.end_dim);
      if (prodOf(out) !== prodOf(inShape)) {
        throw new SimError('shape-mismatch',
          `节点 '${node.name}' (Flatten) 前后元素数不一致：[${inShape}] -> [${out}]`, { node: node.name });
      }
      return { shape: out, expectedIn: null };
    }
    default:
      throw new SimError('unsupported-type', `未知节点类型 '${t}'（节点 '${node.name}'）`, { node: node.name });
  }
}

/** 取数组形参数第 i 维（标量按维度重复），越界回退 fallback */
function asNum(x, i, fallback) {
  if (typeof x === 'number') return x;
  if (Array.isArray(x)) return x.length === 1 ? x[0] : (x[i] !== undefined ? x[i] : fallback);
  return fallback;
}

/** padding 参数第 i 维的每侧填充：'valid'/'same' 不走这里；数组取维，标量重复 */
function padPerSide(padding, i) {
  if (typeof padding === 'number') return padding;
  if (Array.isArray(padding)) return padding.length === 1 ? padding[0] : padding[i];
  return 0;
}

// ---------------------------------------------------------------------------
// compileGraph / runSimulation
// ---------------------------------------------------------------------------

/**
 * 编译文档为可仿真的平面图。
 * doc = { version, graph }（src/core/nir/read.js 的文档结构）。
 * opts.path：从根图进入子图的名字序列，编译该子图（相对命名，不带路径前缀）。
 * 返回 { order: string[], nodes: {名 -> 编译节点}, edges: [源,目标][] }。
 */
export function compileGraph(doc, { path = [] } = {}) {
  if (!doc || !doc.graph) {
    throw new SimError('bad-params', 'compileGraph 需要 { version, graph } 文档');
  }
  let graph = doc.graph;
  for (const name of path) {
    if (graph.type !== 'NIRGraph' || !graph.children || !(name in graph.children)) {
      throw new SimError('bad-params', `path 中的 '${name}' 不存在（或中间节点不是 NIRGraph）`, { path: [...path] });
    }
    graph = graph.children[name];
  }

  const flat = { nodes: new Map(), edges: [], subgraphs: new Map() };
  flattenGraph(graph, '', flat);

  const { order, uniqEdges } = topologicalOrder([...flat.nodes.keys()], flat.edges);
  const orderIdx = new Map(order.map((n, i) => [n, i]));

  // 每个目标的入边分组（保持边出现顺序，求和顺序与文件边顺序一致）
  const inEdges = new Map(order.map((n) => [n, []]));
  for (const [a, b] of uniqEdges) inEdges.get(b).push(a);

  // 编译节点本体
  const compiled = new Map();
  for (const name of order) {
    compiled.set(name, compileNode(name, flat.nodes.get(name), null));
  }

  // 形状传播：迭代到不动点（Input 种子 + 参数形状种子 + 沿边传播）
  const shapeOut = new Map();
  const shapeIn = new Map();
  for (const name of order) {
    const nd = compiled.get(name);
    if (nd.type === 'Input') shapeOut.set(name, [...nd.params.shape]);
  }
  let changed = true;
  while (changed) {
    changed = false;
    for (const name of order) {
      if (shapeOut.has(name)) continue;
      const srcs = inEdges.get(name);
      // 收集已知入边形状，必须互相一致
      let merged = null;
      let ok = true;
      for (const s of srcs) {
        const so = shapeOut.get(s);
        if (!so) { ok = false; break; }
        if (!merged) merged = so;
        else if (!shapesEqual(merged, so)) {
          throw new SimError('shape-mismatch',
            `节点 '${name}' 的多条入边形状不一致：[${merged}] vs [${so}]（来自 '${s}'）`,
            { node: name });
        }
      }
      if (!ok || (srcs.length === 0 && !merged)) merged = null;
      const nd = compiled.get(name);
      const { shape } = deriveNodeShape(nd, merged);
      if (shape) {
        shapeOut.set(name, shape);
        changed = true;
      }
    }
  }
  // 收尾核对：所有节点形状必须已知；带 identity 参数的节点核对入边形状
  for (const name of order) {
    const nd = compiled.get(name);
    const srcs = inEdges.get(name);
    let merged = null;
    for (const s of srcs) {
      const so = shapeOut.get(s);
      if (!merged) merged = so;
      else if (!shapesEqual(merged, so)) {
        throw new SimError('shape-mismatch',
          `节点 '${name}' 的多条入边形状不一致：[${merged}] vs [${so}]（来自 '${s}'）`, { node: name });
      }
    }
    shapeIn.set(name, merged);
    const { shape } = deriveNodeShape(nd, merged);
    if (!shape) {
      throw new SimError('shape-mismatch', `节点 '${name}' (${nd.type}) 的形状无法从图与参数推出`, { node: name });
    }
    shapeOut.set(name, shape);
    nd.shapeIn = merged || null;
    nd.shapeOut = shape;
  }

  // 回边标记：源在 order 中晚于目标 → 本步读上一步源输出
  for (const name of order) {
    const nd = compiled.get(name);
    nd.srcs = inEdges.get(name).map((s) => ({ name: s, prev: orderIdx.get(s) > orderIdx.get(name) }));
    // 输入求和的宽度按"输入元素数"（Linear/Conv 的输入长度 != 输出长度）；无入边按输出宽
    nd.NIn = nd.srcs.length > 0 && nd.shapeIn ? prodOf(nd.shapeIn) : prodOf(nd.shapeOut);
  }

  const nodesObj = {};
  for (const [name, nd] of compiled.entries()) nodesObj[name] = nd;
  return { order, nodes: nodesObj, edges: uniqEdges };
}

// 发放判定：严格大于阈值（单点语义标记，阴性对照据此造 bug）
function spikeCompare(v, thr) {
  return v > thr; /* SPIKE-CMP: 发放判定严格大于阈值 */
}

// 发放后的硬复位（单点语义标记）
function applyReset(vArr, i, vReset, vThr) {
  vArr[i] = vReset[i]; /* SPIKE-RESET: 硬复位到 v_reset */
}

/**
 * 仿真一个已编译的运行状态中的单节点（把输入和写进 xin，输出写进 cur[name]）。
 * 内部函数：从 runSimulation 的步循环里调用。
 */
function stepNode(nd, xin, cur, st, t, inputSlices) {
  const N = nd.N;
  const out = cur[nd.name];
  switch (nd.type) {
    case 'Input': {
      // 外部输入 + 内部入边之和（子图 Input 也可能收内部边；无入边时 xin 为 0）
      const ext = inputSlices[nd.name];
      if (ext) {
        const base = t * N;
        for (let i = 0; i < N; i += 1) out[i] = xin[i] + ext[base + i];
      } else {
        out.set(xin.subarray(0, N));
      }
      break;
    }
    case 'Output':
    case 'Flatten':
    case 'Scale': {
      // 恒等 / 重排形状 / 逐元素乘
      if (nd.type === 'Scale') {
        const s = nd.params.scale;
        for (let i = 0; i < N; i += 1) out[i] = xin[i] * s[i];
      } else {
        for (let i = 0; i < N; i += 1) out[i] = xin[i];
      }
      break;
    }
    case 'Threshold': {
      const thr = nd.params.threshold;
      for (let i = 0; i < N; i += 1) {
        out[i] = xin[i] > thr[i] ? 1 : 0; /* THR-CMP: 阶跃判定严格大于 */
      }
      break;
    }
    case 'Delay': {
      const bufs = st.delayBufs;
      const stepsArr = nd.delaySteps;
      for (let i = 0; i < N; i += 1) {
        const d = stepsArr[i];
        const x = xin[i];
        if (d === 0) {
          out[i] = x;
        } else {
          const buf = bufs[nd.name][i];
          const pos = t % d;
          out[i] = buf[pos]; // 该槽位当前存的是 t-d 步写入的值；初值 0
          buf[pos] = x;
        }
      }
      break;
    }
    case 'I': {
      const r = nd.params.r;
      const v = st.v[nd.name];
      const dtSim = st.dtSim;
      for (let i = 0; i < N; i += 1) {
        v[i] = v[i] + r[i] * xin[i] * dtSim;
        out[i] = v[i];
      }
      break;
    }
    case 'IF': {
      const r = nd.params.r;
      const vThr = nd.params.v_threshold;
      const vReset = nd.params.v_reset;
      const v = st.v[nd.name];
      const dtSim = st.dtSim;
      for (let i = 0; i < N; i += 1) {
        let vn = v[i] + r[i] * xin[i] * dtSim;
        vn = Math.fround(vn);
        const z = spikeCompare(vn, vThr[i]) ? 1 : 0;
        if (z === 1) applyReset(v, i, vReset, vThr);
        else v[i] = vn;
        out[i] = z;
      }
      break;
    }
    case 'LI': {
      const r = nd.params.r;
      const vLeak = nd.params.v_leak;
      const c = st.cMem[nd.name];
      const inpM = st.inpMem[nd.name];
      const v = st.v[nd.name];
      for (let i = 0; i < N; i += 1) {
        let vn = vLeak[i] + (v[i] - vLeak[i]) * c[i] + r[i] * xin[i] * inpM[i];
        vn = Math.fround(vn);
        v[i] = vn;
        out[i] = vn;
      }
      break;
    }
    case 'LIF': {
      const r = nd.params.r;
      const vLeak = nd.params.v_leak;
      const vThr = nd.params.v_threshold;
      const vReset = nd.params.v_reset;
      const c = st.cMem[nd.name];
      const inpM = st.inpMem[nd.name];
      const v = st.v[nd.name];
      for (let i = 0; i < N; i += 1) {
        let vn = vLeak[i] + (v[i] - vLeak[i]) * c[i] + r[i] * xin[i] * inpM[i];
        vn = Math.fround(vn);
        const z = spikeCompare(vn, vThr[i]) ? 1 : 0;
        if (z === 1) applyReset(v, i, vReset, vThr);
        else v[i] = vn;
        out[i] = z;
      }
      break;
    }
    case 'CubaLI': {
      const r = nd.params.r;
      const vLeak = nd.params.v_leak;
      const wIn = nd.params.w_in;
      const cSyn = st.cSyn[nd.name];
      const cMem = st.cMem[nd.name];
      const inpS = st.inpSyn[nd.name];
      const inpM = st.inpMem[nd.name];
      const v = st.v[nd.name];
      const iArr = st.i[nd.name];
      for (let i = 0; i < N; i += 1) {
        let iNew = iArr[i] * cSyn[i] + wIn[i] * xin[i] * inpS[i];
        iNew = Math.fround(iNew);
        let vn = vLeak[i] + (v[i] - vLeak[i]) * cMem[i] + r[i] * iNew * inpM[i];
        vn = Math.fround(vn);
        iArr[i] = iNew;
        v[i] = vn;
        out[i] = vn;
      }
      break;
    }
    case 'CubaLIF': {
      const r = nd.params.r;
      const vLeak = nd.params.v_leak;
      const vThr = nd.params.v_threshold;
      const vReset = nd.params.v_reset;
      const wIn = nd.params.w_in;
      const cSyn = st.cSyn[nd.name];
      const cMem = st.cMem[nd.name];
      const inpS = st.inpSyn[nd.name];
      const inpM = st.inpMem[nd.name];
      const v = st.v[nd.name];
      const iArr = st.i[nd.name];
      for (let i = 0; i < N; i += 1) {
        let iNew = iArr[i] * cSyn[i] + wIn[i] * xin[i] * inpS[i];
        iNew = Math.fround(iNew);
        let vn = vLeak[i] + (v[i] - vLeak[i]) * cMem[i] + r[i] * iNew * inpM[i];
        vn = Math.fround(vn);
        const z = spikeCompare(vn, vThr[i]) ? 1 : 0;
        if (z === 1) applyReset(v, i, vReset, vThr);
        else v[i] = vn;
        iArr[i] = iNew;
        out[i] = z;
      }
      break;
    }
    case 'Linear': {
      const w = nd.params.weight;
      const [outD, inD] = nd.weightDims;
      for (let o = 0; o < outD; o += 1) {
        let acc = 0;
        const row = o * inD;
        for (let k = 0; k < inD; k += 1) acc += w[row + k] * xin[k];
        out[o] = acc;
      }
      break;
    }
    case 'Affine': {
      const w = nd.params.weight;
      const b = nd.params.bias;
      const [outD, inD] = nd.weightDims;
      for (let o = 0; o < outD; o += 1) {
        let acc = 0;
        const row = o * inD;
        for (let k = 0; k < inD; k += 1) acc += w[row + k] * xin[k];
        out[o] = acc + b[o];
      }
      break;
    }
    case 'Conv1d':
      stepConv1d(nd, xin, out);
      break;
    case 'Conv2d':
      stepConv2d(nd, xin, out);
      break;
    case 'SumPool2d':
      stepPool2d(nd, xin, out, false);
      break;
    case 'AvgPool2d':
      stepPool2d(nd, xin, out, true);
      break;
    default:
      throw new SimError('unsupported-type', `未知节点类型 '${nd.type}'（节点 '${nd.name}'）`, { node: nd.name });
  }
}

/** Conv1d 直接卷积（stride/dilation/groups/bias；padding 见头注释） */
function stepConv1d(nd, xin, out) {
  const w = nd.params.weight;
  const bias = nd.params.bias;
  const [cout, cinG, k] = nd.weightDims;
  const groups = nd.params.groups;
  const [c, n] = nd.shapeIn;
  const [, lOut] = nd.shapeOut;
  const stride = asNum(nd.params.stride, 0, 1);
  const dil = asNum(nd.params.dilation, 0, 1);
  const isSame = nd.params.padding === 'same';
  const isPadInt = typeof nd.params.padding === 'number';
  const padL = isSame
    ? Math.floor((dil * (k - 1)) / 2)
    : (isPadInt ? nd.params.padding : padPerSide(nd.params.padding, 0));
  for (let o = 0; o < cout; o += 1) {
    const g0 = Math.floor(o / (cout / groups)) * cinG;
    for (let oy = 0; oy < lOut; oy += 1) {
      let acc = 0;
      const inStart = oy * stride - padL;
      for (let ci = 0; ci < cinG; ci += 1) {
        const chanBase = (g0 + ci) * n;
        const wBase = (o * cinG + ci) * k;
        for (let kk = 0; kk < k; kk += 1) {
          const xx = inStart + kk * dil;
          if (xx >= 0 && xx < n) acc += w[wBase + kk] * xin[chanBase + xx];
        }
      }
      out[o * lOut + oy] = acc + bias[o];
    }
  }
}

/** Conv2d 直接卷积（stride/dilation/groups/bias；padding 见头注释） */
function stepConv2d(nd, xin, out) {
  const w = nd.params.weight;
  const bias = nd.params.bias;
  const [cout, cinG, kH, kW] = nd.weightDims;
  const groups = nd.params.groups;
  const [c, h, wd] = nd.shapeIn;
  const [, hOut, wOut] = nd.shapeOut;
  const sH = asNum(nd.params.stride, 0, 1);
  const sW = asNum(nd.params.stride, 1, 1);
  const dH = asNum(nd.params.dilation, 0, 1);
  const dW = asNum(nd.params.dilation, 1, 1);
  const isSame = nd.params.padding === 'same';
  const isPadNum = typeof nd.params.padding === 'number';
  const padTop = isSame
    ? Math.floor((dH * (kH - 1)) / 2)
    : (isPadNum ? nd.params.padding : padPerSide(nd.params.padding, 0));
  const padLeft = isSame
    ? Math.floor((dW * (kW - 1)) / 2)
    : (isPadNum ? nd.params.padding : padPerSide(nd.params.padding, 1));
  for (let o = 0; o < cout; o += 1) {
    const g0 = Math.floor(o / (cout / groups)) * cinG;
    for (let oy = 0; oy < hOut; oy += 1) {
      const yStart = oy * sH - padTop;
      for (let ox = 0; ox < wOut; ox += 1) {
        let acc = 0;
        const xStart = ox * sW - padLeft;
        for (let ci = 0; ci < cinG; ci += 1) {
          const chanBase = (g0 + ci) * h * wd;
          const wBase = (o * cinG + ci) * kH * kW;
          for (let ky = 0; ky < kH; ky += 1) {
            const yy = yStart + ky * dH;
            if (yy < 0 || yy >= h) continue;
            for (let kx = 0; kx < kW; kx += 1) {
              const xx = xStart + kx * dW;
              if (xx < 0 || xx >= wd) continue;
              acc += w[wBase + ky * kW + kx] * xin[chanBase + yy * wd + xx];
            }
          }
        }
        out[(o * hOut + oy) * wOut + ox] = acc + bias[o];
      }
    }
  }
}

/** 2D 池化；avg=true 平均（填充 0 计入分母，count_include_pad），false 求和 */
function stepPool2d(nd, xin, out, avg) {
  const [c, h, wd] = nd.shapeIn;
  const [, hOut, wOut] = nd.shapeOut;
  const kH = asNum(nd.params.kernel_size, 0, 1);
  const kW = asNum(nd.params.kernel_size, 1, 1);
  const sH = asNum(nd.params.stride, 0, 1);
  const sW = asNum(nd.params.stride, 1, 1);
  const pH = padPerSide(nd.params.padding, 0);
  const pW = padPerSide(nd.params.padding, 1);
  const denom = kH * kW;
  for (let o = 0; o < c; o += 1) {
    const base = o * h * wd;
    for (let oy = 0; oy < hOut; oy += 1) {
      const yStart = oy * sH - pH;
      for (let ox = 0; ox < wOut; ox += 1) {
        let acc = 0;
        const xStart = ox * sW - pW;
        for (let ky = 0; ky < kH; ky += 1) {
          const yy = yStart + ky;
          if (yy < 0 || yy >= h) continue;
          for (let kx = 0; kx < kW; kx += 1) {
            const xx = xStart + kx;
            if (xx < 0 || xx >= wd) continue;
            acc += xin[base + yy * wd + xx];
          }
        }
        out[(o * hOut + oy) * wOut + ox] = avg ? acc / denom : acc;
      }
    }
  }
}

/**
 * 运行仿真。
 * opts = {
 *   dt: number（秒，>0）,
 *   steps: int（>=1）,
 *   inputs: { [Input节点名]: Float32Array|number[]（长度 steps*prod(shape)） },
 *   probes?: string[]（缺省 = 全部 Output 节点；'*' = 全部节点），
 *   path?: string[]（compileGraph 的子图路径，透传），
 * }
 * 返回 { dt, steps, records: { [节点名]: { shape, output, v?, z? } } }。
 */
export function runSimulation(doc, opts) {
  if (!opts || typeof opts !== 'object') {
    throw new SimError('bad-input', 'runSimulation 需要 opts 对象');
  }
  const { dt, steps } = opts;
  if (typeof dt !== 'number' || !Number.isFinite(dt) || dt <= 0) {
    throw new SimError('bad-input', `dt 必须是正的有限数（秒），得到 ${dt}`, { dt });
  }
  if (!Number.isInteger(steps) || steps < 1) {
    throw new SimError('bad-input', `steps 必须是 >=1 的整数，得到 ${steps}`, { steps });
  }

  const graph = compileGraph(doc, { path: opts.path || [] });
  const { order, nodes } = graph;
  const allNames = order;

  // 输入检查
  const inputNodes = allNames.filter((n) => nodes[n].type === 'Input');
  const inputSet = new Set(inputNodes);
  const inputs = {};
  for (const [name, arr] of Object.entries(opts.inputs || {})) {
    if (!inputSet.has(name)) {
      throw new SimError('bad-input', `inputs 里的 '${name}' 不是图中的 Input 节点（可用：${inputNodes.join(', ') || '（无）'}）`, { input: name });
    }
    const nd = nodes[name];
    const want = opts.steps * prodOf(nd.shapeOut);
    const got = arr.length;
    if (got !== want) {
      throw new SimError('bad-input', `Input 节点 '${name}' 的数据长度 ${got} 与 steps×prod(shape)=${want} 不符`, {
        input: name, expected: want, got,
      });
    }
    inputs[name] = arr instanceof F32 ? arr : toF32(arr);
  }

  // probes 检查（'*' = 全部节点；缺省 = 全部 Output 节点）
  const outputNames = allNames.filter((n) => nodes[n].type === 'Output');
  let probeList;
  if (opts.probes === undefined) probeList = outputNames;
  else if (opts.probes === '*') probeList = allNames;
  else {
    probeList = opts.probes;
    const known = new Set(allNames);
    for (const p of probeList) {
      if (!known.has(p)) {
        throw new SimError('bad-input', `probes 里的 '${p}' 不是图中的节点（可用：${allNames.join(', ')}）`, { probe: p });
      }
    }
  }

  // 运行期状态（cMem/cSyn：衰减系数 a；inpMem/inpSyn：输入系数 1−a；dtSim：float32 的 dt）
  const st = {
    v: {}, i: {}, cMem: {}, cSyn: {}, inpMem: {}, inpSyn: {}, delayBufs: {}, dtSim: Math.fround(dt),
  };
  const cur = {};
  const prev = {};
  const records = {};
  const NEURON_WITH_V = new Set(['I', 'IF', 'LI', 'LIF', 'CubaLI', 'CubaLIF']);
  const SPIKING = new Set(['IF', 'LIF', 'CubaLIF']);

  for (const name of order) {
    const nd = nodes[name];
    const shape = nd.shapeOut;
    const N = prodOf(shape);
    nd.N = N;
    cur[name] = new F32(N);
    prev[name] = new F32(N);
    if (probeList.includes(name)) {
      const rec = { shape: [...shape], output: new F32(opts.steps * N) };
      if (NEURON_WITH_V.has(nd.type)) rec.v = new F32(opts.steps * N);
      if (SPIKING.has(nd.type)) rec.z = rec.output; // z 与 output 同数组
      records[name] = rec;
    }
    // dt 相关量：衰减系数与输入系数（float64 算完存 float32，1−a 用 −expm1 防抵消）、延迟步数
    if (nd.type === 'LI' || nd.type === 'LIF') {
      const c = new F32(N);
      const om = new F32(N);
      for (let i = 0; i < N; i += 1) {
        c[i] = Math.exp(-dt / nd.params.tau[i]);
        om[i] = -Math.expm1(-dt / nd.params.tau[i]);
      }
      st.cMem[name] = c;
      st.inpMem[name] = om;
    }
    if (nd.type === 'CubaLI' || nd.type === 'CubaLIF') {
      const cM = new F32(N);
      const cS = new F32(N);
      const omM = new F32(N);
      const omS = new F32(N);
      for (let i = 0; i < N; i += 1) {
        cM[i] = Math.exp(-dt / nd.params.tau_mem[i]);
        cS[i] = Math.exp(-dt / nd.params.tau_syn[i]);
        omM[i] = -Math.expm1(-dt / nd.params.tau_mem[i]);
        omS[i] = -Math.expm1(-dt / nd.params.tau_syn[i]);
      }
      st.cMem[name] = cM;
      st.cSyn[name] = cS;
      st.inpMem[name] = omM;
      st.inpSyn[name] = omS;
    }
    if (nd.type === 'LI' || nd.type === 'LIF' || nd.type === 'CubaLI' || nd.type === 'CubaLIF') {
      const v = new F32(N);
      for (let i = 0; i < N; i += 1) v[i] = nd.params.v_leak[i]; // 初始 v = v_leak
      st.v[name] = v;
    }
    if (nd.type === 'I' || nd.type === 'IF') {
      st.v[name] = new F32(N); // 初始 v = 0
    }
    if (nd.type === 'CubaLI' || nd.type === 'CubaLIF') {
      st.i[name] = new F32(N); // 初始 i = 0
    }
    if (nd.type === 'Delay') {
      const stepsArr = new Int32Array(N);
      const bufs = [];
      for (let i = 0; i < N; i += 1) {
        const d = Math.floor(nd.params.delay[i] / dt + 0.5); // 四舍五入，.5 恒向上
        stepsArr[i] = d;
        bufs.push(new F32(Math.max(d, 1))); // d=0 不用缓冲；仍分配 1 格避免空数组
      }
      nd.delaySteps = stepsArr;
      st.delayBufs[name] = bufs;
    }
  }

  // 逐步求值
  const scratch = new F32(maxWidth(nodes, order));
  for (let t = 0; t < opts.steps; t += 1) {
    for (const name of order) {
      const nd = nodes[name];
      // 1) 求输入和（float64 累加写回 float32；宽度按输入元素数）
      const xin = scratch;
      xin.fill(0, 0, nd.NIn);
      for (const src of nd.srcs) {
        const buf = src.prev ? prev[src.name] : cur[src.name];
        for (let i = 0; i < nd.NIn; i += 1) xin[i] += buf[i];
      }
      // 2) 节点计算，写 cur[name]
      stepNode(nd, xin, cur, st, t, inputs);
      // 3) 记录
      const rec = records[name];
      if (rec) {
        rec.output.set(cur[name], t * nd.N);
        if (rec.v) rec.v.set(st.v[name], t * nd.N);
      }
    }
    // 4) 本步结果固化：cur -> prev（供下一步回边读取）
    for (const name of order) prev[name].set(cur[name]);
  }

  return { dt: opts.dt, steps: opts.steps, records };
}

/** 所有节点里最大的输出元素数（scratch 缓冲用） */
function maxWidth(nodes, order) {
  let m = 1;
  for (const name of order) {
    const nd = nodes[name];
    const n = prodOf(nd.shapeOut);
    if (n > m) m = n;
  }
  return m;
}
