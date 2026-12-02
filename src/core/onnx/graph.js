/**
 * ONNX 图辅助（纯逻辑，不依赖 Vue/DOM/npm）：
 * - 生产者/消费者索引（张量名 -> 节点）；
 * - 拓扑排序（ONNX 规范不保证 node 顺序按拓扑给出，必须自己排）；
 * - 形状传播（value_info 优先，initializer/算子属性次之，推不出记 null——MVP 允许
 *   unknown 形状出现在不受影响的边上）；
 * - 不支持算子收集（collectUnsupported，拒绝清单的来源）。
 *
 * 唯一跨层复用：calculateConvOutput 来自 core/nir 桶出口——与 NIR 形状推断共用同一实现，
 * 保证 ONNX 侧传播公式与 NIR 侧推断公式逐位一致。
 */

import { OnnxConversionError } from './errors.js';
import { SUPPORTED_OPS } from './map.js';
import { calculateConvOutput } from '../nir/index.js';

/** 张量名 -> 产出它的节点（ONNX 规定张量只能被产出一次，重复即 bad-proto） */
export function buildProducerIndex(graph) {
  const producer = new Map();
  for (const node of graph.nodes) {
    for (const t of node.outputs) {
      if (producer.has(t)) {
        throw new OnnxConversionError('bad-proto', { tensor: t }, `张量 '${t}' 被两个节点同时产出（'${producer.get(t).name}' 与 '${node.name}'）`);
      }
      producer.set(t, node);
    }
  }
  return producer;
}

/** 张量名 -> 消费它的节点数组 */
export function buildConsumerIndex(graph) {
  const consumers = new Map();
  for (const node of graph.nodes) {
    for (const t of node.inputs) {
      if (!consumers.has(t)) consumers.set(t, []);
      consumers.get(t).push(node);
    }
  }
  return consumers;
}

/**
 * 拓扑排序（Kahn）。返回节点数组的一个排列（原节点对象，顺序即拓扑序）。
 * 图中有环（ONNX 规定必须是 DAG）抛 bad-proto。
 */
export function topologicalOrder(graph) {
  const producer = buildProducerIndex(graph);
  const n = graph.nodes.length;
  // 每个节点依赖"产出它每个非常量输入"的节点；自己消费自己的输出按环处理
  const inDegree = new Map(graph.nodes.map((node) => [node, 0]));
  const dependents = new Map(graph.nodes.map((node) => [node, []]));
  for (const node of graph.nodes) {
    for (const t of node.inputs) {
      const p = producer.get(t);
      if (!p) continue;
      if (p === node) {
        throw new OnnxConversionError('bad-proto', { node: node.name || node.opType }, `节点 '${node.name || node.opType}' 消费自己的输出（环）`);
      }
      inDegree.set(node, inDegree.get(node) + 1);
      dependents.get(p).push(node);
    }
  }
  const ready = graph.nodes.filter((node) => inDegree.get(node) === 0);
  const order = [];
  while (ready.length > 0) {
    const node = ready.pop();
    order.push(node);
    for (const m of dependents.get(node)) {
      const d = inDegree.get(m) - 1;
      inDegree.set(m, d);
      if (d === 0) ready.push(m);
    }
  }
  if (order.length !== n) {
    const done = new Set(order);
    const stuck = graph.nodes.filter((node) => !done.has(node)).map((node) => node.name || node.opType);
    throw new OnnxConversionError('bad-proto', { nodes: stuck }, `图里有环或不可达节点（ONNX 要求 DAG）：${stuck.join(', ')}`);
  }
  return order;
}

/**
 * 收集不支持的算子：不在映射表里的 opType，去重、保持首次出现顺序。
 * supportedOps 缺省用 map.js 的 SUPPORTED_OPS。
 */
export function collectUnsupported(graph, supportedOps = SUPPORTED_OPS) {
  const seen = new Set();
  const ops = [];
  for (const node of graph.nodes) {
    if (!supportedOps.has(node.opType) && !seen.has(node.opType)) {
      seen.add(node.opType);
      ops.push(node.opType);
    }
  }
  return ops;
}

/** 把 ValueInfo 的形状（可能含 null 动态维）拷贝一份 */
function shapeOf(vi) {
  return vi && vi.shape ? [...vi.shape] : null;
}

/** per 维非空则返回 [非空副本, true]；任一维未知即整串视为部分未知（null 维保留） */
function padPerDim(padsInts, ndim) {
  // ONNX pads 布局：[x1_begin..xn_begin, x1_end..xn_end]
  const begin = padsInts.slice(0, ndim);
  const end = padsInts.slice(ndim, ndim * 2);
  if (begin.length !== ndim || end.length !== ndim) return null;
  return begin.map((b, i) => [b, end[i]]);
}

/**
 * 形状传播。返回 Map<张量名, { dims: (number|null)[]|null, elemType: number|null }>。
 * 种子：initializer 的 dims、graph input/output 的 value_info、图内 value_info、Constant 的张量属性。
 * 只对受支持且形状可推的算子传播；推不出记 null（不阻塞）。
 * 注意：这里传播的是 ONNX 全形状（含批量维）；批量剥离是 convert 层的约定。
 */
export function propagateShapes(graph) {
  const shapes = new Map();
  const elemTypes = new Map();
  const order = topologicalOrder(graph);

  const seed = (name, dims, elemType) => {
    if (dims && !shapes.has(name)) shapes.set(name, [...dims]);
    if (elemType != null && !elemTypes.has(name)) elemTypes.set(name, elemType);
  };
  for (const [name, t] of Object.entries(graph.initializers)) seed(name, t.dims, t.dtypeOnnx);
  for (const vi of graph.inputs) seed(vi.name, shapeOf(vi), vi.elemType);
  for (const vi of graph.outputs) seed(vi.name, shapeOf(vi), vi.elemType);
  for (const [name, vi] of Object.entries(graph.valueInfos)) seed(name, vi.shape, vi.elemType);

  const dimsOf = (name) => (shapes.has(name) ? shapes.get(name) : null);
  const initDims = (name) => (graph.initializers[name] ? graph.initializers[name].dims : null);
  const setOut = (node, dims) => {
    if (dims) shapes.set(node.outputs[0], dims);
    const et = node.inputs.length > 0 && elemTypes.has(node.inputs[0]) ? elemTypes.get(node.inputs[0]) : null;
    if (et != null) elemTypes.set(node.outputs[0], et);
  };

  const attrInt = (node, name, dflt) => {
    const a = node.attrs[name];
    return a && a.kind === 'int' ? a.value : dflt;
  };
  const attrInts = (node, name, dflt) => {
    const a = node.attrs[name];
    return a && a.kind === 'ints' ? a.value : dflt;
  };

  for (const node of order) {
    if (node.outputs.length !== 1) continue;
    const out = node.outputs[0];
    if (shapes.has(out)) continue; // value_info 已给出，不覆盖（官方 infer_shapes 语义）
    const in0 = dimsOf(node.inputs[0]);
    switch (node.opType) {
      case 'Constant': {
        const t = node.attrs.value;
        if (t && t.kind === 'tensor' && t.value) setOut(node, [...t.value.dims]);
        break;
      }
      case 'Gemm': {
        if (!in0) break;
        const b = initDims(node.inputs[1]);
        if (!b || b.length !== 2 || in0.length < 1) break;
        const transB = attrInt(node, 'transB', 0);
        const nOut = transB ? b[0] : b[1];
        setOut(node, [...in0.slice(0, -1), nOut]);
        break;
      }
      case 'MatMul': {
        if (!in0) break;
        const b = initDims(node.inputs[1]);
        if (!b || b.length !== 2 || in0.length < 1) break;
        setOut(node, [...in0.slice(0, -1), b[1]]);
        break;
      }
      case 'Conv': {
        if (!in0 || in0.length < 2) break;
        const w = initDims(node.inputs[1]);
        if (!w) break;
        const ndim = in0.length - 2;
        const strides = attrInts(node, 'strides', Array(ndim).fill(1));
        const dilations = attrInts(node, 'dilations', Array(ndim).fill(1));
        const padsRaw = attrInts(node, 'pads', Array(ndim * 2).fill(0));
        const autoPad = (() => {
          const a = node.attrs.auto_pad;
          return a && a.kind === 'string' ? a.value : 'NOT_SET';
        })();
        if (autoPad !== 'NOT_SET' && autoPad !== 'VALID') break; // same 类：保守记 unknown
        const perDim = padPerDim(padsRaw, ndim);
        if (!perDim) break;
        const spatial = in0.slice(2);
        if (spatial.some((d) => d == null)) break;
        const padding = perDim.map(([b, e]) => (b === e ? b : null)); // 非对称 pad 公式不适用，记未知
        if (padding.some((p) => p == null)) break;
        if (strides.length !== ndim || dilations.length !== ndim) break;
        if (strides.some((s) => s !== strides[0]) || dilations.some((d) => d !== dilations[0])) {
          // per 维不同的 stride/dilation 公式仍成立，但逐维展开：
          const outSpatial = spatial.map((d, i) => {
            const [k, s, dl, p] = [w[2 + i], strides[i], dilations[i], padding[i]];
            return Math.floor((d + 2 * p - dl * (k - 1) - 1) / s + 1);
          });
          setOut(node, [in0[0], w[0], ...outSpatial]);
          break;
        }
        setOut(node, [in0[0], w[0], ...calculateConvOutput(spatial, padding, dilations[0], w.slice(2), strides[0])]);
        break;
      }
      case 'AveragePool':
      case 'MaxPool': {
        // MaxPool 也传播：maxPoolAsAvg 选项开启时下游 Flatten 等需要它的输出形状
        //（默认关闭时整个模型在拒绝清单就被拦下，传播结果不会被用到）
        if (!in0 || in0.length < 2) break;
        const ndim = in0.length - 2;
        if (ndim !== 2) break;
        const kernel = attrInts(node, 'kernel_shape', null);
        if (!kernel || kernel.length !== 2) break;
        const strides = attrInts(node, 'strides', [...kernel]);
        const padsRaw = attrInts(node, 'pads', [0, 0, 0, 0]);
        const perDim = padPerDim(padsRaw, 2);
        if (!perDim) break;
        const padding = perDim.map(([b, e]) => (b === e ? b : null));
        if (padding.some((p) => p == null)) break;
        const spatial = in0.slice(2);
        if (spatial.some((d) => d == null)) break;
        setOut(node, [in0[0], in0[1], ...calculateConvOutput(spatial, padding, 1, kernel, strides)]);
        break;
      }
      case 'Flatten': {
        if (!in0) break;
        const axis = attrInt(node, 'axis', 1);
        const a = Math.max(Math.min(axis, in0.length), 0);
        const left = in0.slice(0, a);
        const right = in0.slice(a);
        if (left.some((d) => d == null) || right.some((d) => d == null)) break;
        setOut(node, [left.reduce((x, y) => x * y, 1), right.reduce((x, y) => x * y, 1)]);
        break;
      }
      case 'ReLU':
      case 'Identity':
        if (in0) setOut(node, [...in0]);
        break;
      case 'BatchNormalization':
        // 推理 BN 保形；折叠流程（convert 3d）要求下游形状可推
        if (in0) setOut(node, [...in0]);
        break;
      case 'Add': {
        const d1 = dimsOf(node.inputs[0]);
        const d2 = dimsOf(node.inputs[1]);
        const chosen = d1 || d2; // 融合后 broadcast 不再相关；传播期取第一个已知的
        if (chosen) setOut(node, [...chosen]);
        break;
      }
      default:
        break; // 不支持的算子不传播（转换前会先被拒绝清单拦下）
    }
  }
  const result = new Map();
  for (const [name, dims] of shapes.entries()) {
    result.set(name, { dims: [...dims], elemType: elemTypes.has(name) ? elemTypes.get(name) : null });
  }
  return result;
}
