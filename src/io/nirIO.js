/**
 * 应用与核心模块之间的 io 胶水：文件读入、导出、视图模型构建。
 *
 * 核心模块（src/core/nir）不依赖 Vue 与 h5wasm；本文件负责：
 * - 创建 h5wasm 后端单例；
 * - 把用户选的 File 读成 NirDocument；
 * - 把 NirDocument 变成画布/侧栏用的视图模型（含形状推断的类型标注）；
 * - 导出 .nir（当前文档原样写出，供人工验证往返）。
 */

import {
  createH5wasmBackend, getOperatorInfo, inferTypes, readNir, writeNir,
  valueToPreview, SERIALIZABLE_TYPES,
} from '../core/nir/index.js';
import { isNumericDtype, isStringDtype } from '../core/nir/value.js';

let backendPromise = null;

/** h5wasm 后端单例（异步：首次调用时加载 wasm） */

/** 元数据预览用的 JSON：整数字组可能是 BigInt（i64），JSON.stringify 会抛错，这里转成字符串 */
function safeJson(v) {
  return JSON.stringify(v, (_k, x) => (typeof x === 'bigint' ? `${x}` : x));
}

export function getBackend() {
  if (!backendPromise) backendPromise = createH5wasmBackend();
  return backendPromise;
}

/** 单个节点字段的中文标签（显示用；核心算子表只管数据） */
export const FIELD_LABELS = {
  shape: '形状',
  weight: '权重',
  bias: '偏置',
  scale: '缩放因子',
  threshold: '阈值',
  delay: '延迟',
  tau: '时间常数',
  tau_syn: '突触时间常数',
  tau_mem: '膜时间常数',
  r: '电阻',
  v_leak: '泄漏电压',
  v_threshold: '阈值电压',
  v_reset: '重置电压',
  w_in: '输入权重',
  input_shape: '输入形状',
  stride: '步长',
  padding: '填充',
  dilation: '扩张',
  groups: '分组',
  kernel_size: '核大小',
  input_type: '输入形状',
  start_dim: '起始维度',
  end_dim: '结束维度',
};

/**
 * 读取 .nir 文件（HDF5）。
 * 返回 { doc, fileName }；解析失败抛错（错误信息写明是哪个节点哪个数据集）。
 */
export async function loadNirBytes(bytes, fileName) {
  const backend = await getBackend();
  const doc = await readNir(bytes, backend);
  return { doc, fileName: fileName || 'model.nir' };
}

export async function loadNirFile(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  return loadNirBytes(bytes, file.name);
}

/** 把当前文档按官方格式写出，返回 Blob（下载用） */
export async function exportNirDocument(doc) {
  const backend = await getBackend();
  const bytes = await writeNir(doc, backend);
  return new Blob([bytes], { type: 'application/x-hdf5' });
}

/**
 * 尽力推断形状：严格推断失败（图不完整等）就退化到逐节点字段推导，
 * 保证查看功能在怪文件上也不崩。
 */
export function computeTypes(doc) {
  try {
    const { types } = inferTypes(doc);
    return { types, ok: true };
  } catch (e) {
    // 逐节点退化：只用字段推导
    const types = {};
    const walk = (graph, prefix) => {
      for (const [name, node] of Object.entries(graph.children || {})) {
        const path = prefix ? `${prefix}.${name}` : name;
        const op = getOperatorInfo(node.type);
        let input = null;
        let output = null;
        if (node.type === 'Input' && node.fields.shape) {
          input = output = [...node.fields.shape.data].map(Number);
        } else if (node.type === 'Output' && node.fields.shape) {
          input = output = [...node.fields.shape.data].map(Number);
        } else if (op && op.deriveTypes) {
          const [i, o] = op.deriveTypes(node.fields);
          input = i;
          output = o;
        }
        types[path] = { input, output };
        if (node.children) walk(node, path);
      }
    };
    walk(doc.graph, '');
    return { types, ok: false, error: e.message };
  }
}

/** 格式化类型数组给显示：[784] -> "784"，[2,8,8] -> "2×8×8"；null -> '?'。
 * '?' 是语言无关的占位符号，侧栏显示时再按当前语言本地化（ModelSidebar 的 shapeText）。 */
function formatType(t) {
  if (!t) return '?';
  return t.join('×');
}

/** 收集一个节点（含子图内部）里出现过的全部类型（给画布配色/统计用） */
function collectTypes(node, set) {
  set.add(node.type);
  if (node.children) {
    for (const child of Object.values(node.children)) collectTypes(child, set);
  }
}

/** 逐元素编辑的元素数上限:超过就只给形状/统计量/整体缩放 */
export const EDITABLE_ELEMENT_LIMIT = 64;

/**
 * 把数值 NirValue 转成普通 number 数组(BigInt 转 Number)。
 */
function numericListOf(v) {
  if (!v || !isNumericDtype(v.dtype)) return null;
  return Array.from(v.data, (x) => (typeof x === 'bigint' ? Number(x) : x));
}

/**
 * 参数的编辑元信息:侧栏据此渲染输入框。
 * kind 见核心算子表('array'/'int'/'str'/'shape');未知数据集 kind='unknown'。
 */
function paramEditInfo(key, field, v) {
  const kind = field ? field.kind : 'unknown';
  const info = {
    key,
    kind,
    dtype: v.dtype,
    shape: [...(v.shape || [])],
    preview: valueToPreview(v),
    isString: isStringDtype(v.dtype),
    isScalarNumeric: isNumericDtype(v.dtype) && v.shape.length === 0,
  };
  if (isNumericDtype(v.dtype) && v.shape.length > 0) {
    const nums = numericListOf(v);
    const count = nums.length;
    let min = null;
    let max = null;
    let sum = 0;
    for (const x of nums) {
      if (min === null || x < min) min = x;
      if (max === null || x > max) max = x;
      sum += x;
    }
    info.elementCount = count;
    info.isLarge = count > EDITABLE_ELEMENT_LIMIT;
    info.stats = { count, min, max, mean: count > 0 ? sum / count : null };
    if (!info.isLarge) info.elements = nums;
    // 权重热图数据：Linear/Affine [out, in] 与 Conv [C_out, C_in, ...] 按 (shape[0], 其余维乘积) 展开；
    // 超过 4096 元素或单边超过 64 时截取前 64×64 子块并标记 truncated
    if (key === 'weight' && v.shape.length >= 2) {
      const totalRows = v.shape[0];
      const totalCols = v.shape.slice(1).reduce((a, b) => a * b, 1);
      const truncated = count > 4096 || totalRows > 64 || totalCols > 64;
      const rows = Math.min(totalRows, 64);
      const cols = Math.min(totalCols, 64);
      const values = new Array(rows * cols);
      let maxAbs = 0;
      for (let r = 0; r < rows; r += 1) {
        for (let c = 0; c < cols; c += 1) {
          const val = nums[r * totalCols + c];
          values[r * cols + c] = val;
          const a = Math.abs(val);
          if (a > maxAbs) maxAbs = a;
        }
      }
      info.heatmap = { rows, cols, totalRows, totalCols, truncated, values, maxAbs };
    }
  }
  return info;
}

/**
 * 构建画布/侧栏视图模型：
 * {
 *   nodes: { id: { id, type, label, metadataText, params: [...], inputText, outputText, childCount } },
 *   edges: [[src, dst], ...],
 *   summary: { nodeCount, edgeCount, knownTypes }
 * }
 * params 每项带编辑元信息(kind/dtype/shape/preview,小数组含 elements,大数组含 stats)。
 */
export function buildViewData(doc, types) {
  return buildViewDataAt(doc, [], types);
}

/**
 * 按"进入子图的路径"构建该层画布/侧栏视图模型(进入子图功能用)。
 * path 是从根图出发的子图名序列;类型标注用点号限定的全路径键
 * (如 ['block','lif'] 的类型键是 'block.lif'),节点 id 与边端点是局部名。
 * path 走不到的图抛错(调用方先用 clampViewPath 夹住)。
 */
export function buildViewDataAt(doc, path, types) {
  let graph = doc.graph;
  for (const name of path || []) {
    if (graph.type !== 'NIRGraph' || !graph.children || !(name in graph.children)) {
      throw new Error(`buildViewDataAt: graph not found at [${(path || []).join(', ')}]`);
    }
    graph = graph.children[name];
  }
  return buildGraphView(graph, path || [], types);
}

/** 把视图路径夹到文档里最深仍存在的图节点前缀(撤销可能把当前所在子图删掉) */
export function clampViewPath(doc, path) {
  const kept = [];
  let cur = doc && doc.graph;
  for (const name of path || []) {
    if (!cur || cur.type !== 'NIRGraph' || !cur.children || !(name in cur.children)) break;
    cur = cur.children[name];
    kept.push(name);
  }
  return kept;
}

function buildGraphView(graph, path, types) {
  const prefix = path.length > 0 ? path.join('.') : '';
  const typeKeyOf = (id) => (prefix ? `${prefix}.${id}` : id);
  const nodes = {};
  for (const [id, node] of Object.entries(graph.children || {})) {
    const op = getOperatorInfo(node.type);
    const t = types[typeKeyOf(id)] || { input: null, output: null };

    // 参数清单：算子表字段 + 保留的未知数据集
    const params = [];
    for (const field of (op ? op.fields : [])) {
      const v = node.fields[field.name];
      if (v === undefined) continue;
      params.push({
        ...paramEditInfo(field.name, field, v),
        // label 是中文正典（测试/兜底用）；显示层按 param.key 从 i18n 的 paramLabels.* 取当前语言
        label: FIELD_LABELS[field.name] || field.name,
        optionalInFile: Boolean(field.fileOptional) && !(field.name in node.fields),
        present: true,
      });
    }
    for (const [name, v] of Object.entries(node.otherDatasets || {})) {
      params.push({
        ...paramEditInfo(name, null, v),
        // 非标准字段：显示层渲染成 "名字（非标准字段）"，语言随界面
        nonStandard: true,
        label: `${name}（非标准字段）`,
        present: true,
      });
    }
    if (node.type === 'NIRGraph' && node.children) {
      params.push({
        key: '__children',
        label: '子节点数',
        preview: String(Object.keys(node.children).length),
        present: true,
      });
    }

    // 元数据：字符串直接显示，数组/嵌套给预览
    const metadataText = {};
    for (const [key, v] of Object.entries(node.metadata || {})) {
      metadataText[key] = (v && typeof v === 'object' && 'dtype' in v)
        ? valueToPreview(v, 8)
        : safeJson(v);
    }

    nodes[id] = {
      id,
      type: node.type,
      // 子图节点在画布上要能看出里面有几个节点
      label: node.type === 'NIRGraph'
        ? `${id}\n(子图·${Object.keys(node.children || {}).length}节点)`
        : `${id}\n(${op ? op.label : node.type})`,
      params,
      metadataText,
      inputText: formatType(t.input),
      outputText: formatType(t.output),
      childCount: node.children ? Object.keys(node.children).length : 0,
    };
  }

  const edges = (graph.edgePairs || []).map(([a, b]) => [a, b]);

  const knownTypes = new Set();
  collectTypes(graph, knownTypes);
  const knownCount = [...knownTypes].filter((t) => SERIALIZABLE_TYPES.includes(t)).length;

  return {
    nodes,
    edges,
    summary: {
      nodeCount: Object.keys(nodes).length,
      edgeCount: edges.length,
      knownTypes: knownCount,
      unknownTypes: knownTypes.size - knownCount,
    },
  };
}

/**
 * 读文件并一步构建视图模型（应用入口用）。
 * 返回 { doc, view, types, typeCheckOk, typeCheckError, fileName }。
 */
export async function openNirFile(file) {
  const { doc, fileName } = await loadNirFile(file);
  const { types, ok, error } = computeTypes(doc);
  const view = buildViewData(doc, types);
  return { doc, view, types, typeCheckOk: ok, typeCheckError: error, fileName };
}

// ---- 文档图查询小助手（纯函数，零依赖；原在 components/sim/analysis.js，分层轮挪到 io：
//      io/nwbExportClient 与界面件都要用，io 层是双方都能依赖的下层）----

/**
 * 深度优先收集文档里全部节点：返回 [{ name(点号限定的全路径), type }]。
 * 根层节点名不带前缀，子图内部节点带 "子图名.节点名" 前缀（与引擎的 records 键一致）。
 */
export function collectNodes(doc) {
  const out = [];
  const walk = (graph, prefix) => {
    for (const [name, node] of Object.entries((graph && graph.children) || {})) {
      const path = prefix ? `${prefix}.${name}` : name;
      out.push({ name: path, type: node.type });
      if (node.type === 'NIRGraph' && node.children) walk(node, path);
    }
  };
  walk(doc && doc.graph, '');
  return out;
}

/**
 * 收集 Input 端口节点：[{ name, n }]，n = shape 各维乘积（刺激数据的通道数）。
 * shape 缺失或非正的节点跳过（引擎也跑不了它们）。
 */
export function inputNodesOf(doc) {
  const inputs = [];
  for (const node of collectNodes(doc)) {
    if (node.type !== 'Input') continue;
    const graph = nodeAt(doc, node.name);
    const shapeValue = graph && graph.fields && graph.fields.shape;
    if (!shapeValue || !shapeValue.data) continue;
    const dims = [...shapeValue.data].map((x) => Number(x));
    if (dims.length === 0 || dims.some((d) => !Number.isFinite(d) || d <= 0)) continue;
    const n = dims.reduce((a, b) => a * b, 1);
    inputs.push({ name: node.name, n });
  }
  return inputs;
}

/** 按点号路径取文档节点（取不到返回 null） */
export function nodeAt(doc, path) {
  let cur = doc && doc.graph;
  for (const part of String(path || '').split('.')) {
    if (!cur || cur.type !== 'NIRGraph' || !cur.children || !(part in cur.children)) return null;
    cur = cur.children[part];
  }
  return cur;
}

