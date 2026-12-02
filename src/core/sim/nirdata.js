/**
 * NIRData（仿真记录）的 HDF5 编解码，与官方 nir.serialization.write_data /
 * read_data 的布局逐字段一致（nir 1.0.8）：
 *
 *   /                        组属性 __type__ = "NIRGraphData"
 *   /nodes/<名>/             组属性 __type__ = "NIRNodeData" | "NIRGraphData"
 *     NIRGraphData：递归的 nodes/<子名>/...
 *     NIRNodeData：
 *       observables/<观测量名>/   组属性 __type__ = "TimeGriddedData"，属性 dt（float，秒）
 *         data                数据集，形状 (n_samples, n_time_steps, n_neurons)
 *
 * 注意：__type__ 与 dt 都是组属性（写在观测量组上），data 才是数据集——与官方
 * _write_time_gridded / _read_time_gridded 逐字段对应。
 *
 * 本模块只写 TimeGriddedData（output 与 v）；z 与 output 是同一数组，不重复写。
 * 记录的键是展平图里的限定名（子图内部节点形如 'blk.lif'）；传入 graph（文档图
 * 节点）时按子图层级嵌套写出（与官方 NIRGraphData 的层级一致），不传 graph 时
 * 全部平铺在根上。
 *
 * 属性访问说明：核心 HDF5 backend 接口（src/core/nir/hdf5.js）原本只有数据集
 * 读写；NIRData 布局必须用组属性。ensureAttrBackend 会在现有 backend 上补
 * writeAttr / readAttr 两个方法（按 h5wasm 句柄约定 handle.file 实现）；
 * encodeNirData / parseNirData 内部都会先过这个适配，backend 已带属性方法时原样
 * 返回。backend 一律由调用方传入（sim 核心不 import io 层）。encodeNirData /
 * parseNirData 是异步函数（backend 的 create/open 是异步接口）。
 */

import { assertBackend } from '../nir/hdf5.js';
import { SimError } from './engine.js';

/**
 * 给现有 backend 补属性读写（已有则原样返回）。
 * writeAttr(handle, path, name, value)：value 为 string | number。
 * readAttr(handle, path, name)：属性不存在返回 undefined。
 * 按 h5wasm 句柄约定（handle.file 是 File/Group 树）实现；其他 backend 需自行实现
 * 这两个方法后再传入。
 */
export function ensureAttrBackend(backend) {
  assertBackend(backend);
  if (typeof backend.writeAttr === 'function' && typeof backend.readAttr === 'function') {
    return backend;
  }
  const nodeAt = (handle, path) => {
    const file = handle && handle.file;
    if (!file || typeof file.get !== 'function') {
      throw new SimError('bad-input', 'ensureAttrBackend: 传入的 backend 句柄不是 h5wasm 约定（缺少 handle.file），请自行实现 writeAttr/readAttr');
    }
    return path ? file.get(path) : file;
  };
  return {
    ...backend,
    writeAttr(handle, path, name, value) {
      nodeAt(handle, path).create_attribute(name, value);
    },
    readAttr(handle, path, name) {
      const attrs = nodeAt(handle, path).attrs;
      const attr = attrs ? attrs[name] : undefined;
      return attr === undefined ? undefined : attr.value;
    },
  };
}

// ---------------------------------------------------------------------------
// 编码：records -> NIRData HDF5 字节
// ---------------------------------------------------------------------------

/** 写一个 TimeGriddedData 观测量组：属性 __type__ 与 dt 在组上，data 是数据集 */
function writeTimeGridded(backend, handle, groupPath, flatData, shape, dt, where) {
  backend.createGroup(handle, groupPath);
  backend.writeAttr(handle, groupPath, '__type__', 'TimeGriddedData');
  backend.writeDataset(handle, `${groupPath}/data`, {
    dtype: 'f32', shape, data: flatData,
  }, {});
  backend.writeAttr(handle, groupPath, 'dt', dt);
  void where;
}

/**
 * 把一份记录写到一个节点组（NIRNodeData）。
 * rec = { output: Float32Array, v?: Float32Array, shape: number[] }；steps 由长度/元素数推出。
 */
function writeNodeData(backend, handle, groupPath, rec, dt, where) {
  const n = rec.shape.reduce((a, b) => a * b, 1);
  if (rec.output.length % n !== 0) {
    throw new SimError('bad-input', `${where}: output 长度 ${rec.output.length} 不是形状元素数 ${n} 的整数倍`);
  }
  const steps = rec.output.length / n;
  backend.createGroup(handle, groupPath);
  backend.writeAttr(handle, groupPath, '__type__', 'NIRNodeData');
  backend.createGroup(handle, `${groupPath}/observables`);
  const shape3 = [1, steps, n];
  writeTimeGridded(backend, handle, `${groupPath}/observables/output`, rec.output, shape3, dt, where);
  if (rec.v) {
    if (rec.v.length !== rec.output.length) {
      throw new SimError('bad-input', `${where}: v 与 output 长度不一致（${rec.v.length} vs ${rec.output.length}）`);
    }
    writeTimeGridded(backend, handle, `${groupPath}/observables/v`, rec.v, shape3, dt, where);
  }
}

/**
 * 递归写图数据。entries 的键是完整限定名；prefix 是当前图层的限定名前缀（根为 ''）。
 * subDocs 是当前图层文档节点的 children（用于识别 NIRGraph 子节点）。
 */
function writeGraphData(backend, handle, groupPath, entries, subDocs, prefix, dt, where) {
  backend.createGroup(handle, groupPath);
  backend.writeAttr(handle, groupPath, '__type__', 'NIRGraphData');
  backend.createGroup(handle, `${groupPath}/nodes`);

  // 本层的 NIRGraph 子节点（相对名 -> { doc, 限定名前缀 }）
  const childGraphs = new Map();
  for (const [name, child] of Object.entries(subDocs || {})) {
    if (child && child.type === 'NIRGraph') {
      childGraphs.set(name, { doc: child, q: prefix ? `${prefix}.${name}` : name });
    }
  }

  // 记录按最深子图前缀分桶；不落入任何子图的记录作为本层直接节点写出
  const direct = {};
  const childBuckets = new Map();
  for (const [key, rec] of Object.entries(entries)) {
    let placed = false;
    for (const [childName, info] of childGraphs.entries()) {
      if (key.startsWith(`${info.q}.`)) {
        if (!childBuckets.has(childName)) childBuckets.set(childName, {});
        childBuckets.get(childName)[key] = rec;
        placed = true;
        break;
      }
    }
    if (!placed) {
      const localName = prefix && key.startsWith(`${prefix}.`) ? key.slice(prefix.length + 1) : key;
      direct[localName] = rec;
    }
  }

  for (const [localName, rec] of Object.entries(direct)) {
    writeNodeData(backend, handle, `${groupPath}/nodes/${localName}`, rec, dt, `${where} > ${localName}`);
  }
  for (const [childName, bucket] of childBuckets.entries()) {
    const info = childGraphs.get(childName);
    writeGraphData(
      backend, handle, `${groupPath}/nodes/${childName}`, bucket,
      info.doc.children || {}, info.q, dt, `${where} > ${childName}`,
    );
  }
}

/**
 * 把 runSimulation 的 records 编码成 NIRData HDF5 字节。
 * backend：现有 HDF5 backend（内部自动补属性读写）。
 * records：{ [限定名]: { shape, output, v? } }。
 * meta = { dt: number, graph?: 文档的 graph 节点（用于按子图层级嵌套写出） }。
 */
export async function encodeNirData(backend, records, { dt, graph } = {}) {
  if (typeof dt !== 'number' || !Number.isFinite(dt) || dt <= 0) {
    throw new SimError('bad-input', `encodeNirData: dt 必须是正的有限数，得到 ${dt}`, { dt });
  }
  if (!records || typeof records !== 'object') {
    throw new SimError('bad-input', 'encodeNirData: records 必须是对象');
  }
  const b = ensureAttrBackend(backend);
  const handle = await b.create(); // backend 接口约定 create/open 都是异步
  try {
    const subDocs = graph && graph.type === 'NIRGraph' ? (graph.children || {}) : {};
    writeGraphData(b, handle, '', records, subDocs, '', dt, 'root');
    return b.finish(handle);
  } catch (e) {
    b.close(handle);
    throw e;
  }
}

// ---------------------------------------------------------------------------
// 解码：NIRData HDF5 字节 -> 同构 JS 对象
// ---------------------------------------------------------------------------

/** 读一个 TimeGriddedData 组（属性 __type__ 与 dt 在组上，data 是数据集） */
function parseTimeGridded(b, handle, path, where) {
  const typ = b.readAttr(handle, path, '__type__');
  if (typ !== 'TimeGriddedData') {
    throw new SimError('bad-input', `${where}: 组属性 __type__ = ${JSON.stringify(typ)}，不是 'TimeGriddedData'`);
  }
  if (b.kind(handle, `${path}/data`) !== 'dataset') {
    throw new SimError('bad-input', `${where}: 缺少 data 数据集`);
  }
  const ds = b.readDataset(handle, `${path}/data`);
  const dt = b.readAttr(handle, path, 'dt');
  if (typeof dt !== 'number' || !Number.isFinite(dt)) {
    throw new SimError('bad-input', `${where}: 组属性 dt 缺失或不是数`);
  }
  return {
    type: 'TimeGriddedData',
    dt,
    shape: [...ds.shape],
    dtype: ds.dtype,
    data: ds.data, // TypedArray（保持原 dtype）
  };
}

/** 读一个节点数据组（NIRNodeData 或 NIRGraphData），递归 */
function parseNodeData(b, handle, path, where) {
  const typ = b.readAttr(handle, path, '__type__');
  if (typ === 'NIRGraphData') {
    const nodesPath = `${path}/nodes`;
    if (b.kind(handle, nodesPath) !== 'group') {
      throw new SimError('bad-input', `${where}: NIRGraphData 缺少 nodes 组`);
    }
    const nodes = {};
    for (const name of b.keys(handle, nodesPath)) {
      nodes[name] = parseNodeData(b, handle, `${nodesPath}/${name}`, `${where} > ${name}`);
    }
    return { type: 'NIRGraphData', nodes };
  }
  if (typ === 'NIRNodeData') {
    const obsPath = `${path}/observables`;
    if (b.kind(handle, obsPath) !== 'group') {
      throw new SimError('bad-input', `${where}: NIRNodeData 缺少 observables 组`);
    }
    const observables = {};
    for (const name of b.keys(handle, obsPath)) {
      const obsGroup = `${obsPath}/${name}`;
      const obsType = b.readAttr(handle, obsGroup, '__type__');
      if (obsType === 'TimeGriddedData') {
        observables[name] = parseTimeGridded(b, handle, obsGroup, `${where} > ${name}`);
      } else if (obsType === 'EventData' || obsType === 'ValuedEventData') {
        // 事件型：原样读回 idx/time(/value) 数据集与属性
        const ev = {
          type: obsType,
          idx: b.readDataset(handle, `${obsGroup}/idx`),
          time: b.readDataset(handle, `${obsGroup}/time`),
          n_neurons: Number(b.readAttr(handle, obsGroup, 'n_neurons')),
          t_max: Number(b.readAttr(handle, obsGroup, 't_max')),
        };
        if (obsType === 'ValuedEventData') {
          ev.value = b.readDataset(handle, `${obsGroup}/value`);
        }
        observables[name] = ev;
      } else {
        throw new SimError('bad-input', `${where} > ${name}: 未知观测量类型 ${JSON.stringify(obsType)}`);
      }
    }
    return { type: 'NIRNodeData', observables };
  }
  throw new SimError('bad-input', `${where}: 组属性 __type__ = ${JSON.stringify(typ)}，不是 NIRNodeData/NIRGraphData`);
}

/**
 * 解析 NIRData 字节为同构 JS 对象：
 * { type: 'NIRGraphData', nodes: { 名: NIRNodeData|NIRGraphData } }
 * 其中 NIRNodeData = { type, observables: { 名: { type:'TimeGriddedData', dt, shape, dtype, data } } }。
 */
export async function parseNirData(backend, bytes) {
  const b = ensureAttrBackend(backend);
  if (!(bytes instanceof Uint8Array)) {
    throw new SimError('bad-input', 'parseNirData: bytes 必须是 Uint8Array');
  }
  const handle = await b.open(bytes);
  try {
    const rootType = b.readAttr(handle, '', '__type__');
    if (rootType !== 'NIRGraphData') {
      throw new SimError('bad-input', `根组属性 __type__ = ${JSON.stringify(rootType)}，不是 'NIRGraphData'（不是 NIRData 文件）`);
    }
    return parseNodeData(b, handle, '', 'root');
  } finally {
    b.close(handle);
  }
}
