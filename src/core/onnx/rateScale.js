/**
 * ANN -> SNN 速率转换（if-rate）辅助：逐层激活尺度估计与 NIR 元数据读取。
 *
 * 1. estimateActivationScales(onnxOrGraph, samples, opts):
 *    对 ONNX 模型做与 convertOnnxToNir 相同的预处理（Constant/Identity 内联、
 *    Add 偏置融合、BN 推理折叠），随后在 samples 上逐层前向执行 ReLU 网络，
 *    记录每个 ReLU 节点的 pre-activation 分布，按指定分位数（默认 0.999）
 *    估计最大激活尺度 λ。返回 { scales, byOnnxName, ordered, quantile, mode, nSamples }，
 *    可直接传给 convertOnnxToNir(graph, { reluMode: 'if-rate', rateScales })。
 *
 * 2. readRateScalesFromNir(doc):
 *    从已读入的 NirDocument（含 writeNir -> readNir 往返后的文档）提取
 *    if-rate 尺度表，无相关元数据时返回 null。
 */

import { OnnxConversionError } from './errors.js';
import { parseOnnxModel } from './proto.js';
import { DEFAULT_CONVERT_OPTS, prepareOnnxGraph } from './convert.js';

function prod(dims) {
  let p = 1;
  for (let i = 0; i < dims.length; i += 1) p *= dims[i];
  return p;
}

function getAttr(node, name, dflt) {
  const a = node.attrs[name];
  return a ? a.value : dflt;
}

function linearQuantile(values, q) {
  const arr = Float64Array.from(values);
  arr.sort();
  if (arr.length === 0) return 0;
  if (arr.length === 1) return arr[0];
  const pos = q * (arr.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return arr[lo];
  const frac = pos - lo;
  return arr[lo] * (1 - frac) + arr[hi] * frac;
}

function runGemmOrMatMul(w, x, constTensors) {
  const W = constTensors[w.inputs[1]];
  if (!W || W.dims.length !== 2) {
    throw new OnnxConversionError('matmul-nonconst-weight', { node: w.name || w.opType },
      `节点 '${w.name || w.opType}' 缺少二维常量权重`);
  }
  const transB = w.opType === 'Gemm' ? getAttr(w, 'transB', 0) : 0;
  const alpha = w.opType === 'Gemm' ? getAttr(w, 'alpha', 1) : 1;
  const beta = w.opType === 'Gemm' ? getAttr(w, 'beta', 1) : 1;
  const [d0, d1] = W.dims;
  const outD = transB === 1 ? d0 : d1;
  const inD = transB === 1 ? d1 : d0;
  const out = new Float32Array(outD);
  for (let o = 0; o < outD; o += 1) {
    let acc = 0;
    if (transB === 1) {
      const row = o * inD;
      for (let k = 0; k < inD; k += 1) acc += W.data[row + k] * x.data[k];
    } else {
      for (let k = 0; k < inD; k += 1) acc += W.data[k * outD + o] * x.data[k];
    }
    acc *= alpha;
    if (w.opType === 'Gemm' && w.inputs[2]) {
      const c = constTensors[w.inputs[2]];
      if (c) acc += beta * c.data[o];
    }
    for (const b of w.biasAdds) acc += b.data[o];
    out[o] = acc;
  }
  return { shape: [outD], data: out };
}

function computeConvPads(autoPad, explicitPads, kernel, ndim) {
  if (autoPad === 'VALID') return Array(ndim * 2).fill(0);
  if (autoPad === 'SAME_UPPER' || autoPad === 'SAME_LOWER') {
    const begin = [];
    const end = [];
    for (let i = 0; i < ndim; i += 1) {
      const total = kernel[i] - 1;
      const b = autoPad === 'SAME_UPPER' ? Math.floor(total / 2) : Math.ceil(total / 2);
      begin.push(b);
      end.push(total - b);
    }
    return [...begin, ...end];
  }
  return explicitPads || Array(ndim * 2).fill(0);
}

function runConv(w, x, constTensors) {
  const W = constTensors[w.inputs[1]];
  if (!W) {
    throw new OnnxConversionError('matmul-nonconst-weight', { node: w.name || w.opType },
      `Conv '${w.name || w.opType}' 缺少常量权重`);
  }
  const B = w.inputs[2] ? constTensors[w.inputs[2]] : null;
  const rank = W.dims.length;
  const ndim = rank - 2;
  const group = getAttr(w, 'group', 1);
  const strides = getAttr(w, 'strides', Array(ndim).fill(1));
  const dilations = getAttr(w, 'dilations', Array(ndim).fill(1));
  const autoPad = getAttr(w, 'auto_pad', 'NOT_SET');
  const pads = computeConvPads(autoPad, getAttr(w, 'pads', null), W.dims.slice(2), ndim);

  if (ndim === 1) {
    const [cout, cinG, k] = W.dims;
    const [, n] = x.shape;
    const [pL, pR] = pads;
    const st = strides[0];
    const dil = dilations[0];
    const lOut = Math.floor((n + pL + pR - dil * (k - 1) - 1) / st) + 1;
    const out = new Float32Array(cout * lOut);
    const cpg = cout / group;
    for (let o = 0; o < cout; o += 1) {
      const g0 = Math.floor(o / cpg) * cinG;
      const bias = B ? B.data[o] : 0;
      for (let ox = 0; ox < lOut; ox += 1) {
        let acc = 0;
        const start = ox * st - pL;
        for (let ci = 0; ci < cinG; ci += 1) {
          const xBase = (g0 + ci) * n;
          const wBase = (o * cinG + ci) * k;
          for (let kk = 0; kk < k; kk += 1) {
            const xx = start + kk * dil;
            if (xx >= 0 && xx < n) acc += W.data[wBase + kk] * x.data[xBase + xx];
          }
        }
        out[o * lOut + ox] = acc + bias;
      }
    }
    return { shape: [cout, lOut], data: out };
  }

  // 2D Conv: x.shape = [C, H, W], W.dims = [Cout, CinG, kH, kW]
  const [cout, cinG, kH, kW] = W.dims;
  const [, h, wd] = x.shape;
  const [pT, pL, pB, pR] = pads;
  const [sH, sW] = strides;
  const [dH, dW] = dilations;
  const hOut = Math.floor((h + pT + pB - dH * (kH - 1) - 1) / sH) + 1;
  const wOut = Math.floor((wd + pL + pR - dW * (kW - 1) - 1) / sW) + 1;
  const out = new Float32Array(cout * hOut * wOut);
  const cpg = cout / group;
  for (let o = 0; o < cout; o += 1) {
    const g0 = Math.floor(o / cpg) * cinG;
    const bias = B ? B.data[o] : 0;
    for (let oy = 0; oy < hOut; oy += 1) {
      const yStart = oy * sH - pT;
      for (let ox = 0; ox < wOut; ox += 1) {
        const xStart = ox * sW - pL;
        let acc = 0;
        for (let ci = 0; ci < cinG; ci += 1) {
          const xBase = (g0 + ci) * h * wd;
          const wBase = (o * cinG + ci) * kH * kW;
          for (let ky = 0; ky < kH; ky += 1) {
            const yy = yStart + ky * dH;
            if (yy < 0 || yy >= h) continue;
            for (let kx = 0; kx < kW; kx += 1) {
              const xx = xStart + kx * dW;
              if (xx < 0 || xx >= wd) continue;
              acc += W.data[wBase + ky * kW + kx] * x.data[xBase + yy * wd + xx];
            }
          }
        }
        out[(o * hOut + oy) * wOut + ox] = acc + bias;
      }
    }
  }
  return { shape: [cout, hOut, wOut], data: out };
}

function runAvgPool2d(w, x) {
  const kernel = getAttr(w, 'kernel_shape', null);
  const strides = getAttr(w, 'strides', [...kernel]);
  const pads = getAttr(w, 'pads', [0, 0, 0, 0]);
  const [c, h, wd] = x.shape;
  const [kH, kW] = kernel;
  const [sH, sW] = strides;
  const [pT, pL, pB, pR] = pads;
  const hOut = Math.floor((h + pT + pB - kH) / sH) + 1;
  const wOut = Math.floor((wd + pL + pR - kW) / sW) + 1;
  const out = new Float32Array(c * hOut * wOut);
  const denom = kH * kW;
  for (let ch = 0; ch < c; ch += 1) {
    const xBase = ch * h * wd;
    const oBase = ch * hOut * wOut;
    for (let oy = 0; oy < hOut; oy += 1) {
      const yStart = oy * sH - pT;
      for (let ox = 0; ox < wOut; ox += 1) {
        const xStart = ox * sW - pL;
        let acc = 0;
        for (let ky = 0; ky < kH; ky += 1) {
          const yy = yStart + ky;
          if (yy < 0 || yy >= h) continue;
          for (let kx = 0; kx < kW; kx += 1) {
            const xx = xStart + kx;
            if (xx < 0 || xx >= wd) continue;
            acc += x.data[xBase + yy * wd + xx];
          }
        }
        out[oBase + oy * wOut + ox] = acc / denom;
      }
    }
  }
  return { shape: [c, hOut, wOut], data: out };
}

function runFlatten(w, x) {
  const axis = getAttr(w, 'axis', 1);
  const startDim = Math.max(axis - 1, 0);
  const prefix = x.shape.slice(0, startDim);
  const tail = prod(x.shape.slice(startDim));
  return { shape: [...prefix, tail], data: x.data };
}

/**
 * 估计 ONNX 模型各 ReLU 层的最大激活尺度 λ（纯 JS，零外部依赖）。
 *
 * @param {object|Uint8Array|ArrayBuffer} onnxOrGraph parseOnnxModel().graph 或原始 ONNX 字节
 * @param {Array<Float32Array|Float64Array|number[]>} samples 单样本输入数组（长度 = 单样本元素数）
 * @param {object} [opts] { quantile=0.999, mode='sample-max'|'element', minScale=1e-6, maxPoolAsAvg=false }
 */
export function estimateActivationScales(onnxOrGraph, samples, opts = {}) {
  const quantile = opts.quantile ?? 0.999;
  const mode = opts.mode ?? 'sample-max';
  const minScale = opts.minScale ?? 1e-6;
  if (typeof quantile !== 'number' || !Number.isFinite(quantile) || quantile <= 0 || quantile > 1) {
    throw new OnnxConversionError('attr-unsupported', { attr: 'quantile', value: quantile },
      `quantile 必须在 (0, 1] 内，得到 ${quantile}`);
  }
  if (mode !== 'sample-max' && mode !== 'element') {
    throw new OnnxConversionError('attr-unsupported', { attr: 'mode', value: mode },
      `mode 只支持 'sample-max' 或 'element'，得到 '${mode}'`);
  }
  if (!Array.isArray(samples) || samples.length === 0) {
    throw new OnnxConversionError('attr-unsupported', { attr: 'samples' },
      'estimateActivationScales 需要非空的 samples 数组');
  }

  let graph = onnxOrGraph;
  if (onnxOrGraph instanceof Uint8Array) {
    graph = parseOnnxModel(onnxOrGraph).graph;
  } else if (onnxOrGraph instanceof ArrayBuffer) {
    graph = parseOnnxModel(new Uint8Array(onnxOrGraph)).graph;
  } else if (onnxOrGraph && onnxOrGraph.graph) {
    graph = onnxOrGraph.graph;
  }

  const options = { ...DEFAULT_CONVERT_OPTS, maxPoolAsAvg: Boolean(opts.maxPoolAsAvg) };
  const { order, workOf, constTensors } = prepareOnnxGraph(graph, options);

  const actInputs = graph.inputs.filter((vi) => !constTensors[vi.name]);
  if (actInputs.length !== 1) {
    throw new OnnxConversionError('unsupported-pattern', { inputs: actInputs.length },
      `estimateActivationScales 目前只支持单输入模型，得到 ${actInputs.length} 个激活输入`);
  }
  const inVi = actInputs[0];
  const rawDims = inVi.shape;
  if (!rawDims || rawDims.some((d) => d == null)) {
    throw new OnnxConversionError('shape-failed', { where: inVi.name },
      `输入 '${inVi.name}' 形状未知，无法前向估计尺度`);
  }
  const inShape = rawDims.length >= 2 ? rawDims.slice(1) : [...rawDims];
  const expectedLen = prod(inShape);

  const reluNodes = [];
  for (const orig of order) {
    const w = workOf.get(orig);
    if (!w.removed && w.opType === 'ReLU') reluNodes.push(w);
  }
  const collected = new Map(reluNodes.map((w) => [w, []]));

  for (let sIdx = 0; sIdx < samples.length; sIdx += 1) {
    const raw = samples[sIdx];
    const xData = raw instanceof Float32Array ? raw : Float32Array.from(raw);
    if (xData.length !== expectedLen) {
      throw new OnnxConversionError('shape-failed', { sample: sIdx, expected: expectedLen, got: xData.length },
        `样本 #${sIdx} 长度 ${xData.length} 与输入形状 [${inShape}]（元素数 ${expectedLen}）不匹配`);
    }
    const vals = new Map();
    vals.set(inVi.name, { shape: inShape, data: xData });

    for (const orig of order) {
      const w = workOf.get(orig);
      if (w.removed) continue;
      const x = vals.get(w.inputs[0]);
      if (!x) {
        throw new OnnxConversionError('bad-proto', { node: w.name || w.opType, tensor: w.inputs[0] },
          `前向时找不到张量 '${w.inputs[0]}'`);
      }
      let y;
      switch (w.opType) {
        case 'Gemm':
        case 'MatMul':
          y = runGemmOrMatMul(w, x, constTensors);
          break;
        case 'Conv':
          y = runConv(w, x, constTensors);
          break;
        case 'AveragePool':
        case 'MaxPool':
          y = runAvgPool2d(w, x);
          break;
        case 'Flatten':
          y = runFlatten(w, x);
          break;
        case 'ReLU': {
          const buf = collected.get(w);
          const out = new Float32Array(x.data.length);
          let sampleMax = 0;
          for (let i = 0; i < x.data.length; i += 1) {
            const v = x.data[i];
            if (mode === 'element') buf.push(v);
            if (v > sampleMax) sampleMax = v;
            out[i] = v > 0 ? v : 0;
          }
          if (mode === 'sample-max') buf.push(sampleMax);
          y = { shape: x.shape, data: out };
          break;
        }
        default:
          throw new OnnxConversionError('unsupported-ops', { ops: [w.opType] },
            `estimateActivationScales 不支持算子 '${w.opType}'`);
      }
      vals.set(w.outputs[0], y);
    }
  }

  const scales = {};
  const byOnnxName = {};
  const ordered = [];
  for (const w of reluNodes) {
    const rawLam = linearQuantile(collected.get(w), quantile);
    const lam = Math.max(rawLam, minScale);
    scales[w.nirName] = lam;
    if (w.name) byOnnxName[w.name] = lam;
    ordered.push({ nirName: w.nirName, onnxName: w.name || '', lambda: lam });
  }
  return { scales, byOnnxName, ordered, quantile, mode, nSamples: samples.length };
}

function readScalarMeta(meta, key) {
  const v = meta && meta[key];
  if (!v || v.data === undefined) return null;
  if (typeof v.data === 'string') return v.data;
  if (v.data.length > 0) return Number(v.data[0]);
  return null;
}

/**
 * 从 NirDocument 的节点与图元数据中读取 if-rate 尺度表（writeNir/readNir 往返可还原）。
 * 文档不含 if-rate 元数据时返回 null。
 */
export function readRateScalesFromNir(doc) {
  if (!doc || !doc.graph) return null;
  const gMeta = doc.graph.metadata || {};
  const mode = readScalarMeta(gMeta, 'rate_conversion');
  const nodes = {};
  const outputScales = {};
  let hasAny = mode === 'if-rate';

  for (const [name, node] of Object.entries(doc.graph.children || {})) {
    const m = node.metadata || {};
    const lam = readScalarMeta(m, 'rate_scale');
    if (node.type === 'IF' && lam !== null) {
      hasAny = true;
      nodes[name] = {
        lambda: lam,
        T: readScalarMeta(m, 'rate_steps') ?? readScalarMeta(gMeta, 'rate_steps'),
        dt: readScalarMeta(m, 'rate_dt') ?? readScalarMeta(gMeta, 'rate_dt') ?? 1.0,
      };
    } else if (node.type === 'Output') {
      outputScales[name] = lam !== null ? lam : 1.0;
    }
  }
  if (!hasAny) return null;
  return {
    mode: mode || 'if-rate',
    T: readScalarMeta(gMeta, 'rate_steps'),
    dt: readScalarMeta(gMeta, 'rate_dt') ?? 1.0,
    nodes,
    outputScales,
  };
}
