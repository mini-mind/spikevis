#!/usr/bin/env node
/**
 * JS 参考引擎批量评估脚本（供 nir_rate_eval.py 调用）：
 * 读 .nir 文件与 float32 样本二进制文件，按每样本 T 步恒定输入（或逐时间步输入）
 * 调用 src/core/sim/engine.js 的 runSimulation，对 Output 节点取 T 步平均（并乘
 * outputScale 若 != 1），写出每样本 logits JSON。
 *
 * 用法：
 *   node server/scripts/eeg/nir_js_eval.mjs <model.nir> <samples.f32> <meta.json> <out.json>
 *
 * meta.json 字段：
 *   { n_samples, sample_len, steps, dt, input_mode: "constant"|"sequence", input_name?, output_name?, output_scale? }
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { readNir } from '../../../src/core/nir/index.js';
import { readRateScalesFromNir } from '../../../src/core/onnx/index.js';
import { runSimulation } from '../../../src/core/sim/engine.js';
import { getBackend } from '../../../test/helpers.mjs';

const [nirPath, binPath, metaPath, outPath] = process.argv.slice(2);
if (!nirPath || !binPath || !metaPath || !outPath) {
  console.error('usage: node nir_js_eval.mjs <model.nir> <samples.f32> <meta.json> <out.json>');
  process.exit(2);
}

const meta = JSON.parse(readFileSync(metaPath, 'utf8'));
const backend = await getBackend();
const doc = await readNir(new Uint8Array(readFileSync(nirPath)), backend);
const rateMeta = readRateScalesFromNir(doc);

const children = doc.graph.children;
const inputName = meta.input_name || Object.keys(children).find((k) => children[k].type === 'Input');
const outputName = meta.output_name || Object.keys(children).find((k) => children[k].type === 'Output');
if (!inputName || !outputName) {
  throw new Error(`无法在 NIR 图中找到 Input/Output 节点（input=${inputName}, output=${outputName}）`);
}

const steps = Number(meta.steps);
const dt = Number(meta.dt);
const nSamples = Number(meta.n_samples);
const sampleLen = Number(meta.sample_len);
const inputMode = meta.input_mode || 'constant';
const outputScale = meta.output_scale != null
  ? Number(meta.output_scale)
  : (rateMeta && rateMeta.outputScales && rateMeta.outputScales[outputName] != null
    ? Number(rateMeta.outputScales[outputName])
    : 1.0);

const rawBuf = readFileSync(binPath);
const allData = new Float32Array(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength / 4);

const logits = [];
const t0 = Date.now();
for (let s = 0; s < nSamples; s += 1) {
  let inp;
  if (inputMode === 'constant') {
    const x = allData.subarray(s * sampleLen, (s + 1) * sampleLen);
    inp = new Float32Array(steps * sampleLen);
    for (let t = 0; t < steps; t += 1) inp.set(x, t * sampleLen);
  } else if (inputMode === 'sequence') {
    // 样本本身已是 [steps, sampleLen] 行主序
    const stride = steps * sampleLen;
    inp = allData.subarray(s * stride, (s + 1) * stride);
  } else {
    throw new Error(`未知 input_mode: ${inputMode}`);
  }
  const res = runSimulation(doc, {
    dt,
    steps,
    inputs: { [inputName]: inp },
    probes: [outputName],
  });
  const outArr = res.records[outputName].output;
  const outDim = outArr.length / steps;
  const mean = new Array(outDim).fill(0);
  for (let t = 0; t < steps; t += 1) {
    const base = t * outDim;
    for (let j = 0; j < outDim; j += 1) mean[j] += outArr[base + j];
  }
  for (let j = 0; j < outDim; j += 1) mean[j] = (mean[j] / steps) * outputScale;
  logits.push(mean);
  if ((s + 1) % 30 === 0 || s + 1 === nSamples) {
    const dtSec = ((Date.now() - t0) / 1000).toFixed(1);
    console.log(`[nir_js_eval] ${s + 1}/${nSamples} done (${dtSec}s)`);
  }
}

writeFileSync(outPath, JSON.stringify({
  nir: nirPath,
  input_name: inputName,
  output_name: outputName,
  steps,
  dt,
  input_mode: inputMode,
  output_scale: outputScale,
  elapsed_s: (Date.now() - t0) / 1000,
  logits,
}));
