#!/usr/bin/env node
/**
 * EEGNet-ReLU ONNX -> NIR 转换脚本（桥 3 交付物）。
 *
 * 用法：
 *   node server/scripts/eeg/onnx_to_nir.mjs <in.onnx> <out.nir>
 *     [--json <info.json>]
 *     [--relu-mode threshold|if-rate]
 *     [--scales <scales.json>]
 *     [--steps 64]
 *     [--dt 1.0]
 *     [--out-scales <scales_out.json>]
 *
 * 做三件事：
 * 1. parseOnnxModel 读 ONNX 字节；把 torch 导出的规范算子名 'Relu' 归一成导入器
 *    白名单的拼写 'ReLU'（只重命名节点 opType，不动权重与图结构）。
 * 2. convertOnnxToNir 转换（默认 threshold/heaviside；--relu-mode if-rate 时
 *    将 ReLU 转成速率形态 IF 节点并按尺度 λ 归一化上游线性/卷积层）。
 * 3. writeNir 写出 .nir（h5wasm 后端），并可选写节点清单 JSON 与尺度表旁文件。
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { parseOnnxModel, convertOnnxToNir } from '../../../src/core/onnx/index.js';
import { getBackend, writeOutputAtomic } from '../../../test/helpers.mjs';
import { writeNir } from '../../../src/core/nir/index.js';

const args = process.argv.slice(2);
const inPath = args[0];
const outPath = args[1];
const flagVal = (flag, dflt = null) => {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : dflt;
};
const jsonPath = flagVal('--json');
const reluMode = flagVal('--relu-mode', 'threshold');
const scalesPath = flagVal('--scales');
const steps = Number(flagVal('--steps', '64'));
const dt = Number(flagVal('--dt', '1.0'));
const outScalesPath = flagVal('--out-scales');

if (!inPath || !outPath) {
  console.error('usage: node onnx_to_nir.mjs <in.onnx> <out.nir> [--json info.json] [--relu-mode threshold|if-rate] [--scales s.json] [--steps 64] [--dt 1.0] [--out-scales out.json]');
  process.exit(2);
}

const bytes = new Uint8Array(readFileSync(inPath));
const { graph } = parseOnnxModel(bytes);

// 规范名归一：torch/ONNX 官方拼写 Relu -> 导入器白名单拼写 ReLU（仅重命名 opType）
const renamed = [];
for (const n of graph.nodes) {
  if (n.opType === 'Relu') {
    n.opType = 'ReLU';
    renamed.push(n.name);
  }
}
if (renamed.length > 0) console.log(`normalized opType Relu -> ReLU: ${renamed.length} node(s)`);

const convOpts = { reluMode };
if (reluMode === 'if-rate') {
  convOpts.rateSteps = steps;
  convOpts.rateDt = dt;
  if (scalesPath) {
    convOpts.rateScales = JSON.parse(readFileSync(scalesPath, 'utf8'));
  }
}
const doc = convertOnnxToNir(graph, convOpts);

const kids = Object.entries(doc.graph.children).map(([name, node]) => ({
  name,
  type: node.type,
  groups: node.fields.groups ? Number(node.fields.groups.data[0]) : undefined,
  weightShape: node.fields.weight ? [...node.fields.weight.shape] : undefined,
}));
const info = {
  onnx: inPath,
  nir: outPath,
  reluMode,
  warnings: doc.warnings,
  rateScales: doc.rateScales || null,
  renamedReluNodes: renamed,
  children: kids,
  edgePairs: doc.graph.edgePairs,
};
console.log('conversion ok, reluMode:', reluMode, 'warnings:', JSON.stringify(doc.warnings));
console.log('children:', kids.map((k) => `${k.name}:${k.type}`).join(', '));

const backend = await getBackend();
const nirBytes = await writeNir(doc, backend);
writeOutputAtomic(outPath, nirBytes);
console.log(`wrote ${outPath} (${nirBytes.length} bytes)`);

if (outScalesPath && doc.rateScales) {
  writeFileSync(outScalesPath, JSON.stringify(doc.rateScales, null, 2));
  console.log(`wrote ${outScalesPath}`);
}
if (jsonPath) {
  writeFileSync(jsonPath, JSON.stringify(info, null, 2));
  console.log(`wrote ${jsonPath}`);
}
