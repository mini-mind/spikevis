/**
 * NIR 编辑线测试（Q1 清理合并）：单元编辑动作 + 端到端编辑对数 + 子图编辑对数。
 * 来源（按节顺序）：edits.test.mjs + e2e_edit.test.mjs + subgraph_edit.test.mjs
 * 改名（同名不同义的顶层辅助，改名后断言语义不变）：subgraph_edit 节 chainDoc -> chainDocSubgraph（与 edits 节的 chainDoc 定义不同）。
 * 去重（与 e2e_edit 节完全相同的顶层声明，保留 e2e_edit 节首份）：subgraph_edit 节的 HERE/ROOT/SRC/OUT_DIR 四行 const。
 * 用例与断言自旧文件逐字保留（含输出产物路径）；import 按模块并集去重。
 */



import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { addNode, connectEdge, createHistory, createNode, disconnectEdge, disconnectWarnings, makeNodeRecord, removeNode, renameNodeChecked, scaleField, suggestNodeName, setFieldIndices, setFieldUniform, setIntArrayField, setScalarField, setSimpleMetadata, setStringField, describeField, readNir, validateDocument, writeNir, changedNamesAt, changedNodeNames, inferTypes } from '../src/core/nir/index.js';
import { applyEditAction } from '../src/io/editorActions.js';
import { assertDocsEqual, makeGraph, makeNode, num, strVal, getBackend, writeOutputAtomic } from './helpers.mjs';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildViewDataAt, clampViewPath } from '../src/io/nirIO.js';


// ═══════════ 来源：edits.test.mjs ═══════════

/**
 * 编辑操作测试:每个操作至少一个正向用例和一个反向用例;
 * 非法输入必须被拒绝,且文档保持不变(与操作前的深拷贝快照逐项相等)。
 */


/** 操作前的深拷贝快照(抓"被拒绝还改了文档"的事故) */
function snapshot(doc) {
  return structuredClone(doc);
}

function chainDoc() {
  // input(4) -> lif(4) -> output(4),外加一个孤立Delay备删
  return {
    version: '1.0.8',
    graph: makeGraph({
      input: makeNode('Input', { shape: num('i64', [1], [4]) }),
      lif: makeNode('LIF', {
        tau: num('f32', [4], [1, 1, 1, 1]),
        r: num('f32', [4], [1, 1, 1, 1]),
        v_leak: num('f32', [4], [0, 0, 0, 0]),
        v_threshold: num('f32', [4], [1, 1, 1, 1]),
        v_reset: num('f32', [4], [0, 0, 0, 0]),
      }),
      delay: makeNode('Delay', { delay: num('f32', [4], [0, 0, 0, 0]) }),
      output: makeNode('Output', { shape: num('i64', [1], [4]) }),
    }, [['input', 'lif'], ['lif', 'output']]),
  };
}

function expectRejected(fn, doc, re) {
  const snap = snapshot(doc);
  assert.throws(fn, re, '非法输入应当抛错');
  assertDocsEqual(doc, snap, '被拒绝的操作不得改动文档');
}

describe('新建节点 createNode', () => {
  it('正向:按缺省值建 LIF,名字自动建议', () => {
    const doc = chainDoc();
    const next = createNode(doc, { type: 'LIF', shape: [8] });
    assert.equal(next.graph.children.lif_1.type, 'LIF');
    const f = next.graph.children.lif_1.fields;
    assert.equal(f.tau.dtype, 'f32');
    assert.deepEqual(f.tau.shape, [8], '形状必须是一维 [8]');
    assert.equal(f.tau.data.length, 8);
    assert.deepEqual(Array.from(f.v_reset.data), [0, 0, 0, 0, 0, 0, 0, 0]);
    assert.ok(next.graph.edgePairs.every(([a, b]) => a !== 'lif_1' && b !== 'lif_1'), '新节点不连边');
  });

  it('正向:Linear 按输入输出维度建权重', () => {
    const doc = chainDoc();
    const next = createNode(doc, { type: 'Linear', inSize: 4, outSize: 2, name: 'proj' });
    assert.deepEqual(next.graph.children.proj.fields.weight.shape, [2, 4]);
  });

  it('反向:重名拒绝;非法名字拒绝;未知类型拒绝', () => {
    const doc = chainDoc();
    expectRejected(() => createNode(doc, { type: 'LIF', shape: [4], name: 'lif' }), doc, /already exists/);
    expectRejected(() => createNode(doc, { type: 'LIF', shape: [4], name: 'a/b' }), doc, /must not contain/);
    expectRejected(() => createNode(doc, { type: 'NIRGraph', name: 'x' }), doc, /unknown node type|unsupported node type/);
    expectRejected(() => createNode(doc, { type: 'LIF', shape: [] }), doc, /channel count/);
  });

  it('suggestNodeName 避开占用名', () => {
    const doc = chainDoc();
    assert.equal(suggestNodeName(doc, [], 'Input'), 'input_1', "'input' 已被占用");
    assert.equal(suggestNodeName(doc, [], 'LIF'), 'lif_1', "'lif' 已被占用");
    assert.equal(suggestNodeName(doc, [], 'Conv1d'), 'conv1d', '未占用的类型名直接用');
  });
});

describe('删除节点 removeNode', () => {
  it('正向:删节点同步删相连边', () => {
    const doc = chainDoc();
    const next = removeNode(doc, 'lif');
    assert.ok(!next.graph.children.lif);
    assert.deepEqual(next.graph.edgePairs, []);
    assert.ok(next.graph.children.input && next.graph.children.output, '其余节点保留');
  });

  it('反向:删不存在的节点拒绝且文档不变', () => {
    const doc = chainDoc();
    expectRejected(() => removeNode(doc, 'ghost'), doc, /not found/);
  });

  it('disconnectWarnings:删链中节点给全量预警,删孤立节点无预警', () => {
    const doc = chainDoc();
    const warns = disconnectWarnings(doc, [], 'lif');
    // 删 lif 后 input 到不了 output:input 与 output 都进预警
    assert.deepEqual(warns.sort(), [
      "节点 'input' 删除后将无法到达任何 Output",
      "节点 'output' 删除后将无法从任何 Input 到达",
    ]);
    assert.deepEqual(disconnectWarnings(doc, [], 'delay'), [], '孤立节点删除无预警');
    // 删除前图就没有 Input 时,不报老问题
    const broken = removeNode(chainDoc(), 'input');
    assert.deepEqual(disconnectWarnings(broken, [], 'lif'), []);
  });
});

describe('连线 connectEdge / 断线 disconnectEdge', () => {
  it('正向:加一条边', () => {
    const doc = chainDoc();
    const next = connectEdge(doc, [], 'input', 'delay');
    assert.deepEqual(next.graph.edgePairs, [['input', 'lif'], ['lif', 'output'], ['input', 'delay']]);
  });

  it('反向:自环、重复边、指向 Input、从 Output 出发、端点不存在,全部拒绝', () => {
    const doc = chainDoc();
    expectRejected(() => connectEdge(doc, [], 'lif', 'lif'), doc, /self-loop/);
    expectRejected(() => connectEdge(doc, [], 'input', 'lif'), doc, /duplicate edge/);
    expectRejected(() => connectEdge(doc, [], 'lif', 'input'), doc, /must not point at Input/);
    expectRejected(() => connectEdge(doc, [], 'output', 'lif'), doc, /must not leave Output/);
    expectRejected(() => connectEdge(doc, [], 'ghost', 'lif'), doc, /does not exist/);
  });

  it('环:造环的边被接受(官方库实测接受带环图)', () => {
    // input -> delay -> lif 加上 lif -> delay,构成 delay 与 lif 之间的真环
    const doc = chainDoc();
    const d3 = connectEdge(doc, [], 'input', 'delay');
    const d4 = connectEdge(d3, [], 'delay', 'lif');
    const d5 = connectEdge(d4, [], 'lif', 'delay');
    const pairs = d5.graph.edgePairs;
    assert.ok(pairs.some(([a, b]) => a === 'delay' && b === 'lif'));
    assert.ok(pairs.some(([a, b]) => a === 'lif' && b === 'delay'));
  });

  it('反向:断不存在的边拒绝', () => {
    const doc = chainDoc();
    expectRejected(() => disconnectEdge(doc, [], 'input', 'output'), doc, /does not exist/);
    const next = disconnectEdge(doc, [], 'input', 'lif');
    assert.deepEqual(next.graph.edgePairs, [['lif', 'output']]);
  });
});

describe('重命名 renameNodeChecked', () => {
  it('正向:重命名同步边', () => {
    const doc = chainDoc();
    const next = renameNodeChecked(doc, [], 'lif', 'neuron_a');
    assert.ok(next.graph.children.neuron_a);
    assert.ok(!next.graph.children.lif);
    assert.deepEqual(next.graph.edgePairs, [['input', 'neuron_a'], ['neuron_a', 'output']]);
  });

  it('反向:重名、空名、带斜杠的名字拒绝', () => {
    const doc = chainDoc();
    expectRejected(() => renameNodeChecked(doc, [], 'lif', 'input'), doc, /already exists/);
    expectRejected(() => renameNodeChecked(doc, [], 'lif', '  '), doc, /non-empty/);
    expectRejected(() => renameNodeChecked(doc, [], 'lif', 'a/b'), doc, /must not contain/);
  });
});

describe('参数编辑', () => {
  it('setScalarField 正向:标量赋值,缺省字段按类型建 i64', () => {
    const doc = chainDoc();
    const d2 = addNode(doc, 'conv', makeNode('Conv1d', {
      weight: num('f32', [4, 4, 3], new Float32Array(48)),
      stride: num('i64', [], [1]),
      padding: strVal('valid'),
      dilation: num('i64', [], [1]),
      groups: num('i64', [], [1]),
      bias: num('f32', [4], [0, 0, 0, 0]),
    }), []);
    const next = setScalarField(d2, ['conv'], 'stride', 3);
    assert.deepEqual(next.graph.children.conv.fields.stride.data, new BigInt64Array([3n]));
    assert.equal(next.graph.children.conv.fields.stride.dtype, 'i64');
    // 缺省字段:Conv1d 没有 input_shape,kind 是 shape -> i64
    const d4 = setScalarField(next, ['conv'], 'input_shape', 10);
    assert.equal(d4.graph.children.conv.fields.input_shape.dtype, 'i64');
  });

  it('setScalarField 反向:NaN 与非整数(i64)拒绝', () => {
    const doc = chainDoc();
    expectRejected(() => setScalarField(doc, ['lif'], 'tau', NaN), doc, /finite/);
    expectRejected(() => setIntArrayField(doc, ['input'], 'shape', [1.5]), doc, /integer/);
    expectRejected(() => setStringField(doc, ['lif'], 'v_threshold', 'oops'), doc, /is numeric/);
  });

  it('setIntArrayField 正向:整数元组(如 stride 数组、Input 形状)', () => {
    const doc = chainDoc();
    const next = setIntArrayField(doc, ['input'], 'shape', [2, 8, 8]);
    assert.deepEqual(next.graph.children.input.fields.shape.data, new BigInt64Array([2n, 8n, 8n]));
    assert.deepEqual(next.graph.children.input.fields.shape.shape, [3]);
  });

  it('setFieldUniform 正向:数组整体设同值,保持形状与 dtype', () => {
    const doc = chainDoc();
    const next = setFieldUniform(doc, ['lif'], 'v_threshold', 0.25);
    const v = next.graph.children.lif.fields.v_threshold;
    assert.deepEqual(Array.from(v.data), [0.25, 0.25, 0.25, 0.25]);
    assert.equal(v.dtype, 'f32');
    assert.deepEqual(v.shape, [4]);
  });

  it('setFieldUniform 反向:缺字段拒绝', () => {
    const doc = chainDoc();
    expectRejected(() => setFieldUniform(doc, ['lif'], 'ghost_field', 1), doc, /does not exist/);
  });

  it('scaleField 正向:逐元素缩放;反向:整型数组拒绝', () => {
    const doc = chainDoc();
    const next = scaleField(doc, ['lif'], 'tau', 10);
    assert.deepEqual(Array.from(next.graph.children.lif.fields.tau.data), [10, 10, 10, 10]);
    expectRejected(() => scaleField(doc, ['input'], 'shape', 2), doc, /integer array .* cannot be scaled/);
    expectRejected(() => scaleField(doc, ['lif'], 'tau', Infinity), doc, /finite/);
  });

  it('setFieldIndices 正向:只改指定下标;反向:越界拒绝', () => {
    const doc = chainDoc();
    const next = setFieldIndices(doc, ['lif'], 'v_threshold', [{ index: 1, value: 5 }, { index: 3, value: 7 }]);
    assert.deepEqual(Array.from(next.graph.children.lif.fields.v_threshold.data), [1, 5, 1, 7]);
    expectRejected(
      () => setFieldIndices(doc, ['lif'], 'v_threshold', [{ index: 4, value: 1 }]),
      doc, /out of range/,
    );
    expectRejected(() => setFieldIndices(doc, ['lif'], 'v_threshold', []), doc, /at least one/);
  });

  it('describeField 给形状与统计量(大数组入口)', () => {
    const doc = chainDoc();
    const s = describeField(doc, ['lif'], 'tau');
    assert.deepEqual(s.shape, [4]);
    assert.equal(s.count, 4);
    assert.equal(s.min, 1);
    assert.equal(s.max, 1);
    assert.equal(s.mean, 1);
    expectRejected(() => describeField(doc, ['lif'], 'ghost'), doc, /does not exist/);
  });

  it('setSimpleMetadata 正反向与历史栈标签', () => {
    const doc = chainDoc();
    const next = setSimpleMetadata(doc, ['lif'], 'note', '手术备注');
    assert.equal(next.graph.children.lif.metadata.note.data, '手术备注');
    const removed = setSimpleMetadata(next, ['lif'], 'note', null);
    assert.ok(!removed.graph.children.lif.metadata.note);
    expectRejected(() => setSimpleMetadata(doc, ['lif'], '', 'x'), doc, /non-empty/);
  });
});

describe('编辑动作分发 applyEditAction', () => {
  it('删除带预警的节点:未确认不应用,确认后应用', () => {
    const doc = chainDoc();
    const paused = applyEditAction(doc, { kind: 'removeNode', name: 'lif' });
    assert.equal(paused.applied, false);
    assert.ok(paused.warnings.length > 0);
    assertDocsEqual(doc, paused.doc, '未确认时文档不变');
    const done = applyEditAction(doc, { kind: 'removeNode', name: 'lif', confirmed: true });
    assert.equal(done.applied, true);
    assert.equal(done.label, '删除节点 lif');
    assert.ok(!done.doc.graph.children.lif);
  });

  it('无预警的删除直接应用', () => {
    const doc = chainDoc();
    const done = applyEditAction(doc, { kind: 'removeNode', name: 'delay' });
    assert.equal(done.applied, true);
    assert.deepEqual(done.warnings, []);
  });

  it('未知动作拒绝', () => {
    const doc = chainDoc();
    assert.throws(() => applyEditAction(doc, { kind: 'explode' }), /unknown action kind/);
  });
});

describe('撤销重做(带操作名)', () => {
  it('编辑序列 undo/redo 逐位回到原文档(引用相等)', () => {
    const doc = chainDoc();
    const h = createHistory(doc);
    h.commit(setFieldUniform(h.current, ['lif'], 'tau', 2), '改 tau');
    h.commit(applyEditAction(h.current, { kind: 'connect', src: 'input', dst: 'delay' }).doc, '连线 input → delay');
    h.commit(renameNodeChecked(h.current, [], 'lif', 'neuron_a'), '重命名 lif → neuron_a');
    assert.equal(h.lastLabel(), '重命名 lif → neuron_a');

    const back1 = h.undo();
    assert.ok(back1.graph.children.lif, '撤销重命名后名字回到 lif');
    assert.equal(h.lastLabel(), '连线 input → delay');
    assert.equal(h.nextRedoLabel(), '重命名 lif → neuron_a');

    const back2 = h.undo();
    assert.deepEqual(back2.graph.edgePairs, [['input', 'lif'], ['lif', 'output']]);
    assert.equal(h.lastLabel(), '改 tau');

    const back3 = h.undo();
    assert.equal(back3, doc, 'undo 到头应回到初始文档(同一引用)');

    const fwd1 = h.redo();
    assert.equal(fwd1, back2, 'redo 恢复的文档与 undo 前逐位相同(同一引用)');
    const fwd2 = h.redo();
    const fwd3 = h.redo();
    assert.equal(h.canRedo(), false);
    assert.ok(fwd3.graph.children.neuron_a);
    assert.deepEqual(fwd3.graph.edgePairs.at(-1), ['input', 'delay']);
  });

  it('提交后重做栈被清空', () => {
    const doc = chainDoc();
    const h = createHistory(doc);
    h.commit(setFieldUniform(h.current, ['lif'], 'tau', 2), '改 tau');
    h.undo();
    assert.equal(h.nextRedoLabel(), '改 tau');
    h.commit(setFieldUniform(h.current, ['lif'], 'r', 3), '改 r');
    assert.equal(h.nextRedoLabel(), '');
  });
});

// ═══════════ 来源：e2e_edit.test.mjs ═══════════

/**
 * 端到端编辑测试:对 test/complex_nir_test_model.nir 做一组真实编辑
 * (删一个节点、新建一个节点并连线、改一个参数、重命名),
 * 把结果写到 test/output/editor_edited.nir;
 * 同时写一份"漏做参数修改"的阴性对照文件 editor_edited_negative.nir。
 *
 * 之后由 test/run_e2e_check.py 用官方库生成参考文件并比对(内容相等 +
 * 阴性对照必须报出差异)。编辑序列与 test/reference_edit.py 逐条对应。
 */


const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.dirname(HERE);
const SRC = path.join(ROOT, 'test', 'complex_nir_test_model.nir');
const OUT_DIR = path.join(ROOT, 'test', 'output');

/**
 * 编辑序列(与 test/reference_edit.py 逐条对应):
 * 1. 删 delay1(自动删相连边);
 * 2. 新建 lif2(LIF,256 通道)并连 threshold1 -> lif2 -> lif1;
 * 3. threshold1 的 threshold 整体设 0.75;
 * 4. 重命名 if1 -> if_gate(边同步)。
 * skipParam 为 true 时漏做第 3 步(阴性对照用)。
 */
async function runEdits(skipParam = false) {
  const backend = await getBackend();
  const doc = await readNir(fs.readFileSync(SRC), backend);
  const history = createHistory(doc);

  const steps = [
    { action: { kind: 'removeNode', name: 'delay1', confirmed: true }, label: '删除节点 delay1' },
    { action: { kind: 'addNode', type: 'LIF', name: 'lif2', shape: [256] }, label: '新建节点 lif2' },
    { action: { kind: 'connect', src: 'threshold1', dst: 'lif2' }, label: '连线 threshold1 → lif2' },
    { action: { kind: 'connect', src: 'lif2', dst: 'lif1' }, label: '连线 lif2 → lif1' },
    ...(skipParam ? [] : [{ action: { kind: 'setUniform', path: ['threshold1'], field: 'threshold', value: 0.75 }, label: '修改 threshold1 的 threshold' }]),
    { action: { kind: 'rename', oldName: 'if1', newName: 'if_gate' }, label: '重命名 if1 → if_gate' },
  ];
  for (const step of steps) {
    const { doc: next, label, warnings } = applyEditAction(history.current, step.action);
    assert.deepEqual(warnings, [], '本序列的编辑不应触发连通性预警');
    history.commit(next, label);
  }
  return { history, initialDoc: doc };
}

describe('端到端编辑(complex 模型)', () => {
  it('编辑后通过校验,写出与官方参考同内容的文件', async () => {
    const { history, initialDoc } = await runEdits(false);
    const final = history.current;

    // 校验闸门:编辑结果必须是干净文档
    const v = validateDocument(final);
    assert.equal(v.ok, true, `编辑结果应通过校验: ${JSON.stringify(v.issues)}`);
    // 关键读数:12 节点 11 边,改名后 delay1 没了、lif2 存在
    assert.equal(Object.keys(final.graph.children).length, 12);
    assert.equal(final.graph.edgePairs.length, 11);
    assert.ok(final.graph.children.lif2 && !final.graph.children.delay1 && !final.graph.children.if1);
    // threshold1 已整体改 0.75
    assert.deepEqual(Array.from(final.graph.children.threshold1.fields.threshold.data), Array(256).fill(0.75));

    // 撤销到底应回到初始文档(引用相等,证明历史栈无损)
    let back = history.current;
    let guard = 0;
    while (history.canUndo() && guard < 20) {
      back = history.undo();
      guard += 1;
    }
    assert.equal(back, initialDoc, 'undo 到底应回到初始文档(同一引用)');
    let fwd = back;
    guard = 0;
    while (history.canRedo() && guard < 20) {
      fwd = history.redo();
      guard += 1;
    }
    assert.equal(fwd, final, 'redo 到底应回到编辑后的文档(同一引用)');

    // 写出 .nir
    fs.mkdirSync(OUT_DIR, { recursive: true });
    const backend = await getBackend();
    const bytes = await writeNir(final, backend);
    writeOutputAtomic(path.join(OUT_DIR, 'editor_edited.nir'), bytes);
  });

  it('阴性对照:漏做参数修改,写出用于"必须报差异"的文件', async () => {
    const { history } = await runEdits(true);
    const final = history.current;
    const v = validateDocument(final);
    assert.equal(v.ok, true, '阴性对照文件本身仍应是干净文档');
    fs.mkdirSync(OUT_DIR, { recursive: true });
    const backend = await getBackend();
    const bytes = await writeNir(final, backend);
    writeOutputAtomic(path.join(OUT_DIR, 'editor_edited_negative.nir'), bytes);
  });
});

// ═══════════ 来源：subgraph_edit.test.mjs ═══════════

/**
 * 进入子图编辑测试(进子图轮新增):
 * - 成组 -> 进子图改内部(改参数/改名/加节点/连线/断线/删节点)-> 校验通过 -> 写出;
 *   由 test/run_subgraph_checks.py 用官方库做同样的编辑并比对内容相等;
 * - 阴性对照:故意漏做子图内部的一处参数修改,对账脚本必须报出差异;
 * - 撤销/重做跨进子图编辑连续可用(undo 到底回初始文档,同一引用);
 * - 子图端口保护:内部 Input/Output 端口删除被拒绝(人话原因);剪枝传播
 *   改到端口 shape 被拒绝;根层 Input/Output 删除不受影响;
 * - 两层嵌套:组中组,在第二层改参数、第一层改名,导出官方读回比对相等;
 * - 多端口子图:导出闸门拦截(官方库实测读不回),本测试同时写出该文件供
 *   test/run_subgraph_checks.py 用官方库验证"默认读回必失败";
 * - 视图层:buildViewDataAt 按层建视图、类型按全路径键;clampViewPath 夹失效路径;
 *   changedNamesAt 取局部脏名字;changedNodeNames 在根层把内部变过的组标脏。
 *
 * 编辑序列与 test/reference_subgraph_edit.py 逐条对应。
 */



/** input(8) -> linear(4x8) -> scale(4) -> output(4),全空 metadata */
function chainDocSubgraph() {
  return {
    version: '1.0.8',
    graph: makeGraph({
      input: makeNode('Input', { shape: num('i64', [1], [8]) }),
      linear: makeNode('Linear', { weight: num('f32', [4, 8], Array.from({ length: 32 }, (_, i) => i + 1)) }),
      scale: makeNode('Scale', { scale: num('f32', [4], [1, 2, 3, 4]) }),
      output: makeNode('Output', { shape: num('i64', [1], [4]) }),
    }, [['input', 'linear'], ['linear', 'scale'], ['scale', 'output']]),
  };
}

async function loadComplex() {
  const backend = await getBackend();
  return readNir(fs.readFileSync(SRC), backend);
}

async function writeOut(doc, name) {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const backend = await getBackend();
  const bytes = await writeNir(doc, backend);
  writeOutputAtomic(path.join(OUT_DIR, name), bytes);
  return bytes;
}

/**
 * complex 模型进子图编辑序列(与 reference_subgraph_edit.py 的 complex 部分对应):
 * 1. 顶层成组 threshold1+delay1 -> block(单入单出,端口 shape [256]);
 * 2. 进 block:setUniform threshold1.threshold = 0.75;
 * 3. 进 block:重命名 delay1 -> delay_gate;
 * 4. 进 block:新建 Delay 节点 delay_new(256 通道);
 * 5. 进 block:连 threshold1->delay_new、delay_new->delay_gate、delay_new->output(端口);
 * 6. 进 block:断开 delay_new->delay_gate;删 delay_gateway…… 即删 delay_gate(链保持完好)。
 * skipParam 为 true 时漏做第 2 步(阴性对照用)。
 */
async function runComplexSubgraphEdits(skipParam = false) {
  const doc = await loadComplex();
  const history = createHistory(doc);
  const steps = [
    { action: { kind: 'group', path: [], names: ['threshold1', 'delay1'], name: 'block' }, label: '编成一组 block' },
    ...(skipParam ? [] : [{ action: { kind: 'setUniform', path: ['block', 'threshold1'], field: 'threshold', value: 0.75 }, label: '修改 block 里 threshold1 的 threshold' }]),
    { action: { kind: 'rename', path: ['block'], oldName: 'delay1', newName: 'delay_gate' }, label: '重命名 block 里的 delay1 → delay_gate' },
    { action: { kind: 'addNode', path: ['block'], type: 'Delay', name: 'delay_new', shape: [256] }, label: '在 block 里新建节点 delay_new' },
    { action: { kind: 'connect', path: ['block'], src: 'threshold1', dst: 'delay_new' }, label: '连线 threshold1 → delay_new' },
    { action: { kind: 'connect', path: ['block'], src: 'delay_new', dst: 'delay_gate' }, label: '连线 delay_new → delay_gate' },
    { action: { kind: 'connect', path: ['block'], src: 'delay_new', dst: 'output' }, label: '连线 delay_new → output' },
    { action: { kind: 'disconnect', path: ['block'], src: 'delay_new', dst: 'delay_gate' }, label: '断开 delay_new → delay_gate' },
    { action: { kind: 'removeNode', path: ['block'], name: 'delay_gate', confirmed: true }, label: '删除节点 delay_gate' },
  ];
  for (const step of steps) {
    const { doc: next, label, warnings } = applyEditAction(history.current, step.action);
    assert.deepEqual(warnings, [], '本序列的编辑不应触发连通性预警');
    history.commit(next, label);
  }
  return { history, initialDoc: doc, finalDoc: history.current };
}

describe('进子图编辑(complex 模型,端到端导出)', () => {
  it('成组后进子图做参数/改名/增删/连线,校验通过并写出', async () => {
    const { history, initialDoc, finalDoc } = await runComplexSubgraphEdits(false);

    // 校验闸门:编辑结果必须是干净文档
    const v = validateDocument(finalDoc);
    assert.equal(v.ok, true, `编辑结果应通过校验: ${JSON.stringify(v.issues)}`);

    // 顶层读数:11 个节点(12-2+1)、10 条边;block 是子图
    assert.equal(Object.keys(finalDoc.graph.children).length, 11);
    assert.equal(finalDoc.graph.edgePairs.length, 10);
    const block = finalDoc.graph.children.block;
    assert.equal(block.type, 'NIRGraph');
    // 子图内部读数:threshold1(已改名留下)、delay_new 在;delay_gate 已删;
    // 内部链 input -> threshold1 -> delay_new -> output(端口)
    assert.deepEqual(Object.keys(block.children).sort(), ['delay_new', 'input', 'output', 'threshold1']);
    assert.deepEqual(
      block.edgePairs.map(([a, b]) => `${a}->${b}`),
      ['input->threshold1', 'threshold1->delay_new', 'delay_new->output'],
    );
    // 子图内部参数已改:threshold1.threshold 全部 0.75
    assert.deepEqual(Array.from(block.children.threshold1.fields.threshold.data), Array(256).fill(0.75));
    // 端口 shape 未被内部编辑动过(接口保持一致)
    assert.deepEqual(Array.from(block.children.input.fields.shape.data), [256n]);
    assert.deepEqual(Array.from(block.children.output.fields.shape.data), [256n]);

    // addNode 的 path 必须真的透传:delay_new 只能在 block 里,不能漏到根图
    assert.ok(!finalDoc.graph.children.delay_new, '子图内部新建的节点不得漏到根图');

    // 撤销到底应回到初始文档(引用相等),重做到底回到最终文档
    let back = history.current;
    let guard = 0;
    while (history.canUndo() && guard < 30) {
      back = history.undo();
      guard += 1;
    }
    assert.equal(back, initialDoc, 'undo 到底应回到初始文档(同一引用)');
    let fwd = back;
    guard = 0;
    while (history.canRedo() && guard < 30) {
      fwd = history.redo();
      guard += 1;
    }
    assert.equal(fwd, finalDoc, 'redo 到底应回到编辑后的文档(同一引用)');

    await writeOut(finalDoc, 'subgraph_edited.nir');
  });

  it('阴性对照:漏做子图内部的参数修改,写出用于"必须报差异"的文件', async () => {
    const { finalDoc } = await runComplexSubgraphEdits(true);
    const v = validateDocument(finalDoc);
    assert.equal(v.ok, true, '阴性对照文件本身仍应是干净文档');
    await writeOut(finalDoc, 'subgraph_edited_negative.nir');
  });
});

describe('两层嵌套(chain 合成模型,端到端导出)', () => {
  /**
   * 与 reference_subgraph_edit.py 的 nested 部分对应:
   * 1. linear+scale 成组 block;
   * 2. 根层加 LI 节点 li(4 通道),改接 block->li->output;
   * 3. block+li 再成组 outer(两层嵌套);
   * 4. 进第二层 ['outer','block']:linear.weight 整体 ×2;
   * 5. 在第一层 ['outer']:重命名 li -> li_gate。
   * skipScale 为 true 时漏做第 4 步(阴性对照用)。
   */
  async function runNestedEdits(skipScale = false) {
    let doc = chainDocSubgraph();
    const history = createHistory(doc);
    const steps = [
      { action: { kind: 'group', path: [], names: ['linear', 'scale'], name: 'block' } },
      { action: { kind: 'addNode', path: [], type: 'LI', name: 'li', shape: [4] } },
      { action: { kind: 'connect', path: [], src: 'block', dst: 'li' } },
      { action: { kind: 'disconnect', path: [], src: 'block', dst: 'output' } },
      { action: { kind: 'connect', path: [], src: 'li', dst: 'output' } },
      { action: { kind: 'group', path: [], names: ['block', 'li'], name: 'outer' } },
      ...(skipScale ? [] : [{ action: { kind: 'scaleField', path: ['outer', 'block', 'linear'], field: 'weight', factor: 2 } }]),
      { action: { kind: 'rename', path: ['outer'], oldName: 'li', newName: 'li_gate' } },
    ];
    for (const step of steps) {
      const { doc: next, warnings } = applyEditAction(history.current, step.action);
      assert.deepEqual(warnings, [], '嵌套序列不应触发连通性预警');
      history.commit(next, step.label || step.action.kind);
    }
    return { history, initialDoc: doc, finalDoc: history.current };
  }

  it('组中组:第二层改参数、第一层改名,校验通过并写出', async () => {
    const { finalDoc } = await runNestedEdits(false);
    const v = validateDocument(finalDoc);
    assert.equal(v.ok, true, `嵌套编辑应通过校验: ${JSON.stringify(v.issues)}`);

    // 根层:input -> outer -> output
    assert.deepEqual(Object.keys(finalDoc.graph.children).sort(), ['input', 'outer', 'output']);
    const outer = finalDoc.graph.children.outer;
    assert.equal(outer.type, 'NIRGraph');
    assert.deepEqual(Object.keys(outer.children).sort(), ['block', 'input', 'li_gate', 'output']);
    // 第二层:weight 已 ×2
    const w = outer.children.block.children.linear.fields.weight;
    assert.deepEqual(Array.from(w.data), Array.from({ length: 32 }, (_, i) => (i + 1) * 2));
    // 端口一致:outer 的输入端口 [8]、输出端口 [4]
    assert.deepEqual(Array.from(outer.children.input.fields.shape.data), [8n]);
    assert.deepEqual(Array.from(outer.children.output.fields.shape.data), [4n]);
    await writeOut(finalDoc, 'nested_edited.nir');
  });

  it('阴性对照:漏做第二层参数修改,写出用于"必须报差异"的文件', async () => {
    const { finalDoc } = await runNestedEdits(true);
    const v = validateDocument(finalDoc);
    assert.equal(v.ok, true);
    await writeOut(finalDoc, 'nested_edited_negative.nir');
  });
});

describe('子图端口保护', () => {
  it('删除子图内部 Input/Output 端口被拒绝,原因可读;根层删除不受影响', async () => {
    const doc = await loadComplex();
    const grouped = applyEditAction(doc, { kind: 'group', path: [], names: ['threshold1', 'delay1'], name: 'block' }).doc;
    assert.throws(
      () => applyEditAction(grouped, { kind: 'removeNode', path: ['block'], name: 'input', confirmed: true }),
      /端口|接口/,
      '删子图内部 Input 端口应被人话拒绝',
    );
    assert.throws(
      () => applyEditAction(grouped, { kind: 'removeNode', path: ['block'], name: 'output', confirmed: true }),
      /端口|接口/,
      '删子图内部 Output 端口应被人话拒绝',
    );
    // 根层 Input 删除仍允许(带连通性预警的确认流程)
    const removed = applyEditAction(doc, { kind: 'removeNode', path: [], name: 'input', confirmed: true });
    assert.equal(removed.applied, true);
  });

  it('子图内部剪枝传播改到端口 shape 被拒绝;不碰端口的剪枝可用', () => {
    // 链式组:input->linear->scale->output(端口),任何方向的剪枝都会传到端口
    const grouped = applyEditAction(chainDocSubgraph(), { kind: 'group', path: [], names: ['linear', 'scale'], name: 'block' }).doc;
    assert.throws(
      () => applyEditAction(grouped, { kind: 'pruneChannels', path: ['block', 'linear'], axis: 'out', keep: [0, 1] }),
      /端口/,
      '剪到子图端口的剪枝应被拒绝',
    );
    // 带侧枝的子图:input->a->output(端口),另有 b->c 死胡同;剪 b 不碰端口
    const branched = {
      version: '1.0.8',
      graph: makeGraph({
        input: makeNode('Input', { shape: num('i64', [1], [8]) }),
        blk: makeGraph({
          input: makeNode('Input', { shape: num('i64', [1], [8]) }),
          a: makeNode('Scale', { scale: num('f32', [8], Array(8).fill(1)) }),
          output: makeNode('Output', { shape: num('i64', [1], [8]) }),
          b: makeNode('Scale', { scale: num('f32', [4], [1, 2, 3, 4]) }),
          c: makeNode('Scale', { scale: num('f32', [4], [1, 2, 3, 4]) }),
        }, [['input', 'a'], ['a', 'output'], ['b', 'c']]),
        output: makeNode('Output', { shape: num('i64', [1], [8]) }),
      }, [['input', 'blk'], ['blk', 'output']]),
    };
    const pruned = applyEditAction(branched, { kind: 'pruneChannels', path: ['blk', 'b'], axis: 'out', keep: [0, 1] });
    assert.equal(pruned.applied, true, '不碰端口的子图内部剪枝应可用');
    assert.deepEqual(Array.from(pruned.doc.graph.children.blk.children.b.fields.scale.data), [1, 2]);
  });
});

describe('多端口子图的导出闸门', () => {
  it('两个内部 Output 的子图校验失败;写出的文件官方库默认读回必失败(文件供对账脚本核验)', async () => {
    // a(4)->m1(4)->out1;b(8)->m2(8)->out2;m1、m2 成组后组内各有自己的 output 端口
    const doc = {
      version: '1.0.8',
      graph: makeGraph({
        a: makeNode('Scale', { scale: num('f32', [4], [1, 1, 1, 1]) }),
        b: makeNode('Scale', { scale: num('f32', [8], Array(8).fill(1)) }),
        m1: makeNode('Scale', { scale: num('f32', [4], [1, 1, 1, 1]) }),
        m2: makeNode('Scale', { scale: num('f32', [8], Array(8).fill(1)) }),
        out1: makeNode('Output', { shape: num('i64', [1], [4]) }),
        out2: makeNode('Output', { shape: num('i64', [1], [8]) }),
      }, [['a', 'm1'], ['b', 'm2'], ['m1', 'out1'], ['m2', 'out2']]),
    };
    const grouped = applyEditAction(doc, { kind: 'group', path: [], names: ['m1', 'm2'], name: 'grp', confirmed: true }).doc;
    const v = validateDocument(grouped);
    assert.equal(v.ok, false, '多端口子图必须被校验拦截');
    assert.ok(v.issues.some((i) => i.kind === 'subgraph-ports'), '必须报 subgraph-ports 问题');
    // 推断也必须失败(与官方单端口假设一致)
    assert.throws(() => inferTypes(grouped));
    // 故意写出(绕过闸门,仅作对账素材):官方库默认读回必须失败,
    // 由 test/run_subgraph_checks.py 核验——这就是闸门存在的原因
    await writeOut(grouped, 'multiport_gate.nir');
  });
});

describe('视图层(进入子图)', () => {
  it('buildViewDataAt 按层建视图,类型按全路径键;clampViewPath 夹失效路径', async () => {
    const doc = await loadComplex();
    const grouped = applyEditAction(doc, { kind: 'group', path: [], names: ['threshold1', 'delay1'], name: 'block' }).doc;
    const { types } = inferTypes(grouped);
    // 根层:看不到 block 内部的 threshold1
    const rootView = buildViewDataAt(grouped, [], types);
    assert.deepEqual(Object.keys(rootView.nodes).sort().includes('threshold1'), false);
    assert.ok(rootView.nodes.block);
    // block 层:threshold1 的输入类型来自全路径键 'block.threshold1'
    const innerView = buildViewDataAt(grouped, ['block'], types);
    assert.deepEqual(Object.keys(innerView.nodes).sort(), ['delay1', 'input', 'output', 'threshold1']);
    assert.equal(innerView.nodes.threshold1.inputText, '256');
    assert.equal(innerView.nodes.threshold1.outputText, '256');
    // 组内边顺序:成员间边在前,内部端口边在后(成组的确定性行为)
    assert.deepEqual(innerView.edges, [['threshold1', 'delay1'], ['input', 'threshold1'], ['delay1', 'output']]);
    // 夹路径:存在的路径原样,不存在的逐段截断
    assert.deepEqual(clampViewPath(grouped, ['block']), ['block']);
    assert.deepEqual(clampViewPath(grouped, ['block', 'nope']), ['block']);
    assert.deepEqual(clampViewPath(grouped, ['nope']), []);
  });

  it('changedNamesAt 取局部脏名字;changedNodeNames 在根层把内部变过的组标脏', async () => {
    const doc = await loadComplex();
    const grouped = applyEditAction(doc, { kind: 'group', path: [], names: ['threshold1', 'delay1'], name: 'block' }).doc;
    const edited = applyEditAction(grouped, { kind: 'setUniform', path: ['block', 'threshold1'], field: 'threshold', value: 0.75 }).doc;
    // 根层:threshold1 的改动要把 block 整体标脏
    const rootChanged = changedNodeNames(grouped, edited);
    assert.ok(rootChanged.has('block'), '内部改动的子图节点在根层应被标脏');
    assert.ok(!rootChanged.has('threshold1'), '根层不应出现子图内部的局部名');
    // block 层:局部名直接标在 threshold1 上
    const localChanged = changedNamesAt(grouped, edited, ['block']);
    assert.deepEqual([...localChanged], ['threshold1']);
    // 本会话新建的组:原文档没有这一层,整层都算改动
    const fresh = changedNamesAt(doc, grouped, ['block']);
    assert.ok(fresh.has('threshold1') && fresh.has('delay1'), '新建组里全部成员算改动');
    // 被撤销掉的层:返回空集
    assert.equal(changedNamesAt(edited, grouped, ['gone']).size, 0);
  });
});
