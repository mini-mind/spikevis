/**
 * NIR 变换线测试（Q1 清理合并）：通道剪枝 + 成组/解组 + 剪枝成组端到端对数。
 * 来源（按节顺序）：prune.test.mjs + grouping.test.mjs + prune_group_e2e.test.mjs
 * 无改名、无去重。
 * 用例与断言自旧文件逐字保留（含输出产物路径）；import 按模块并集去重。
 */



import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { applyPruneChannels, channelInfo, planPruneChannels, validateDocument, createHistory, createNode, groupNodes, planGroupNodes, suggestGroupName, ungroupNode, readNir, setNodeField, writeNir } from '../src/core/nir/index.js';
import { applyEditAction } from '../src/io/editorActions.js';
import { assertDocsEqual, makeGraph, makeNode, num, strVal, getBackend, writeOutputAtomic } from './helpers.mjs';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';


// ═══════════ 来源：prune.test.mjs ═══════════

/**
 * 通道剪枝测试:
 * - 正向:线性层(行/列)、神经元层(参数联动+分叉)、卷积层(输入通道/输出通道);
 * - 反向:下标越界、汇合处下标不一致、遇 Flatten 停下并报告、裁完其余字段 dtype 不变;
 * - 计划/预览结构与文档不可变性。
 */


function snapshot(doc) {
  return structuredClone(doc);
}

/** input(8) -> linear(w[4,8]) -> output(4) */
function linearDoc() {
  return {
    version: '1.0.8',
    graph: makeGraph({
      input: makeNode('Input', { shape: num('i64', [1], [8]) }),
      linear: makeNode('Linear', { weight: num('f32', [4, 8], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]) }),
      output: makeNode('Output', { shape: num('i64', [1], [4]) }),
    }, [['input', 'linear'], ['linear', 'output']]),
  };
}

/** input(4) -> lif(4) -> (li(4) -> output(4) 和 lif2(4) -> output2(4)) 分叉 */
function neuronDoc() {
  return {
    version: '1.0.8',
    graph: makeGraph({
      input: makeNode('Input', { shape: num('i64', [1], [4]) }),
      lif: makeNode('LIF', {
        tau: num('f32', [4], [1, 2, 3, 4]),
        r: num('f32', [4], [1, 1, 1, 1]),
        v_leak: num('f32', [4], [0, 0, 0, 0]),
        v_threshold: num('f32', [4], [1, 1, 1, 1]),
        v_reset: num('f32', [4], [0, 0, 0, 0]),
      }),
      li: makeNode('LI', {
        tau: num('f32', [4], [5, 6, 7, 8]),
        r: num('f32', [4], [2, 2, 2, 2]),
        v_leak: num('f32', [4], [0, 0, 0, 0]),
      }),
      lif2: makeNode('LIF', {
        tau: num('f32', [4], [9, 10, 11, 12]),
        r: num('f32', [4], [3, 3, 3, 3]),
        v_leak: num('f32', [4], [0, 0, 0, 0]),
        v_threshold: num('f32', [4], [1, 1, 1, 1]),
        v_reset: num('f32', [4], [0, 0, 0, 0]),
      }),
      output: makeNode('Output', { shape: num('i64', [1], [4]) }),
      output2: makeNode('Output', { shape: num('i64', [1], [4]) }),
    }, [['input', 'lif'], ['lif', 'li'], ['lif', 'lif2'], ['li', 'output'], ['lif2', 'output2']]),
  };
}

/** input([2,8,8]) -> conv2d(w[3,2,3,3],bias[3],groups 可调) -> avgpool -> output([3,2,2]) */
function conv2dDoc(groups = 1) {
  const weight = [];
  for (let i = 0; i < 3 * 2 * 3 * 3; i += 1) weight.push(i + 1);
  return {
    version: '1.0.8',
    graph: makeGraph({
      input: makeNode('Input', { shape: num('i64', [3], [2, 8, 8]) }),
      conv: makeNode('Conv2d', {
        weight: num('f32', [3, 2, 3, 3], weight),
        stride: num('i64', [2], [1, 1]),
        padding: strVal('valid'),
        dilation: num('i64', [2], [1, 1]),
        groups: num('i64', [], [groups]),
        bias: num('f32', [3], [0.5, 0.5, 0.5]),
      }),
      pool: makeNode('AvgPool2d', {
        kernel_size: num('i64', [2], [2, 2]),
        stride: num('i64', [2], [2, 2]),
        padding: num('i64', [2], [0, 0]),
      }),
      output: makeNode('Output', { shape: num('i64', [3], [3, 2, 2]) }),
    }, [['input', 'conv'], ['conv', 'pool'], ['pool', 'output']]),
  };
}

/** input([2,10]) -> conv1d(w[4,2,3],bias[4]) -> output([4,8]) */
function conv1dDoc() {
  const weight = [];
  for (let i = 0; i < 4 * 2 * 3; i += 1) weight.push(i + 1);
  return {
    version: '1.0.8',
    graph: makeGraph({
      input: makeNode('Input', { shape: num('i64', [2], [2, 10]) }),
      conv: makeNode('Conv1d', {
        input_shape: num('i64', [], [10]),
        weight: num('f32', [4, 2, 3], weight),
        stride: num('i64', [], [1]),
        padding: strVal('valid'),
        dilation: num('i64', [], [1]),
        groups: num('i64', [], [1]),
        bias: num('f32', [4], [1, 1, 1, 1]),
      }),
      output: makeNode('Output', { shape: num('i64', [2], [4, 8]) }),
    }, [['input', 'conv'], ['conv', 'output']]),
  };
}

/** input([2,4,4]) -> flatten -> threshold(32) -> output(32):Flatten 是传播阻停点 */
function flattenDoc() {
  return {
    version: '1.0.8',
    graph: makeGraph({
      input: makeNode('Input', { shape: num('i64', [3], [2, 4, 4]) }),
      flatten: makeNode('Flatten', {
        start_dim: num('i64', [], [0]),
        end_dim: num('i64', [], [-1]),
      }),
      threshold: makeNode('Threshold', { threshold: num('f32', [32], Array(32).fill(1)) }),
      output: makeNode('Output', { shape: num('i64', [1], [32]) }),
    }, [['input', 'flatten'], ['flatten', 'threshold'], ['threshold', 'output']]),
  };
}

describe('通道剪枝:线性层', () => {
  it('正向:裁输出通道=裁权重行,下游 Output 的 shape 联动', () => {
    const doc = linearDoc();
    const { doc: next, plan } = applyPruneChannels(doc, [{ path: ['linear'], axis: 'out', keep: [1, 3] }]);
    assert.equal(plan.ok, true);
    assert.deepEqual(next.graph.children.linear.fields.weight.shape, [2, 8]);
    // 行 1、3 的数据:权重按行主序 [4,8],新第 0 行 = 原第 1 行 (9..16),新第 1 行 = 原第 3 行 (25..32)
    assert.deepEqual(Array.from(next.graph.children.linear.fields.weight.data), [9, 10, 11, 12, 13, 14, 15, 16, 25, 26, 27, 28, 29, 30, 31, 32]);
    assert.deepEqual(Array.from(next.graph.children.output.fields.shape.data), [2n]);
    assert.deepEqual(Array.from(next.graph.children.input.fields.shape.data), [8n], '上游不受裁输出通道影响');
    const v = validateDocument(next);
    assert.equal(v.ok, true, `裁后应通过校验: ${JSON.stringify(v.issues)}`);
  });

  it('正向:裁输入通道=裁权重列,上游 Input 的 shape 联动', () => {
    const doc = linearDoc();
    const { doc: next } = applyPruneChannels(doc, [{ path: ['linear'], axis: 'in', keep: [0, 2, 4, 6] }]);
    assert.deepEqual(next.graph.children.linear.fields.weight.shape, [4, 4]);
    // 列 0、2、4、6:第 r 行取原 [r*8+0, r*8+2, r*8+4, r*8+6]
    assert.deepEqual(Array.from(next.graph.children.linear.fields.weight.data), [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]);
    assert.deepEqual(Array.from(next.graph.children.input.fields.shape.data), [4n]);
    assert.deepEqual(Array.from(next.graph.children.output.fields.shape.data), [4n], '下游不受裁输入通道影响');
    const v = validateDocument(next);
    assert.equal(v.ok, true, `裁后应通过校验: ${JSON.stringify(v.issues)}`);
  });

  it('channelInfo 给出方向说明与通道数', () => {
    const doc = linearDoc();
    const info = channelInfo(doc, ['linear']);
    assert.equal(info.kind, 'weight');
    assert.equal(info.inWidth, 8);
    assert.equal(info.outWidth, 4);
    const io = channelInfo(doc, ['input']);
    assert.equal(io.kind, 'tied');
    assert.equal(io.outWidth, 8);
  });
});

describe('通道剪枝:神经元层(参数联动 + 分叉)', () => {
  it('正向:剪 lif 保留 [0,2],上游/下游/分叉全部联动', () => {
    const doc = neuronDoc();
    const { doc: next, plan } = applyPruneChannels(doc, [{ path: ['lif'], axis: 'out', keep: [0, 2] }]);
    assert.equal(plan.ok, true);
    const lif = next.graph.children.lif.fields;
    assert.deepEqual(lif.tau.shape, [2]);
    assert.deepEqual(Array.from(lif.tau.data), [1, 3], 'tau 按下标裁');
    assert.deepEqual(lif.r.shape, [2]);
    assert.deepEqual(Array.from(lif.v_threshold.data), [1, 1]);
    // 分叉:所有下游都裁
    assert.deepEqual(next.graph.children.li.fields.tau.shape, [2]);
    assert.deepEqual(Array.from(next.graph.children.li.fields.tau.data), [5, 7]);
    assert.deepEqual(next.graph.children.lif2.fields.r.shape, [2]);
    // 两个 Output 都联动
    assert.deepEqual(Array.from(next.graph.children.output.fields.shape.data), [2n]);
    assert.deepEqual(Array.from(next.graph.children.output2.fields.shape.data), [2n]);
    // 上游 Input 联动
    assert.deepEqual(Array.from(next.graph.children.input.fields.shape.data), [2n]);
    const v = validateDocument(next);
    assert.equal(v.ok, true, `裁后应通过校验: ${JSON.stringify(v.issues)}`);
    // 计划里列出全部被裁节点
    const names = new Set(plan.pruned.map((p) => p.name));
    for (const n of ['lif', 'li', 'lif2', 'input', 'output', 'output2']) {
      assert.ok(names.has(n), `计划应包含 ${n}`);
    }
  });

  it('反向:神经元参数首维与通道数不一致时拒绝', () => {
    const doc = neuronDoc();
    doc.graph.children.lif.fields.tau = num('f32', [3], [1, 2, 3]); // 故意弄坏
    assert.throws(
      () => applyPruneChannels(doc, [{ path: ['lif'], axis: 'out', keep: [0] }]),
      /不一致/,
    );
  });
});

describe('通道剪枝:卷积层', () => {
  it('正向 Conv2d 裁输出通道:weight 第 0 维 + bias,下游池化停下并列入人工清单', () => {
    const doc = conv2dDoc();
    const { doc: next, plan } = applyPruneChannels(doc, [{ path: ['conv'], axis: 'out', keep: [0, 2] }]);
    assert.equal(plan.ok, true);
    assert.deepEqual(next.graph.children.conv.fields.weight.shape, [2, 2, 3, 3]);
    assert.deepEqual(next.graph.children.conv.fields.bias.shape, [2]);
    // 池化是约定的阻停点:不裁它,列入人工清单,不再往下传
    const manualNames = plan.manual.map((m) => m.name);
    assert.deepEqual(manualNames, ['pool'], '传播应在池化停下');
    assert.ok(plan.manual[0].reason.includes('人工'));
    // output 不被改动(等人工确认)
    assert.deepEqual(Array.from(next.graph.children.output.fields.shape.data), [3n, 2n, 2n]);
    assert.ok(!('v_reset' in next.graph.children.conv.fields));
    // stride/padding 等其余字段原样
    assert.deepEqual(Array.from(next.graph.children.conv.fields.stride.data), [1n, 1n]);
  });

  it('正向 Conv1d 裁输入通道:weight 第 1 维,上游 Input 联动,校验通过', () => {
    const doc = conv1dDoc();
    const { doc: next, plan } = applyPruneChannels(doc, [{ path: ['conv'], axis: 'in', keep: [1] }]);
    assert.equal(plan.ok, true);
    assert.deepEqual(next.graph.children.conv.fields.weight.shape, [4, 1, 3]);
    // 权重按 [out, in, k] 行主序:裁输入通道下标 1 = 每个 out 取它第 1 个输入通道的 3 个核元素
    assert.deepEqual(Array.from(next.graph.children.conv.fields.weight.data), [4, 5, 6, 10, 11, 12, 16, 17, 18, 22, 23, 24]);
    assert.deepEqual(next.graph.children.conv.fields.bias.shape, [4], 'bias 只跟输出通道,不动');
    assert.deepEqual(Array.from(next.graph.children.input.fields.shape.data), [1n, 10n]);
    assert.equal(plan.manual.length, 0, '上游只有 Input,无阻停');
    const v = validateDocument(next);
    assert.equal(v.ok, true, `裁后应通过校验: ${JSON.stringify(v.issues)}`);
  });

  it('反向:分组卷积(groups>1)裁输入通道被拒绝', () => {
    const doc = conv2dDoc(2);
    const plan = planPruneChannels(doc, [{ path: ['conv'], axis: 'in', keep: [0] }]);
    assert.equal(plan.ok, false);
    assert.ok(plan.errors[0].includes('groups'));
    assert.throws(
      () => applyPruneChannels(doc, [{ path: ['conv'], axis: 'in', keep: [0] }]),
      /groups/,
    );
    // 裁输出通道不受 groups 限制
    const ok = planPruneChannels(doc, [{ path: ['conv'], axis: 'out', keep: [0] }]);
    assert.equal(ok.ok, true);
  });
});

describe('通道剪枝:反向用例', () => {
  it('下标越界:计划报错,apply 抛错且文档不变', () => {
    const doc = neuronDoc();
    const snap = snapshot(doc);
    const plan = planPruneChannels(doc, [{ path: ['lif'], axis: 'out', keep: [0, 10] }]);
    assert.equal(plan.ok, false);
    assert.ok(plan.errors[0].includes('越界'));
    assert.throws(
      () => applyPruneChannels(doc, [{ path: ['lif'], axis: 'out', keep: [0, 10] }]),
      /越界/,
    );
    assertDocsEqual(doc, snap, "被拒绝的操作不得改动文档");
  });

  it('空下标清单拒绝;非整数下标拒绝', () => {
    const doc = neuronDoc();
    assert.equal(planPruneChannels(doc, [{ path: ['lif'], axis: 'out', keep: [] }]).ok, false);
    assert.equal(planPruneChannels(doc, [{ path: ['lif'], axis: 'out', keep: [1.5] }]).ok, false);
  });

  it('汇合处下标不一致:整体拒绝并说明原因', () => {
    // 两条上游 a、b 汇进 m;分别指定不同的保留下标
    const doc = {
      version: '1.0.8',
      graph: makeGraph({
        a: makeNode('LIF', {
          tau: num('f32', [4], [1, 1, 1, 1]), r: num('f32', [4], [1, 1, 1, 1]),
          v_leak: num('f32', [4], [0, 0, 0, 0]), v_threshold: num('f32', [4], [1, 1, 1, 1]),
          v_reset: num('f32', [4], [0, 0, 0, 0]),
        }),
        b: makeNode('LIF', {
          tau: num('f32', [4], [1, 1, 1, 1]), r: num('f32', [4], [1, 1, 1, 1]),
          v_leak: num('f32', [4], [0, 0, 0, 0]), v_threshold: num('f32', [4], [1, 1, 1, 1]),
          v_reset: num('f32', [4], [0, 0, 0, 0]),
        }),
        m: makeNode('LIF', {
          tau: num('f32', [4], [1, 1, 1, 1]), r: num('f32', [4], [1, 1, 1, 1]),
          v_leak: num('f32', [4], [0, 0, 0, 0]), v_threshold: num('f32', [4], [1, 1, 1, 1]),
          v_reset: num('f32', [4], [0, 0, 0, 0]),
        }),
        output: makeNode('Output', { shape: num('i64', [1], [4]) }),
      }, [['a', 'm'], ['b', 'm'], ['m', 'output']]),
    };
    const plan = planPruneChannels(doc, [
      { path: ['a'], axis: 'out', keep: [0, 1] },
      { path: ['b'], axis: 'out', keep: [0, 2] },
    ]);
    assert.equal(plan.ok, false);
    assert.ok(plan.errors.some((e) => e.includes('汇合处下标不一致')), `应有汇合不一致错误: ${JSON.stringify(plan.errors)}`);
    assert.throws(() => applyPruneChannels(doc, [
      { path: ['a'], axis: 'out', keep: [0, 1] },
      { path: ['b'], axis: 'out', keep: [0, 2] },
    ]), /汇合处下标不一致/);
  });

  it('汇合处下标一致:同一下标从两条路径到达,正常裁剪', () => {
    const doc = {
      version: '1.0.8',
      graph: makeGraph({
        input: makeNode('Input', { shape: num('i64', [1], [4]) }),
        a: makeNode('Scale', { scale: num('f32', [4], [1, 1, 1, 1]) }),
        b: makeNode('Scale', { scale: num('f32', [4], [1, 1, 1, 1]) }),
        m: makeNode('Scale', { scale: num('f32', [4], [1, 1, 1, 1]) }),
        output: makeNode('Output', { shape: num('i64', [1], [4]) }),
      }, [['input', 'a'], ['input', 'b'], ['a', 'm'], ['b', 'm'], ['m', 'output']]),
    };
    const { doc: next, plan } = applyPruneChannels(doc, [{ path: ['m'], axis: 'out', keep: [1] }]);
    assert.equal(plan.ok, true);
    // a、b 是 m 的两条上游,都按同一下标裁
    for (const n of ['a', 'b', 'm']) {
      assert.deepEqual(next.graph.children[n].fields.scale.shape, [1], `${n} 应被裁到 1 通道`);
    }
    assert.deepEqual(Array.from(next.graph.children.input.fields.shape.data), [1n]);
  });

  it('遇 Flatten 停下并报告:flatten 不被改动,继续节点列入人工清单', () => {
    const doc = flattenDoc();
    const snap = snapshot(doc);
    const { doc: next, plan } = applyPruneChannels(doc, [{ path: ['input'], axis: 'out', keep: [0] }]);
    assert.equal(plan.ok, true);
    const manualNames = plan.manual.map((m) => m.name);
    assert.deepEqual(manualNames, ['flatten'], '传播应在 Flatten 停下并报告');
    assert.ok(plan.manual[0].reason.includes('通道和空间维'));
    // flatten 未被改动,threshold/output 保持原样
    assert.deepEqual(Object.keys(next.graph.children.flatten.fields).sort(), ['end_dim', 'start_dim']);
    assert.deepEqual(next.graph.children.flatten.fields, snap.graph.children.flatten.fields);
    assert.deepEqual(Array.from(next.graph.children.threshold.fields.threshold.data), Array(32).fill(1));
    assert.deepEqual(Array.from(next.graph.children.output.fields.shape.data), [32n]);
    // 裁完的文档当前是不一致的(Input 1 通道 vs Flatten 后 16 元素),校验应拦住导出
    const v = validateDocument(next);
    assert.equal(v.ok, false, '未人工处理 Flatten 前,校验应失败(不许静默裁错)');
  });

  it('裁完不改变其余字段的 dtype', () => {
    // LIF 用 f64 参数、Conv1d 带字符串 padding 与 i64 标量:剪枝后逐字段核对
    const doc = conv1dDoc();
    doc.graph.children.conv.fields.weight = num('f64', [4, 2, 3], Array.from({ length: 24 }, (_, i) => i + 1));
    const next = applyPruneChannels(doc, [{ path: ['conv'], axis: 'in', keep: [0] }]).doc;
    const conv = next.graph.children.conv.fields;
    assert.equal(conv.weight.dtype, 'f64', 'weight 保持 f64');
    assert.equal(conv.bias.dtype, 'f32');
    assert.equal(conv.input_shape.dtype, 'i64');
    assert.equal(conv.stride.dtype, 'i64');
    assert.equal(conv.padding.dtype, 'vlen-str');
    assert.equal(conv.padding.data, 'valid');
    const inputShape = next.graph.children.input.fields.shape;
    assert.equal(inputShape.dtype, 'i64');
    assert.deepEqual(inputShape.shape, [2], 'Input shape 向量长度不变,只改通道元素');
  });

  it('apply 不动原文档(不可变约定)', () => {
    const doc = neuronDoc();
    const snap = snapshot(doc);
    applyPruneChannels(doc, [{ path: ['lif'], axis: 'out', keep: [0, 1] }]);
    assertDocsEqual(doc, snap, "原文档应保持不变");
  });

  it('blocker 节点本身作为剪枝起点:直接拒绝', () => {
    const doc = flattenDoc();
    const plan = planPruneChannels(doc, [{ path: ['flatten'], axis: 'out', keep: [0] }]);
    assert.equal(plan.ok, false);
    assert.ok(plan.errors[0].includes('通道维'));
  });
});

describe('通道剪枝:动作分发', () => {
  it('pruneChannels 动作走 applyEditAction,历史标签带上节点名与保留数', () => {
    const doc = neuronDoc();
    const r = applyEditAction(doc, { kind: 'pruneChannels', path: ['lif'], axis: 'out', keep: [0, 2] });
    assert.equal(r.applied, true);
    assert.equal(r.label, '通道剪枝 lif(保留 2 个通道)');
    assert.deepEqual(r.doc.graph.children.lif.fields.tau.shape, [2]);
  });

  it('非法下标被拒时抛错(界面 toast 展示,文档不动)', () => {
    const doc = neuronDoc();
    const snap = snapshot(doc);
    assert.throws(() => applyEditAction(doc, { kind: 'pruneChannels', path: ['lif'], axis: 'out', keep: [9] }), /越界/);
    assertDocsEqual(doc, snap, "原文档应保持不变");
  });
});

// ═══════════ 来源：grouping.test.mjs ═══════════

/**
 * 成组与解组测试:
 * - 成组结构(组内边/跨组边/内部 Input/Output);
 * - 成组 -> 解组往返:节点集合、边集合、参数与原图相等(无名字冲突时不加后缀);
 * - 名字冲突加后缀;Input/Output 成员与单节点成组被拒绝;
 * - 多端口子图给 warnings,校验按官方单端口限制拦截导出;
 * - 多端口解组按类型匹配端口;
 * - 剪枝 + 成组 + 解组的撤销重做序列。
 */


/** input(8) -> linear -> scale -> output(4) */
function chainDoc() {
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

/** 边集合比较用:排序后的 [源,目标] 串清单 */
function edgeSet(doc) {
  return [...doc.graph.edgePairs].map(([a, b]) => `${a}->${b}`).sort();
}

/** 递归按名字排序 children 键(对象键顺序不影响文件内容,HDF5 按名字序存放) */
function normalize(doc) {
  const copy = structuredClone(doc);
  const walk = (n) => {
    if (n.children) {
      const sorted = {};
      for (const k of Object.keys(n.children).sort()) sorted[k] = walk(n.children[k]);
      n.children = sorted;
    }
    return n;
  };
  copy.graph = walk(copy.graph);
  return copy;
}

/** 忽略边顺序与 children 键序后比较两份文档(解组会重排边) */
function assertDocsEqualIgnoreEdgeOrder(a, b, label) {
  assert.deepEqual(edgeSet(a), edgeSet(b), `${label}: 边集合应相等`);
  const na = normalize(a);
  const nb = normalize(b);
  na.graph.edgePairs = [...na.graph.edgePairs].sort();
  nb.graph.edgePairs = [...nb.graph.edgePairs].sort();
  assertDocsEqual(na, nb, label);
}

describe('成组 groupNodes', () => {
  it('正向:中间两个节点编成组,组内边/跨组边/内部 IO 都正确', () => {
    const doc = chainDoc();
    const { doc: grouped, groupName } = groupNodes(doc, [], ['linear', 'scale'], { name: 'block' });
    assert.equal(groupName, 'block');
    // 父图:input -> block -> output
    assert.deepEqual(Object.keys(grouped.graph.children).sort(), ['block', 'input', 'output']);
    assert.deepEqual(edgeSet(grouped), ['block->output', 'input->block']);
    // 子图:成员 + 内部 input/output,边为 [input,linear],[linear,scale],[scale,output]
    const g = grouped.graph.children.block;
    assert.equal(g.type, 'NIRGraph');
    assert.deepEqual(Object.keys(g.children).sort(), ['input', 'linear', 'output', 'scale']);
    assert.deepEqual(g.edgePairs.map(([a, b]) => `${a}->${b}`).sort(), ['input->linear', 'linear->scale', 'scale->output']);
    // 内部 IO 的 shape 来自推断类型
    assert.deepEqual(Array.from(g.children.input.fields.shape.data), [8n]);
    assert.deepEqual(Array.from(g.children.output.fields.shape.data), [4n]);
    assert.equal(g.children.input.fields.shape.dtype, 'i64');
    assert.equal(g.children.output.fields.shape.dtype, 'i64');
    // 成员参数原样进组
    assert.deepEqual(Array.from(g.children.scale.fields.scale.data), [1, 2, 3, 4]);
    // 校验通过(单入单出)
    const v = validateDocument(grouped);
    assert.equal(v.ok, true, `成组后应通过校验: ${JSON.stringify(v.issues)}`);
    // 原文档不动
    assert.ok(doc.graph.children.linear, '原文档不应被改动');
  });

  it('名字自动建议:suggestGroupName 避开占用名', () => {
    const doc = chainDoc();
    assert.equal(suggestGroupName(doc, []), 'group');
    const g1 = groupNodes(doc, [], ['linear', 'scale'], { name: 'group' });
    assert.equal(suggestGroupName(g1.doc, []), 'group_1');
  });

  it('反向:单节点/含 Input/重名组名被拒绝且文档不变', () => {
    const doc = chainDoc();
    const snap = structuredClone(doc);
    assert.throws(() => groupNodes(doc, [], ['linear']), /至少要选 2 个/);
    assert.throws(() => groupNodes(doc, [], ['input', 'linear']), /边界|Input/);
    assert.throws(() => groupNodes(doc, [], ['linear', 'scale'], { name: 'linear' }), /已被占用/);
    assertDocsEqual(doc, snap, '被拒绝的成组不得改动文档');
  });

  it('多端口组:计划给 warnings,校验按官方单端口限制拦截', () => {
    // a(4) -> m1(4), b(8) -> m2(8);m1、m2 分别接自己的 output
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
    const plan = planGroupNodes(doc, [], ['m1', 'm2'], { name: 'grp' });
    assert.equal(plan.ok, true);
    assert.equal(plan.inPortCount, 2);
    assert.equal(plan.outPortCount, 2);
    assert.equal(plan.warnings.length, 2, '双入双出应给两条官方限制警告');
    const grouped = groupNodes(doc, [], ['m1', 'm2'], { name: 'grp' }).doc;
    const v = validateDocument(grouped);
    assert.equal(v.ok, false, '多端口子图应被校验拦截(官方库读不回)');
    assert.ok(v.issues.some((i) => i.kind === 'subgraph-ports'), '应报 subgraph-ports 问题');
    // 解组还原(多端口按类型匹配端口)
    const { doc: restored } = ungroupNode(grouped, ['grp']);
    assertDocsEqualIgnoreEdgeOrder(doc, restored, '多端口组解组后应与原图相等');
  });

  it('动作分发:单入单出组没有 warnings,直接应用', () => {
    const doc = chainDoc();
    const paused = applyEditAction(doc, { kind: 'group', path: [], names: ['linear', 'scale'] });
    // 单入单出组没有 warnings,直接应用
    assert.equal(paused.applied, true);
    assert.ok(paused.doc.graph.children.group);
  });
});

describe('解组 ungroupNode', () => {
  it('往返:成组再解组,与原图在节点集合、边、参数上相等(名字不变)', () => {
    const doc = chainDoc();
    const { doc: grouped } = groupNodes(doc, [], ['linear', 'scale'], { name: 'block' });
    const { doc: restored, moved } = ungroupNode(grouped, ['block']);
    assert.deepEqual(moved.sort(), ['linear', 'scale']);
    assertDocsEqualIgnoreEdgeOrder(doc, restored, '往返后应与原图相等');
    // 参数逐位相等
    assert.deepEqual(Array.from(restored.graph.children.linear.fields.weight.data), Array.from(doc.graph.children.linear.fields.weight.data));
    assert.deepEqual(Array.from(restored.graph.children.scale.fields.scale.data), [1, 2, 3, 4]);
  });

  it('名字冲突:解组时成员名自动加后缀,边同步', () => {
    const doc = chainDoc();
    const { doc: grouped } = groupNodes(doc, [], ['linear', 'scale'], { name: 'block' });
    // 成组后往父图加一个叫 linear 的节点(挡住解组时的名字)
    const withConflict = createNode(grouped, { type: 'Linear', name: 'linear', inSize: 4, outSize: 2 });
    const { doc: restored, renamed } = ungroupNode(withConflict, ['block']);
    assert.deepEqual(renamed, [{ from: 'linear', to: 'linear_1' }]);
    assert.ok(restored.graph.children.linear_1, '成员被改名 linear_1');
    assert.ok(restored.graph.children.linear, '父图已有的 linear 不受影响');
    assert.ok(renamed && !restored.graph.children.block);
    // 边都指向 linear_1
    assert.ok(edgeSet(restored).includes('input->linear_1'));
    const v = validateDocument(restored);
    assert.equal(v.ok, true, `解组后应通过校验: ${JSON.stringify(v.issues)}`);
  });

  it('反向:不是子图的节点解组被拒绝', () => {
    const doc = chainDoc();
    assert.throws(() => ungroupNode(doc, ['linear']), /不是子图节点/);
  });

  it('多端口解组的类型匹配失败时拒绝(两个同形端口无法区分)', () => {
    const doc = {
      version: '1.0.8',
      graph: makeGraph({
        a: makeNode('Scale', { scale: num('f32', [4], [1, 1, 1, 1]) }),
        b: makeNode('Scale', { scale: num('f32', [4], [1, 1, 1, 1]) }),
        m1: makeNode('Scale', { scale: num('f32', [4], [1, 1, 1, 1]) }),
        m2: makeNode('Scale', { scale: num('f32', [4], [1, 1, 1, 1]) }),
        out1: makeNode('Output', { shape: num('i64', [1], [4]) }),
        out2: makeNode('Output', { shape: num('i64', [1], [4]) }),
      }, [['a', 'm1'], ['b', 'm2'], ['m1', 'out1'], ['m2', 'out2']]),
    };
    const grouped = groupNodes(doc, [], ['m1', 'm2'], { name: 'grp' }).doc;
    // 两个入端口 shape 同为 [4]:类型匹配不唯一,解组应拒绝并说明
    assert.throws(() => ungroupNode(grouped, ['grp']), /同形.*无法确定|无法确定/);
  });
});

describe('剪枝 + 成组 + 解组:撤销重做序列', () => {
  it('整个序列可逐步撤销回初始文档,可逐步重做到最终文档', () => {
    const doc = chainDoc();
    const h = createHistory(doc);

    // 1. 剪枝:scale 保留 [0,1]
    h.commit(
      applyEditAction(h.current, { kind: 'pruneChannels', path: ['scale'], axis: 'out', keep: [0, 1] }).doc,
      '通道剪枝 scale(保留 2 个通道)',
    );
    // 2. 成组
    h.commit(
      applyEditAction(h.current, { kind: 'group', path: [], names: ['linear', 'scale'], name: 'block' }).doc,
      '编成一组 block',
    );
    // 3. 解组
    h.commit(
      applyEditAction(h.current, { kind: 'ungroup', path: ['block'] }).doc,
      '展开子图 block',
    );
    const finalDoc = h.current;
    assert.equal(h.lastLabel(), '展开子图 block');

    // 逐步撤销到头:回到初始文档(同一引用)
    let back = h.current;
    while (h.canUndo()) back = h.undo();
    assert.equal(back, doc, 'undo 到底应回到初始文档(同一引用)');

    // 逐步重做到头:回到最终文档(同一引用)
    let fwd = back;
    while (h.canRedo()) fwd = h.redo();
    assert.equal(fwd, finalDoc, 'redo 到底应回到最终文档(同一引用)');
    assert.equal(h.nextRedoLabel(), '');

    // 撤销一步:回到成组状态(解组被撤销),可重做标签是"展开子图"
    h.undo();
    assert.ok(h.current.graph.children.block, '撤销一步后应回到成组状态');
    assert.equal(h.nextRedoLabel(), '展开子图 block');
    h.undo();
    assert.ok(h.current.graph.children.linear && h.current.graph.children.scale, '撤销两步后应回到剪枝后的平铺状态');
    assert.equal(h.lastLabel(), '通道剪枝 scale(保留 2 个通道)');
  });
});

// ═══════════ 来源：prune_group_e2e.test.mjs ═══════════

/**
 * 端到端剪枝+成组测试:对两个真实模型各做一次剪枝和一次成组,
 * 结果写到 test/output/,由 test/run_prune_group_checks.py 用官方库核对:
 *
 * - test/output/pruned_grouped_complex.nir
 *     complex 模型:剪 scale1 保留下标 0..127(联动 linear1 权重行、affine1 权重列),
 *     再把 threshold1+delay1 编成子图节点 group;
 * - test/output/pruned_grouped_all_types.nir
 *     all_types 模型:剪 conv1d 输入通道保留 [0,1](联动 input_b 的 shape),
 *     再把 threshold+scale 编成子图节点 group;
 * - test/output/pruned_grouped_complex_negative.nir
 *     阴性对照:同上但故意少裁一个下游节点(affine1 的权重列没裁),写出前
 *     校验必须失败(证明导出闸门会拦住),文件本身供"比对必须报差异"用。
 *
 * 编辑序列与 test/reference_prune_group.py 逐条对应。
 */


const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.dirname(HERE);
const OUT_DIR = path.join(ROOT, 'test', 'output');

const KEEP_SCALE = Array.from({ length: 128 }, (_, i) => i); // 256 -> 128
const KEEP_CONV1D = [0, 1]; // 3 -> 2

async function load(file) {
  const backend = await getBackend();
  return readNir(fs.readFileSync(path.join(ROOT, 'test', file)), backend);
}

async function writeOut(doc, name) {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const backend = await getBackend();
  const bytes = await writeNir(doc, backend);
  writeOutputAtomic(path.join(OUT_DIR, name), bytes);
  return bytes;
}

describe('端到端剪枝+成组(complex 模型)', () => {
  it('剪 scale1 再组 threshold1+delay1,校验通过并写出', async () => {
    const doc = await load('complex_nir_test_model.nir');
    const history = [{ doc, label: 'initial' }];

    // 1. 通道剪枝
    const pruned = applyEditAction(history.at(-1).doc, {
      kind: 'pruneChannels', path: ['scale1'], axis: 'out', keep: KEEP_SCALE,
    });
    assert.equal(pruned.applied, true);
    assert.equal(pruned.label, `通道剪枝 scale1(保留 ${KEEP_SCALE.length} 个通道)`);
    history.push(pruned);
    const v1 = validateDocument(pruned.doc);
    assert.equal(v1.ok, true, `剪枝后应通过校验: ${JSON.stringify(v1.issues)}`);
    // 联动读数:linear1 512 行 -> 128;affine1 512 列 -> 128
    assert.deepEqual(pruned.doc.graph.children.linear1.fields.weight.shape, [128, 784]);
    assert.deepEqual(pruned.doc.graph.children.affine1.fields.weight.shape, [256, 128]);
    assert.deepEqual(pruned.doc.graph.children.scale1.fields.scale.shape, [128]);

    // 2. 成组:threshold1 + delay1
    const grouped = applyEditAction(history.at(-1).doc, {
      kind: 'group', path: [], names: ['threshold1', 'delay1'], name: 'group',
    });
    assert.equal(grouped.applied, true);
    history.push(grouped);
    const v2 = validateDocument(grouped.doc);
    assert.equal(v2.ok, true, `成组后应通过校验: ${JSON.stringify(v2.issues)}`);
    // 关键读数:12 节点(12-2+1=11 个原节点名 + group) 10 边
    assert.equal(Object.keys(grouped.doc.graph.children).length, 11);
    assert.equal(grouped.doc.graph.edgePairs.length, 10);
    const grp = grouped.doc.graph.children.group;
    assert.equal(grp.type, 'NIRGraph');
    assert.deepEqual(Object.keys(grp.children).sort(), ['delay1', 'input', 'output', 'threshold1']);
    assert.deepEqual(Array.from(grp.children.input.fields.shape.data), [256n]);

    await writeOut(grouped.doc, 'pruned_grouped_complex.nir');
  });

  it('阴性对照:故意少裁 affine1 的权重列,校验必须失败', async () => {
    const doc = await load('complex_nir_test_model.nir');
    const pruned = applyEditAction(doc, {
      kind: 'pruneChannels', path: ['scale1'], axis: 'out', keep: KEEP_SCALE,
    });
    assert.equal(pruned.applied, true);
    // "少裁一个下游节点":把 affine1 的权重换回未裁的原状(等价于这处联动没做)
    const missed = setNodeField(pruned.doc, ['affine1'], 'weight', doc.graph.children.affine1.fields.weight);
    assert.deepEqual(missed.graph.children.affine1.fields.weight.shape, [256, 512], '少裁后的权重应回到 [256,512]');
    // 校验必须失败:scale1 输出 128 对不上 affine1 输入 512(导出闸门会拦住)
    const v = validateDocument(missed);
    assert.equal(v.ok, false, '少裁一个下游节点后校验应失败');
    assert.ok(v.issues.some((i) => i.kind === 'inference-failed' || i.kind === 'type-mismatch'));

    // 继续做同样的成组(保持与正向文件其余部分一致,便于比对定位差异)
    const grouped = applyEditAction(missed, {
      kind: 'group', path: [], names: ['threshold1', 'delay1'], name: 'group',
    });
    assert.equal(grouped.applied, true);
    await writeOut(grouped.doc, 'pruned_grouped_complex_negative.nir');
  });
});

describe('端到端剪枝+成组(all_types 模型,含嵌套子图)', () => {
  it('剪 conv1d 输入通道再组 threshold+scale,校验通过并写出', async () => {
    const doc = await load('all_types_model.nir');
    // 1. 通道剪枝:conv1d 输入通道 3 -> 2,上游 input_b 的 shape 联动
    const pruned = applyEditAction(doc, {
      kind: 'pruneChannels', path: ['conv1d'], axis: 'in', keep: KEEP_CONV1D,
    });
    assert.equal(pruned.applied, true);
    const v1 = validateDocument(pruned.doc);
    assert.equal(v1.ok, true, `剪枝后应通过校验: ${JSON.stringify(v1.issues)}`);
    assert.deepEqual(pruned.doc.graph.children.conv1d.fields.weight.shape, [4, 2, 3]);
    assert.deepEqual(Array.from(pruned.doc.graph.children.input_b.fields.shape.data), [2n, 10n]);
    // conv1d 的 input_shape(空间维)不动
    assert.deepEqual(Array.from(pruned.doc.graph.children.conv1d.fields.input_shape.data), [10n]);

    // 2. 成组:threshold + scale(单入单出,1x 层级;模型里已有嵌套子图 block)
    const grouped = applyEditAction(pruned.doc, {
      kind: 'group', path: [], names: ['threshold', 'scale'], name: 'group',
    });
    assert.equal(grouped.applied, true);
    const v2 = validateDocument(grouped.doc);
    assert.equal(v2.ok, true, `成组后应通过校验: ${JSON.stringify(v2.issues)}`);
    const grp = grouped.doc.graph.children.group;
    assert.equal(grp.type, 'NIRGraph');
    assert.deepEqual(Object.keys(grp.children).sort(), ['input', 'output', 'scale', 'threshold']);
    assert.deepEqual(Array.from(grp.children.input.fields.shape.data), [32n]);
    // 原有嵌套子图 block 不受影响
    assert.equal(grouped.doc.graph.children.block.type, 'NIRGraph');

    await writeOut(grouped.doc, 'pruned_grouped_all_types.nir');
  });
});
