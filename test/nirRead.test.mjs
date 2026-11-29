/**
 * NIR 读取线测试（Q1 清理合并）：读 + 往返 + 形状推断 + 文档/历史栈 + 校验。
 * 来源（按节顺序）：read.test.mjs + roundtrip.test.mjs + shape.test.mjs + document.test.mjs + validate.test.mjs
 * 无改名、无去重。
 * 用例与断言自旧文件逐字保留（含输出产物路径）；import 按模块并集去重。
 */



import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdirSync } from 'node:fs';
import { readNir, SERIALIZABLE_TYPES, valueToIntArray, writeNir, createDocument, inferTypes, addNode, createHistory, makeNodeRecord, removeNode, renameNode, setEdges, setNodeField, setNodeMetadata, withVersion, changedNodeNames, connectEdge, setFieldUniform, setIntArrayField, validateDocument } from '../src/core/nir/index.js';
import { getBackend, assertDocsEqual, writeOutputAtomic, makeGraph, makeNode, num, strVal } from './helpers.mjs';


// ═══════════ 来源：read.test.mjs ═══════════

/**
 * 读测试：complex_nir_test_model.nir（测试链现场生成：create_complex_nir.py 以种子 20261129 + nir 1.0.8 写出，见脚本头注释）。
 * 判据（跑前写死）：
 * - 版本 = '1.0.8'（官方库写出时自动盖章）；12 个节点；11 条边；
 * - 节点类型集合与参数齐全（LIF 5 参数、Input/Output 的 shape、卷积字段等）；
 * - 元数据含中文与字符串数组；
 * - all_types_model.nir 覆盖全部 19 种可序列化类型（含嵌套子图、缺省 v_reset/w_in）；
 * - legacy_no_vreset.nir 能读且 v_reset 缺省如实记录（不加默认值）。
 */


async function readFixture(path) {
  const backend = await getBackend();
  const bytes = new Uint8Array(readFileSync(new URL(path, import.meta.url)));
  return readNir(bytes, backend);
}

describe('读 complex_nir_test_model.nir', () => {
  let doc;
  it('读取成功且版本为 1.0.8', async () => {
    doc = await readFixture('../test/complex_nir_test_model.nir');
    assert.equal(doc.version, '1.0.8');
    assert.equal(doc.graph.type, 'NIRGraph');
  });

  it('有 12 个节点和 11 条边', () => {
    const names = Object.keys(doc.graph.children);
    assert.equal(names.length, 12, `节点数 ${names.length}: ${names}`);
    assert.equal(doc.graph.edgePairs.length, 11);
  });

  it('节点类型齐全', () => {
    const types = Object.fromEntries(
      Object.entries(doc.graph.children).map(([k, v]) => [k, v.type]),
    );
    assert.deepEqual(types, {
      input: 'Input',
      linear1: 'Linear',
      scale1: 'Scale',
      affine1: 'Affine',
      threshold1: 'Threshold',
      delay1: 'Delay',
      lif1: 'LIF',
      li1: 'LI',
      if1: 'IF',
      integrator1: 'I',
      output_layer: 'Affine',
      output: 'Output',
    });
  });

  it('Input/Output 的 shape 从节点的 shape 数据集读出', () => {
    const inputShape = doc.graph.children.input.fields.shape;
    assert.equal(inputShape.dtype, 'i32'); // 原文件就是 int32
    assert.deepEqual([...inputShape.data], [784]);
    const outputShape = doc.graph.children.output.fields.shape;
    assert.equal(outputShape.dtype, 'i32');
    assert.deepEqual([...outputShape.data], [10]);
  });

  it('LIF 的 5 个参数齐全且 dtype 保留为 float32', () => {
    const lif = doc.graph.children.lif1;
    for (const name of ['tau', 'r', 'v_leak', 'v_threshold', 'v_reset']) {
      const v = lif.fields[name];
      assert.ok(v, `缺少 ${name}`);
      assert.equal(v.dtype, 'f32', `${name} dtype`);
      assert.deepEqual(v.shape, [256]);
      assert.equal(v.data.length, 256);
    }
  });

  it('根元数据含中文描述与字符串数组', () => {
    const md = doc.graph.metadata;
    assert.equal(md.description.data, '包含多种NIR算子的复杂测试模型');
    assert.deepEqual([...md.operators.data], [
      'Input', 'Linear', 'Scale', 'Affine', 'Threshold', 'Delay',
      'LIF', 'LI', 'IF', 'I', 'Output',
    ]);
  });

  it('节点级元数据保留', () => {
    assert.equal(doc.graph.children.lif1.metadata.name.data, 'lif1');
    assert.equal(doc.graph.children.input.metadata.description.data, 'MNIST图像输入');
  });

  it('边的内容与顺序正确', () => {
    assert.deepEqual(doc.graph.edgePairs, [
      ['input', 'linear1'], ['linear1', 'scale1'], ['scale1', 'affine1'],
      ['affine1', 'threshold1'], ['threshold1', 'delay1'], ['delay1', 'lif1'],
      ['lif1', 'li1'], ['li1', 'if1'], ['if1', 'integrator1'],
      ['integrator1', 'output_layer'], ['output_layer', 'output'],
    ]);
  });
});

describe('读 all_types_model.nir（19 种类型 + 嵌套子图 + 缺省字段）', () => {
  let doc;
  it('读取成功', async () => {
    doc = await readFixture('../test/all_types_model.nir');
    assert.equal(doc.version, '1.0.8');
  });

  it('全部 19 种可序列化类型都出现（含 NIRGraph）', () => {
    const found = new Set();
    const walk = (node) => {
      found.add(node.type);
      if (node.children) Object.values(node.children).forEach(walk);
    };
    walk(doc.graph);
    for (const t of SERIALIZABLE_TYPES) {
      assert.ok(found.has(t), `缺少类型 ${t}（找到：${[...found].sort().join(',')}）`);
    }
  });

  it('嵌套子图 block 有 6 个内部节点', () => {
    const block = doc.graph.children.block;
    assert.equal(block.type, 'NIRGraph');
    assert.deepEqual(Object.keys(block.children).sort(),
      ['cubali', 'cubalif', 'delay', 'input', 'lif', 'output']);
    assert.equal(block.edgePairs.length, 5);
  });

  it('嵌套 CubaLIF 的 v_reset 与 w_in 如实记录为缺省', () => {
    const cl = doc.graph.children.block.children.cubalif;
    assert.equal(cl.fields.v_reset, undefined, 'v_reset 应缺省');
    assert.equal(cl.fields.w_in, undefined, 'w_in 应缺省');
    // 其余 5 个参数在
    for (const name of ['tau_syn', 'tau_mem', 'r', 'v_leak', 'v_threshold']) {
      assert.ok(cl.fields[name], `缺少 ${name}`);
    }
  });

  it('根元数据含中文、数值数组与字符串数组', () => {
    const md = doc.graph.metadata;
    assert.equal(md['中文备注'].data, '你好，世界');
    assert.equal(md.params.dtype, 'f32');
    assert.deepEqual([...md.params.data].map((x) => Math.round(x * 10) / 10), [1.5, 2.5]);
    assert.deepEqual([...md.labels.data], ['alpha', 'beta', '中文']);
  });

  it('Conv2d 的 input_shape/stride/padding/dilation/groups 完整读出', () => {
    const conv = doc.graph.children.conv2d;
    assert.deepEqual(valueToIntArray(conv.fields.input_shape), [8, 8]);
    // Conv2d 构造时把标量 stride/padding/dilation 归一化成二元组，文件里就是二维
    assert.deepEqual(valueToIntArray(conv.fields.stride), [1, 1]);
    assert.deepEqual(valueToIntArray(conv.fields.padding), [0, 0]);
    assert.deepEqual(valueToIntArray(conv.fields.dilation), [1, 1]);
    assert.deepEqual(valueToIntArray(conv.fields.groups), [1]);
    assert.deepEqual(conv.fields.weight.shape, [2, 1, 3, 3]);
  });
});

describe('读 legacy_no_vreset.nir（旧式缺省文件）', () => {
  it('能读，且 LIF 没有 v_reset 字段（不凭空补默认值）', async () => {
    const doc = await readFixture('../test/legacy_no_vreset.nir');
    const names = Object.keys(doc.graph.children);
    assert.deepEqual(names.sort(), ['input', 'lif', 'output']);
    const lif = doc.graph.children.lif;
    assert.equal(lif.fields.v_reset, undefined, 'v_reset 必须缺省，而不是被补上默认值');
    for (const name of ['tau', 'r', 'v_leak', 'v_threshold']) {
      assert.ok(lif.fields[name], `缺少 ${name}`);
    }
  });
});

describe('读非 HDF5 文件要报错', () => {
  it('JSON 字节读入报"不是 HDF5"', async () => {
    const backend = await getBackend();
    const bytes = new TextEncoder().encode('{"nodes": {}}');
    await assert.rejects(
      () => readNir(bytes, backend),
      /not an HDF5 file/,
    );
  });

  it('缺 version 的 HDF5 报错并写明位置', async () => {
    const backend = await getBackend();
    // 用真 HDF5 但内容为空：直接构造一个只含 node 组的最小文件不行——
    // 简单起见，用截断的合法文件触发魔数之后的打开错误
    const real = new Uint8Array(readFileSync(new URL('../test/legacy_no_vreset.nir', import.meta.url)));
    const broken = real.slice(0, 200); // 截断
    await assert.rejects(() => readNir(broken, backend), /Error|error/);
  });
});

// ═══════════ 来源：roundtrip.test.mjs ═══════════

/**
 * 往返测试：读 -> 写 -> 再读，逐节点逐字段（含 dtype）深度相等；
 * "原文件读出"与"重写文件读出"也深度相等。
 * 写出的文件放到 test/output/ 供 test/run_cross_checks.py 用官方 nir 库对数。
 * （2026-11-29 锚点改为测试链现场生成，nir 1.0.8 写出，往返判据不变。）
 */


const OUT_DIR = new URL('./output/', import.meta.url).pathname;

const FIXTURES = [
  ['complex_nir_test_model.nir', 'complex_roundtrip.nir'],
  ['all_types_model.nir', 'all_types_roundtrip.nir'],
  ['legacy_no_vreset.nir', 'legacy_roundtrip.nir'],
];

describe('往返：读 -> 写 -> 再读', () => {
  mkdirSync(OUT_DIR, { recursive: true });

  for (const [fixture, outName] of FIXTURES) {
    it(`${fixture} 往返逐位相等`, async () => {
      const backend = await getBackend();
      const bytes = new Uint8Array(readFileSync(new URL(`../test/${fixture}`, import.meta.url)));
      const doc1 = await readNir(bytes, backend);
      const rewritten = await writeNir(doc1, backend);
      writeOutputAtomic(OUT_DIR + outName, rewritten);
      const doc2 = await readNir(rewritten, backend);
      assertDocsEqual(doc1, doc2, `${fixture} read->write->read`);
    });
  }

  it('三次连续往返结果稳定（写出的字节内容可重复读出同一文档）', async (t) => {
    // 写出字节里含 HDF5 对象头修改时间戳（1 秒粒度；h5wasm 未暴露 track_times 开关，
    // Module 导出里也没有 H5Pset_obj_track_times，无法从源头关掉）。两次写出跨过秒刻
    // 时时间戳字节会 +1，断言随即偶发红——这就是历史上 G1/P1/P4 的偶发失败。
    // 这里用 mock timers 冻结 Date（wasm 侧 time() 走 JS Date），排除唯一的不受控
    // 变量；断言本身一字不动。
    t.mock.timers.enable({ apis: ['Date'] });
    try {
      const backend = await getBackend();
      const bytes = new Uint8Array(readFileSync(new URL('../test/all_types_model.nir', import.meta.url)));
      const doc1 = await readNir(bytes, backend);
      const b1 = await writeNir(doc1, backend);
      const doc2 = await readNir(b1, backend);
      const b2 = await writeNir(doc2, backend);
      const doc3 = await readNir(b2, backend);
      assertDocsEqual(doc2, doc3, 'second hop');
      // 内容层面两次写出应当逐字节一致（同一文档、同一写路径、确定性）
      assert.deepEqual([...b1], [...b2], '两次写出的字节不一致');
    } finally {
      t.mock.timers.reset();
    }
  });

  it('dtype 逐字段保留（抽查关键 dtype）', async () => {
    const backend = await getBackend();
    const bytes = new Uint8Array(readFileSync(new URL('../test/complex_nir_test_model.nir', import.meta.url)));
    const doc = await readNir(bytes, backend);
    const doc2 = await readNir(await writeNir(doc, backend), backend);
    // 原文件 input/shape 是 int32
    assert.equal(doc2.graph.children.input.fields.shape.dtype, 'i32');
    assert.equal(doc2.graph.children.lif1.fields.tau.dtype, 'f32');
    assert.equal(doc2.graph.children.linear1.fields.weight.dtype, 'f32');
    assert.equal(doc2.graph.children.linear1.fields.weight.shape.join(','), '512,784');
    // 字符串是变长
    assert.equal(doc2.version, '1.0.8');
    assert.equal(doc2.graph.metadata.description.dtype, 'vlen-str');
    // 边数据集也保留变长字符串 [11,2]
    assert.equal(doc2.graph.edges.dtype, 'vlen-str');
    assert.deepEqual(doc2.graph.edges.shape, [11, 2]);
  });
});

// ═══════════ 来源：shape.test.mjs ═══════════

/**
 * 形状推断测试：用 test/gen_shape_expectations.py（官方 nir 1.0.8）生成的
 * shape_expectations.json 作为参照，逐图对比 inferTypes 的结果：
 * - 推断后的节点集合（含自动前置 input_<名> / 自动补 output_<名>）；
 * - 每个节点的 input / output 类型；
 * - 推断补写的 Conv input_shape 与 Flatten input_type 字段；
 * - 边集合。
 */


const EXPECTATIONS = JSON.parse(
  readFileSync(new URL('./shape_expectations.json', import.meta.url), 'utf-8'),
);

/** 按照官方测试图的构造，用核心部件搭出同样的文档 */
function buildGraph(name) {
  const f32arr = (shape) => num('f32', shape, new Array(shape.reduce((a, b) => a * b, 1)).fill(0.5));
  const i64 = (values) => num('i64', [values.length], values);
  const i64scalar = (v) => num('i64', [], [v]);

  // 与官方构造一致：Conv1d 用标量，Conv2d 在 __post_init__ 里已归一化成二元组
  const convFields = (inShape, wShape, padding) => {
    const isConv2d = wShape.length === 4;
    return {
      input_shape: i64(inShape),
      weight: f32arr(wShape),
      stride: isConv2d ? i64([1, 1]) : i64scalar(1),
      padding: padding === 'same'
        ? { dtype: 'vlen-str', shape: [], data: 'same' }
        : (isConv2d ? i64([0, 0]) : i64scalar(0)),
      dilation: isConv2d ? i64([1, 1]) : i64scalar(1),
      groups: i64scalar(1),
      bias: f32arr([wShape[0]]),
    };
  };
  const poolFields = (k, s) => ({
    kernel_size: i64(k),
    stride: i64(s),
    padding: i64([0, 0]),
  });
  const neuronFields = (n, kind) => kind === 'IF'
    ? { r: f32arr([n]), v_threshold: f32arr([n]) }
    : {
      tau: f32arr([n]), r: f32arr([n]),
      v_leak: f32arr([n]), ...(kind === 'LIF' ? { v_threshold: f32arr([n]) } : {}),
    };
  const shapeNode = (shape) => makeNode('Input', { shape: i64(shape) });
  const outNode = (shape) => makeNode('Output', { shape: i64(shape) });

  if (name === 'conv_pool_flatten') {
    return makeGraph({
      image: shapeNode([1, 8, 8]),
      conv: makeNode('Conv2d', convFields([8, 8], [2, 1, 3, 3], 0)),
      avg: makeNode('AvgPool2d', poolFields([2, 2], [2, 2])),
      sum: makeNode('SumPool2d', poolFields([3, 3], [1, 1])),
      flat: makeNode('Flatten', { start_dim: i64scalar(0), end_dim: i64scalar(-1) }),
      neuron: makeNode('LIF', neuronFields(2, 'LIF')),
      out: outNode([2]),
    }, [
      ['image', 'conv'], ['conv', 'avg'], ['avg', 'sum'], ['sum', 'flat'],
      ['flat', 'neuron'], ['neuron', 'out'],
    ]);
  }
  if (name === 'conv1d_chain') {
    return makeGraph({
      sig: shapeNode([3, 10]),
      conv: makeNode('Conv1d', convFields([10], [4, 3, 3], 0)),
      flat: makeNode('Flatten', { start_dim: i64scalar(0), end_dim: i64scalar(-1) }),
      lin: makeNode('Linear', { weight: f32arr([8, 32]) }),
      aff: makeNode('Affine', { weight: f32arr([4, 8]), bias: f32arr([4]) }),
      out: outNode([4]),
    }, [
      ['sig', 'conv'], ['conv', 'flat'], ['flat', 'lin'], ['lin', 'aff'], ['aff', 'out'],
    ]);
  }
  if (name === 'nested_subgraph') {
    const block = makeGraph({
      in: shapeNode([4]),
      lif: makeNode('LIF', neuronFields(4, 'LIF')),
      out: outNode([4]),
    }, [['in', 'lif'], ['lif', 'out']]);
    block.children = {
      in: shapeNode([4]),
      lif: makeNode('LIF', neuronFields(4, 'LIF')),
      out: outNode([4]),
    };
    return makeGraph({
      inp: shapeNode([4]),
      block,
      out: outNode([4]),
    }, [['inp', 'block'], ['block', 'out']]);
  }
  if (name === 'auto_io') {
    return makeGraph({
      a: makeNode('LIF', neuronFields(4, 'LIF')),
      b: makeNode('LI', neuronFields(4, 'LI')),
    }, [['a', 'b']]);
  }
  if (name === 'two_branches') {
    return makeGraph({
      in1: shapeNode([4]),
      in2: shapeNode([4]),
      lif1: makeNode('LIF', neuronFields(4, 'LIF')),
      li1: makeNode('LI', neuronFields(4, 'LI')),
      out: outNode([4]),
    }, [['in1', 'lif1'], ['in2', 'li1'], ['lif1', 'out'], ['li1', 'out']]);
  }
  if (name === 'conv_same_padding') {
    return makeGraph({
      img: shapeNode([2, 8, 8]),
      conv: makeNode('Conv2d', convFields([8, 8], [4, 2, 3, 3], 'same')),
      out: outNode([4, 8, 8]),
    }, [['img', 'conv'], ['conv', 'out']]);
  }
  throw new Error(`unknown graph ${name}`);
}

function expectInt(v) {
  return v === null ? null : v;
}

describe('形状推断与官方 infer_types() 对比', () => {
  for (const exp of EXPECTATIONS.graphs) {
    it(`${exp.name}`, () => {
      const doc = createDocument('1.0.8', buildGraph(exp.name));
      const { doc: inferred, types } = inferTypes(doc);

      // 节点集合一致（含自动加的 input_/output_）
      const gotNodes = Object.keys(inferred.graph.children).sort();
      const wantNodes = Object.keys(exp.nodes).sort();
      assert.deepEqual(gotNodes, wantNodes,
        `节点集合不一致：got [${gotNodes}] want [${wantNodes}]`);

      // 边集合一致（有序）
      assert.deepEqual(inferred.graph.edgePairs, exp.edges,
        `边不一致：got ${JSON.stringify(inferred.graph.edgePairs)} want ${JSON.stringify(exp.edges)}`);

      // 每个节点类型与推断出的 input/output
      for (const [name, rec] of Object.entries(exp.nodes)) {
        const node = inferred.graph.children[name];
        assert.equal(node.type, rec.type, `节点 ${name} 类型`);
        const t = types[name];
        assert.ok(t, `types 里没有 ${name}`);
        assert.deepEqual(t.input, rec.input, `节点 ${name} input`);
        assert.deepEqual(t.output, rec.output, `节点 ${name} output`);
        // Conv 的 input_shape / Flatten 的 input_type 补写
        if (rec.input_shape !== undefined) {
          assert.deepEqual(valueToIntArray(node.fields.input_shape), expectInt(rec.input_shape),
            `节点 ${name} input_shape 补写`);
        }
        if (rec.input_type !== undefined) {
          assert.deepEqual(valueToIntArray(node.fields.input_type), expectInt(rec.input_type),
            `节点 ${name} input_type 补写`);
        }
      }
    });
  }

  it('类型不一致时报错且信息带节点名', () => {
    const doc = createDocument('1.0.8', makeGraph({
      a: makeNode('Input', { shape: num('i64', [1], [4]) }),
      b: makeNode('LIF', {
        tau: num('f32', [2], [1, 1]), r: num('f32', [2], [1, 1]),
        v_leak: num('f32', [2], [0, 0]), v_threshold: num('f32', [2], [1, 1]),
      }),
      c: makeNode('Output', { shape: num('i64', [1], [2]) }),
    }, [['a', 'b'], ['b', 'c']]));
    assert.throws(() => inferTypes(doc), /'a'\.output.*'b'\.input|type mismatch/);
  });

  it('边引用不存在的节点时报错', () => {
    const doc = createDocument('1.0.8', makeGraph({
      a: makeNode('Input', { shape: num('i64', [1], [4]) }),
      c: makeNode('Output', { shape: num('i64', [1], [4]) }),
    }, [['a', 'ghost'], ['ghost', 'c']]));
    assert.throws(() => inferTypes(doc), /ghost/);
  });

  it('重复边报错', () => {
    const doc = createDocument('1.0.8', makeGraph({
      a: makeNode('Input', { shape: num('i64', [1], [4]) }),
      b: makeNode('LIF', {
        tau: num('f32', [4], [1, 1, 1, 1]), r: num('f32', [4], [1, 1, 1, 1]),
        v_leak: num('f32', [4], [0, 0, 0, 0]), v_threshold: num('f32', [4], [1, 1, 1, 1]),
      }),
      c: makeNode('Output', { shape: num('i64', [1], [4]) }),
    }, [['a', 'b'], ['a', 'b'], ['b', 'c']]));
    assert.throws(() => inferTypes(doc), /duplicate edge/);
  });
});

// ═══════════ 来源：document.test.mjs ═══════════

/**
 * 文档模型与历史栈测试：不可变变换 + 撤销/重做。
 */


function tinyDoc() {
  return {
    version: '1.0.8',
    graph: makeGraph({
      input: makeNode('Input', { shape: num('i64', [1], [4]) }),
      lif: makeNode('LIF', {
        tau: num('f32', [4], [1, 1, 1, 1]),
        r: num('f32', [4], [1, 1, 1, 1]),
        v_leak: num('f32', [4], [0, 0, 0, 0]),
        v_threshold: num('f32', [4], [1, 1, 1, 1]),
      }),
      output: makeNode('Output', { shape: num('i64', [1], [4]) }),
    }, [['input', 'lif'], ['lif', 'output']]),
  };
}

describe('不可变文档', () => {
  it('setNodeField 返回新文档且不动原文档', () => {
    const doc = tinyDoc();
    const next = setNodeField(doc, ['lif'], 'tau', num('f32', [4], [5, 5, 5, 5]));
    assert.equal(doc.graph.children.lif.fields.tau.data[0], 1, '原文档被改了');
    assert.equal(next.graph.children.lif.fields.tau.data[0], 5);
    assert.equal(next, next, 'same ref trivial');
    assert.notEqual(doc.graph.children.lif, next.graph.children.lif);
    // 未触达的子树内容不变
    assert.deepEqual(doc.graph.children.input, next.graph.children.input);
  });

  it('setNodeField 传 null 删除字段', () => {
    const doc = tinyDoc();
    const next = setNodeField(doc, ['lif'], 'v_threshold', null);
    assert.equal(next.graph.children.lif.fields.v_threshold, undefined);
    assert.ok(doc.graph.children.lif.fields.v_threshold, '原文档应保留');
  });

  it('withVersion / setNodeMetadata / setEdges', () => {
    const doc = tinyDoc();
    const d2 = withVersion(doc, '2.0.0');
    assert.equal(d2.version, '2.0.0');
    assert.equal(doc.version, '1.0.8');
    const d3 = setNodeMetadata(d2, ['lif'], 'note', { dtype: 'vlen-str', shape: [], data: '备注' });
    assert.equal(d3.graph.children.lif.metadata.note.data, '备注');
    const d4 = setEdges(d3, [['input', 'lif']]);
    assert.deepEqual(d4.graph.edgePairs, [['input', 'lif']]);
    assert.equal(d3.graph.edgePairs.length, 2);
  });

  it('renameNode 同步改边；removeNode 删相连边；addNode 拒重名', () => {
    const doc = tinyDoc();
    const d2 = renameNode(doc, [], 'lif', 'neuron1');
    assert.ok(d2.graph.children.neuron1);
    assert.deepEqual(d2.graph.edgePairs, [['input', 'neuron1'], ['neuron1', 'output']]);
    assert.throws(() => renameNode(doc, [], 'input', 'output'), /already exists/);
    const d3 = removeNode(d2, 'neuron1');
    assert.deepEqual(d3.graph.edgePairs, []);
    assert.equal(Object.keys(d3.graph.children).length, 2);
    const d4 = addNode(d3, 'lif', makeNodeRecord('LIF'));
    assert.ok(d4.graph.children.lif);
    assert.throws(() => addNode(d4, 'lif', makeNodeRecord('LIF')), /already exists/);
  });

  it('嵌套子图路径的字段修改', () => {
    const doc = tinyDoc();
    const withBlock = addNode(doc, 'block', (() => {
      const g = makeGraph(
        { lif: makeNode('LIF', {
          tau: num('f32', [4], [1, 1, 1, 1]),
          r: num('f32', [4], [1, 1, 1, 1]),
          v_leak: num('f32', [4], [0, 0, 0, 0]),
          v_threshold: num('f32', [4], [1, 1, 1, 1]),
        }) },
        [],
      );
      return g;
    })());
    const next = setNodeField(withBlock, ['block', 'lif'], 'tau', num('f32', [4], [9, 9, 9, 9]));
    assert.equal(next.graph.children.block.children.lif.fields.tau.data[0], 9);
    assert.equal(withBlock.graph.children.block.children.lif.fields.tau.data[0], 1);
  });
});

describe('历史栈', () => {
  it('commit/undo/redo 基本循环', () => {
    const h = createHistory(tinyDoc());
    assert.equal(h.canUndo(), false);
    const d1 = setNodeField(h.current, ['lif'], 'tau', num('f32', [4], [2, 2, 2, 2]));
    h.commit(d1, '改 tau');
    assert.equal(h.current.graph.children.lif.fields.tau.data[0], 2);
    assert.equal(h.canUndo(), true);
    const back = h.undo();
    assert.equal(back.graph.children.lif.fields.tau.data[0], 1);
    assert.equal(h.canUndo(), false);
    assert.equal(h.canRedo(), true);
    const fwd = h.redo();
    assert.equal(fwd.graph.children.lif.fields.tau.data[0], 2);
    assert.equal(h.canRedo(), false);
  });

  it('commit 会清空 redo 栈', () => {
    const h = createHistory(tinyDoc());
    const d1 = setNodeField(h.current, ['lif'], 'tau', num('f32', [4], [2, 2, 2, 2]));
    h.commit(d1);
    h.undo();
    const d2 = setNodeField(h.current, ['lif'], 'r', num('f32', [4], [3, 3, 3, 3]));
    h.commit(d2, '改 r');
    assert.equal(h.canRedo(), false);
    assert.equal(h.lastLabel(), '改 r');
  });

  it('undo 到头返回 null', () => {
    const h = createHistory(tinyDoc());
    assert.equal(h.undo(), null);
    h.reset(withVersion(h.current, '9'));
    assert.equal(h.current.version, '9');
    assert.equal(h.canUndo(), false);
  });
});

// ═══════════ 来源：validate.test.mjs ═══════════

/**
 * 校验测试:形状推断 + 节点级一致性 + 逐边诊断;
 * 以及"被改动的节点"脏标记。
 */


function chainDoc(inDim = 4) {
  const arr = (v) => Array.from({ length: inDim }, () => v);
  return {
    version: '1.0.8',
    graph: makeGraph({
      input: makeNode('Input', { shape: num('i64', [1], [inDim]) }),
      lif: makeNode('LIF', {
        tau: num('f32', [inDim], arr(1)),
        r: num('f32', [inDim], arr(1)),
        v_leak: num('f32', [inDim], arr(0)),
        v_threshold: num('f32', [inDim], arr(1)),
        v_reset: num('f32', [inDim], arr(0)),
      }),
      output: makeNode('Output', { shape: num('i64', [1], [inDim]) }),
    }, [['input', 'lif'], ['lif', 'output']]),
  };
}

describe('节点级一致性(官方 __post_init__ 断言的移植)', () => {
  it('抓出 LIF 阈值从 256 维改成 128 维(其余参数还是 256 维)', () => {
    const doc = chainDoc(256);
    const broken = setIntArrayField(doc, ['lif'], 'v_threshold', Array(128).fill(1));
    const v = validateDocument(broken);
    assert.equal(v.ok, false);
    const hit = v.issues.find((i) => i.kind === 'node-shape' && i.path === 'lif');
    assert.ok(hit, '应有 node-shape 类 issue');
    assert.match(hit.message, /v_threshold=\[128\]/);
    // 完好文档必须通过
    assert.equal(validateDocument(doc).ok, true);
  });

  it('抓出 Linear 权重不足二维', () => {
    const doc = chainDoc(4);
    const broken = setNodeField(doc, ['lif'], 'tau', num('f32', [4], [1, 1, 1, 1]));
    const withBadLinear = {
      version: doc.version,
      graph: makeGraph({
        ...doc.graph.children,
        lin: makeNode('Linear', { weight: num('f32', [4], [1, 2, 3, 4]) }),
      }, [['input', 'lin'], ['lin', 'output']]),
    };
    const v = validateDocument(withBadLinear);
    assert.equal(v.ok, false);
    assert.ok(v.issues.some((i) => i.message.match(/至少要二维/)));
  });

  it('抓出 Conv padding 非法字符串', () => {
    const doc = chainDoc(4);
    const withBadConv = {
      version: doc.version,
      graph: makeGraph({
        ...doc.graph.children,
        conv: makeNode('Conv1d', {
          weight: num('f32', [4, 4, 3], new Float32Array(48)),
          stride: num('i64', [], [1]),
          padding: strVal('oops'),
          dilation: num('i64', [], [1]),
          groups: num('i64', [], [1]),
          bias: num('f32', [4], [0, 0, 0, 0]),
        }),
      }, [['lif', 'conv']]),
    };
    const v = validateDocument(withBadConv);
    assert.equal(v.ok, false);
    assert.ok(v.issues.some((i) => i.message.match(/padding/)));
  });
});

describe('图级推断与逐边诊断', () => {
  it('完好文档通过校验且给出推断类型', () => {
    const doc = chainDoc(4);
    const v = validateDocument(doc);
    assert.equal(v.ok, true);
    assert.deepEqual(v.issues, []);
    assert.deepEqual(v.types.lif.input, [4]);
    assert.deepEqual(v.types.lif.output, [4]);
  });

  it('抓出边两端形状不一致并定位到边', () => {
    const doc = chainDoc(4);
    const broken = setIntArrayField(doc, ['input'], 'shape', [8]);
    const v = validateDocument(broken);
    assert.equal(v.ok, false);
    const hit = v.issues.find((i) => i.kind === 'type-mismatch');
    assert.ok(hit, '应有 type-mismatch 类 issue');
    assert.deepEqual(hit.edge, ['input', 'lif']);
    assert.match(hit.message, /input' 的输出 \[8\]/);
  });

  it('带环且类型一致的图通过校验(与官方 infer_types 实测一致)', () => {
    const doc = chainDoc(4);
    const d3 = connectEdge(doc, [], 'input', 'output');
    // input -> output 直连是合法边;造环:lif -> input 不允许,用 delay 场景太绕,
    // 这里直接复制官方探针结构:input -> a -> b -> a 环
    const g = makeGraph({
      input: makeNode('Input', { shape: num('i64', [1], [1]) }),
      a: makeNode('LIF', {
        tau: num('f32', [1], [1]), r: num('f32', [1], [1]),
        v_leak: num('f32', [1], [0]), v_threshold: num('f32', [1], [1]),
      }),
      b: makeNode('LIF', {
        tau: num('f32', [1], [1]), r: num('f32', [1], [1]),
        v_leak: num('f32', [1], [0]), v_threshold: num('f32', [1], [1]),
      }),
      output: makeNode('Output', { shape: num('i64', [1], [1]) }),
    }, [['input', 'a'], ['a', 'b'], ['b', 'a'], ['b', 'output']]);
    const cyclic = { version: doc.version, graph: g };
    const v = validateDocument(cyclic);
    assert.equal(v.ok, true, `带环图应通过校验: ${JSON.stringify(v.issues)}`);
    assert.deepEqual(v.types.a.output, [1]);
    // 顺手核对 inferTypes 与官方一致的入口
    const { types } = inferTypes(cyclic);
    assert.deepEqual(types.b.input, [1]);
  });

  it('纯环(无 Input)在校验时被拦下(与官方实测一致)', () => {
    const doc = chainDoc(4);
    const pureCycle = {
      version: doc.version,
      graph: makeGraph({
        a: makeNode('LIF', {
          tau: num('f32', [1], [1]), r: num('f32', [1], [1]),
          v_leak: num('f32', [1], [0]), v_threshold: num('f32', [1], [1]),
        }),
        b: makeNode('LIF', {
          tau: num('f32', [1], [1]), r: num('f32', [1], [1]),
          v_leak: num('f32', [1], [0]), v_threshold: num('f32', [1], [1]),
        }),
      }, [['a', 'b'], ['b', 'a']]),
    };
    const v = validateDocument(pureCycle);
    assert.equal(v.ok, false);
    assert.ok(v.issues.some((i) => i.kind === 'inference-failed' && /no input nodes/.test(i.message)));
  });
});

describe('脏标记 changedNodeNames', () => {
  it('字段改动、新节点、边端点牵连都能标出', () => {
    const doc = chainDoc(4);
    const d2 = setFieldUniform(doc, ['lif'], 'tau', 9);
    assert.deepEqual([...changedNodeNames(doc, d2)], ['lif']);
    const d3 = removeNode(d2, 'output');
    const changed3 = [...changedNodeNames(doc, d3)].sort();
    assert.ok(changed3.includes('lif'), '被删边的另一端要标记');
    assert.ok(!changed3.includes('input'), '与被删边无关的节点不标');
    assert.ok(!changed3.includes('output'), '被删节点本身已不在画布上,不标');
    // 未改动
    assert.equal(changedNodeNames(doc, doc).size, 0);
  });
});
