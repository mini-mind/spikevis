/**
 * 应用壳测试（Q1 清理合并）：文件路由 + 品牌守卫 + i18n 对齐。
 * 来源（按节顺序）：fileRouter.test.mjs + brand.test.mjs + i18nParity.test.mjs
 * 无改名、无去重。
 * 用例与断言自旧文件逐字保留（含输出产物路径）；import 按模块并集去重。
 */



import { describe, it, test } from 'node:test';
import assert from 'node:assert/strict';
import { ROUTE_EDITOR, ROUTE_NWB, ROUTE_EDF, ROUTE_SNIFF, extensionOf, routeByExtension, routeBySniff, resolveTarget } from '../src/io/fileRouter.js';
import { GLOBAL_KEYS, ROUTE_KEYS, KEY_GROUPS, ACTION_IDS, ACTION_DESC_KEYS, normalizeCombo, displayCombo, keyComboOf, shiftComboFromCode, keyComboCandidates } from '../src/io/keymaps.js';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dict as zhDict } from '../src/i18n/locales/zh.js';
import { dict as enDict } from '../src/i18n/locales/en.js';


// ═══════════ 来源：fileRouter.test.mjs ═══════════

/**
 * 文件类型路由纯函数单元测试（自动识别轮）：src/io/fileRouter.js 零依赖，裸 import。
 * 覆盖任务书两类：扩展名映射、嗅探结果映射（嗅探本身 mock 成普通对象，
 * 不测真实 h5wasm——真实嗅探路径由生产构建 + headless Chrome 冒烟覆盖）。
 */


describe('route 常量取值（泛化轮锁定）', () => {
  it('两条现有线的 route 值：editor / nwb', () => {
    assert.equal(ROUTE_EDITOR, 'editor');
    assert.equal(ROUTE_NWB, 'nwb');
  });

  it('嗅探中间裁决值 sniff', () => {
    assert.equal(ROUTE_SNIFF, 'sniff');
  });

  it('EDF 线常量已预留且取值独立（不与现有线撞值）', () => {
    assert.equal(ROUTE_EDF, 'edf');
    assert.notEqual(ROUTE_EDF, ROUTE_NWB);
    assert.notEqual(ROUTE_EDF, ROUTE_EDITOR);
    assert.notEqual(ROUTE_EDF, ROUTE_SNIFF);
  });

  it('.onnx -> editor（P4 交付物 B 加行：转换成 NIR 文档后走编辑器既有管线）', () => {
    assert.equal(routeByExtension('model.onnx'), ROUTE_EDITOR);
    assert.equal(routeByExtension('MODEL.ONNX'), ROUTE_EDITOR);
    assert.deepEqual(resolveTarget('a.onnx', { hdf5: true, isNwbLike: true }), { target: ROUTE_EDITOR, bySniff: false });
  });
});

describe('extensionOf 扩展名提取', () => {
  it('普通文件名取小写扩展名', () => {
    assert.equal(extensionOf('model.nir'), 'nir');
    assert.equal(extensionOf('SUB-1_SES-2.NWB'), 'nwb');
    assert.equal(extensionOf('data.H5'), 'h5');
  });

  it('无扩展名 / 裸点 / 点结尾返回空串', () => {
    assert.equal(extensionOf('README'), '');
    assert.equal(extensionOf('.hidden'), ''); // 隐藏文件：点前没有名字
    assert.equal(extensionOf('name.'), '');
    assert.equal(extensionOf(''), '');
  });

  it('取最后一段的扩展名，路径分隔符不算扩展名', () => {
    assert.equal(extensionOf('dir.nwb/name'), '');
    assert.equal(extensionOf('a/b/c/model.NIR'), 'nir');
    assert.equal(extensionOf('win\\path\\file.json'), 'json');
  });

  it('非字符串返回空串', () => {
    assert.equal(extensionOf(null), '');
    assert.equal(extensionOf(undefined), '');
    assert.equal(extensionOf(123), '');
  });
});

describe('routeByExtension 扩展名映射', () => {
  it('.nwb -> data', () => {
    assert.equal(routeByExtension('sub-X_ses-Y.nwb'), ROUTE_NWB);
    assert.equal(routeByExtension('FILE.NWB'), ROUTE_NWB);
  });

  it('.nir -> editor', () => {
    assert.equal(routeByExtension('model.nir'), ROUTE_EDITOR);
    assert.equal(routeByExtension('MODEL.NIR'), ROUTE_EDITOR);
  });

  it('.json 不再定向路由（R1 移除 JSON 模型格式）：走嗅探兜底', () => {
    assert.equal(routeByExtension('model.json'), ROUTE_SNIFF);
    assert.equal(routeByExtension('view.JSON'), ROUTE_SNIFF);
  });

  it('.edf / .bdf / .rec -> edf（EEG 视图；.rec 是 EDF 传统扩展名，P4 加行）', () => {
    assert.equal(routeByExtension('recording.edf'), ROUTE_EDF);
    assert.equal(routeByExtension('sleep.BDF'), ROUTE_EDF);
    assert.equal(routeByExtension('calib.rec'), ROUTE_EDF);
  });

  it('.h5 / .hdf5 -> 需内容嗅探', () => {
    assert.equal(routeByExtension('a.h5'), ROUTE_SNIFF);
    assert.equal(routeByExtension('a.hdf5'), ROUTE_SNIFF);
    assert.equal(routeByExtension('a.HDF5'), ROUTE_SNIFF);
  });

  it('未知扩展名与无扩展名 -> 需内容嗅探', () => {
    assert.equal(routeByExtension('archive.zip'), ROUTE_SNIFF);
    assert.equal(routeByExtension('noext'), ROUTE_SNIFF);
    assert.equal(routeByExtension(''), ROUTE_SNIFF);
  });
});

describe('routeBySniff 嗅探结果映射（嗅探 mock，不测真实 h5wasm）', () => {
  it('HDF5 且根级含 /units 组 -> data', () => {
    assert.equal(routeBySniff({ hdf5: true, isNwbLike: true }), ROUTE_NWB);
  });

  it('HDF5 且根级只含 /general 组 -> data（NWB 标记二选一即可）', () => {
    // general 组单独出现也按 NWB 走：路由层只认 isNwbLike 布尔（worker 侧
    // 对 units / general 任一组置位），这里锁的是"单一布尔即可判 data"的契约
    assert.equal(routeBySniff({ hdf5: true, isNwbLike: true, marker: 'general' }), ROUTE_NWB);
  });

  it('HDF5 但无 NWB 标记组（纯 NIR 类 HDF5）-> editor', () => {
    assert.equal(routeBySniff({ hdf5: true, isNwbLike: false }), ROUTE_EDITOR);
  });

  it('不是 HDF5 -> editor（上层按 NIR 试读）', () => {
    assert.equal(routeBySniff({ hdf5: false, isNwbLike: false }), ROUTE_EDITOR);
  });

  it('worker 起不来等基础设施故障（hdf5:false + detail）-> editor', () => {
    assert.equal(routeBySniff({ hdf5: false, isNwbLike: false, detail: 'worker 内部错误' }), ROUTE_EDITOR);
  });

  it('结果缺字段 / null / 非对象 -> editor（缺证不判 data）', () => {
    assert.equal(routeBySniff({}), ROUTE_EDITOR);
    assert.equal(routeBySniff({ hdf5: true }), ROUTE_EDITOR);
    assert.equal(routeBySniff({ isNwbLike: true }), ROUTE_EDITOR);
    assert.equal(routeBySniff(null), ROUTE_EDITOR);
    assert.equal(routeBySniff(undefined), ROUTE_EDITOR);
    assert.equal(routeBySniff('hdf5'), ROUTE_EDITOR);
  });
});

describe('resolveTarget 组合裁决（扩展名 + mock 嗅探）', () => {
  it('扩展名能定就不嗅探：bySniff=false（.json 例外：R1 起走嗅探兜底）', () => {
    assert.deepEqual(resolveTarget('a.nwb'), { target: ROUTE_NWB, bySniff: false });
    assert.deepEqual(resolveTarget('a.nir'), { target: ROUTE_EDITOR, bySniff: false });
    assert.deepEqual(resolveTarget('a.json'), { target: ROUTE_SNIFF, bySniff: true });
    assert.deepEqual(resolveTarget('a.edf'), { target: ROUTE_EDF, bySniff: false });
  });

  it('扩展名明确的 EDF 文件忽略多余的嗅探结果（扩展名优先）', () => {
    assert.deepEqual(resolveTarget('a.bdf', { hdf5: true, isNwbLike: true }), { target: ROUTE_EDF, bySniff: false });
    assert.deepEqual(resolveTarget('a.rec', { hdf5: false, isNwbLike: false }), { target: ROUTE_EDF, bySniff: false });
  });

  it('嗅探类扩展名且无结果 -> 提示先去嗅探', () => {
    assert.deepEqual(resolveTarget('a.h5'), { target: ROUTE_SNIFF, bySniff: true });
    assert.deepEqual(resolveTarget('a.hdf5', null), { target: ROUTE_SNIFF, bySniff: true });
  });

  it('嗅探类扩展名带结果 -> 按嗅探映射，bySniff=true', () => {
    assert.deepEqual(resolveTarget('a.h5', { hdf5: true, isNwbLike: true }), { target: ROUTE_NWB, bySniff: true });
    assert.deepEqual(resolveTarget('a.hdf5', { hdf5: true, isNwbLike: false }), { target: ROUTE_EDITOR, bySniff: true });
    assert.deepEqual(resolveTarget('weird.xyz', { hdf5: false, isNwbLike: false }), { target: ROUTE_EDITOR, bySniff: true });
  });

  it('扩展名明确的文件忽略多余的嗅探结果（扩展名优先；.json 例外：R1 起由嗅探裁决）', () => {
    assert.deepEqual(resolveTarget('a.nwb', { hdf5: false, isNwbLike: false }), { target: ROUTE_NWB, bySniff: false });
    assert.deepEqual(resolveTarget('a.json', { hdf5: false, isNwbLike: false }), { target: ROUTE_EDITOR, bySniff: true });
  });
});

// ═══════════ 来源：brand.test.mjs ═══════════

/**
 * 品牌统一自查（品牌统一轮新增）：
 *  1. 产品名 = Spike Vis：index.html 静态标题、两份字典的 app.title、AboutDialog 的 h2 + 副标题 key；
 *  2. 旧产品名零残留（用户可见的品牌位置范围抽查）；
 *  3. 图标：logo.svg 是 spike 波形（无旧节点圆圈图案，currentColor + 2.5 线宽）；
 *     favicon.svg 写死深底亮线；index.html 的 svg 图标声明在前、ico 回退保留。
 *  NIR/NWB 只允许作为格式/模式词出现，本测试只管产品名位置，不扫格式词。
 */


const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const read = (p) => readFileSync(join(ROOT, p), 'utf8');

test('产品名：index.html 静态标题与两份字典 app.title 都是 Spike Vis', () => {
  assert.match(read('index.html'), /<title>Spike Vis<\/title>/);
  assert.equal(zhDict.app.title, 'Spike Vis');
  assert.equal(enDict.app.title, 'Spike Vis');
});

test('产品名：DocsDialog 关于标签 h2 是 Spike Vis 且副标题 key 双语齐全', () => {
  const vue = read('src/components/DocsDialog.vue');
  assert.match(vue, /<h2>Spike Vis<\/h2>/);
  assert.match(vue, /t\('about\.subtitle'\)/);
  assert.equal(typeof zhDict.about.subtitle, 'string');
  assert.equal(typeof enDict.about.subtitle, 'string');
});

test('旧产品名零残留（用户可见品牌位置抽查）', () => {
  const files = [
    'index.html',
    'package.json',
    'src/App.vue',
    'src/components/AppTopBar.vue',
    'src/components/DocsDialog.vue',
    'src/components/home/HomeView.vue',
    'src/i18n/locales/zh.js',
    'src/i18n/locales/en.js',
  ];
  for (const f of files) {
    const text = read(f);
    assert.ok(!text.includes('NIR Visualizer'), `${f} 还有 NIR Visualizer`);
    assert.ok(!text.includes('NIR Model Visualizer'), `${f} 还有 NIR Model Visualizer`);
    assert.ok(!text.includes('NIR模型可视化工具'), `${f} 还有 NIR模型可视化工具`);
  }
  assert.equal(JSON.parse(read('package.json')).name, 'spikevis');
});

test('空态品牌字：两个视图的空态都是 Spike + Vis，无独立 VIS/NIR 字块', () => {
  const canvas = read('src/components/editor/NetworkCanvas.vue');
  assert.match(canvas, /<span class="logo-text">Spike<\/span>/);
  assert.match(canvas, /<span class="logo-text">Vis<\/span>/);
  assert.ok(!/>VIS</.test(canvas), 'NetworkCanvas 空态还有独立 VIS 字块');
  assert.ok(!/>NIR</.test(canvas), 'NetworkCanvas 空态还有独立 NIR 字块');
  const dataView = read('src/components/nwb/NwbView.vue');
  assert.match(dataView, /<span class="dv-logo-text">Spike<\/span>/);
  assert.match(dataView, /<span class="dv-logo-text">Vis<\/span>/);
  assert.ok(!/>DATA</.test(dataView), 'DataView 空态还有独立 DATA 字块');
});

test('空态格式卡（P5）：两个数据视图挂"支持的格式"卡，且无独立 VIS/NIR/DATA 字块', () => {
  // 格式卡走 i18n（formats.list 一整串，格式名不做独立字块），两个视图各一份（dv-/ev- 前缀）
  for (const [f, cls] of [
    ['src/components/nwb/NwbView.vue', 'dv'],
    ['src/components/eeg/EegView.vue', 'ev'],
  ]) {
    const vue = read(f);
    assert.match(vue, /t\('formats\.title'\)/, `${f} 缺格式卡标题`);
    assert.match(vue, /t\('formats\.list'\)/, `${f} 缺已支持格式行`);
    assert.match(vue, /t\('formats\.plannedTag'\)/, `${f} 缺"开发中"标注`);
    assert.match(vue, new RegExp(`<span class="${cls}-logo-text">Spike</span>`), `${f} 空态品牌字缺失`);
    assert.match(vue, new RegExp(`<span class="${cls}-logo-text">Vis</span>`), `${f} 空态品牌字缺失`);
    assert.ok(!/>VIS</.test(vue), `${f} 还有独立 VIS 字块`);
    assert.ok(!/>NIR</.test(vue), `${f} 还有独立 NIR 字块`);
    assert.ok(!/>DATA</.test(vue), `${f} 还有独立 DATA 字块`);
  }
  // 两份字典的格式串一致且双语齐全（格式名语言中立，标题/标签/说明各按语言翻译）
  assert.equal(zhDict.formats.list, enDict.formats.list);
  assert.equal(zhDict.formats.planned, enDict.formats.planned);
});

test('图标：logo.svg 是 spike 波形（无旧节点圆圈，currentColor + 2.5 线宽）', () => {
  const svg = read('public/logo.svg');
  assert.ok(!svg.includes('<circle'), 'logo.svg 还有旧的节点圆圈图案');
  assert.match(svg, /stroke="currentColor"/);
  assert.match(svg, /stroke-width="2\.5"/);
});

test('图标：favicon.svg 写死深底亮线，index.html svg 图标在前 + ico 回退', () => {
  const svg = read('public/favicon.svg');
  assert.match(svg, /#171718/);
  assert.match(svg, /#38bdf8/);
  const html = read('index.html');
  const svgPos = html.indexOf('rel="icon" type="image/svg+xml"');
  const icoPos = html.indexOf('rel="icon" type="image/x-icon"');
  assert.ok(svgPos !== -1, '缺 svg 图标声明');
  assert.ok(icoPos !== -1, '缺 ico 回退声明');
  assert.ok(svgPos < icoPos, 'svg 图标声明必须在 ico 之前');
});

test('文档弹窗：组件存在、许可义务文本在位、顶栏挂了文档入口', () => {
  const docsVue = read('src/components/DocsDialog.vue');
  assert.match(docsVue, /name: 'DocsDialog'/);
  assert.match(docsVue, /docs\.privacy/);
  // 六标签都在组件里（快速上手/EEG/NWB/NIR/ONNX/关于与许可）
  assert.match(docsVue, /docs\.quickTitle|docs\.tabQuick/);
  assert.match(docsVue, /t\('docs\./);
  // 许可义务：h5wasm NIST 声明与 HDF5 版权文本来自 licenses.js 且随弹窗保留
  assert.match(docsVue, /nistNotice/);
  assert.match(docsVue, /hdf5Notice/);
  // R1：汉堡菜单（FunctionMenu.vue）删除，文档入口由顶栏通用区承担
  const topBarVue = read('src/components/AppTopBar.vue');
  assert.match(topBarVue, /t\('menu\.docs'\)/);
  assert.match(topBarVue, /show-docs/);
});

// ═══════════ 来源：keymaps（R2 快捷键体系） ═══════════

/**
 * 键位表自查（R2 新增）：
 *  1. 组合键规范化稳定（大小写与修饰键顺序不敏感、幂等）；
 *  2. 同 route（含全局组）内规范化后键位无重复（键位表无冲突）；
 *  3. 浏览器红线键永不绑定（Ctrl+T / Ctrl+W / Ctrl+N，含 meta 变体视角）；
 *  4. 所有语义 id 在白名单内，且每个 id 都有双语文案 key（快捷键总表展示面）；
 *  5. 展示键帽与分派查表同源（displayCombo 与 normalizeCombo 可逆、DocsDialog 直接渲染 KEY_GROUPS）；
 *  6. 事件 -> 组合键的关键口径（键帽字符匹配、Ctrl 与 Meta 合并、Shift+数字的键帽回退）。
 */

/** 按点路径查字典（与 i18n lookup 同口径；测试本地实现，不 import vue 侧模块） */
function dictGet(dictObj, key) {
  let cur = dictObj;
  for (const p of key.split('.')) {
    if (cur === undefined || cur === null) return undefined;
    cur = cur[p];
  }
  return cur;
}

describe('键位表（R2 快捷键体系）', () => {
  it('组合键规范化：大小写与修饰键顺序不敏感，幂等', () => {
    assert.equal(normalizeCombo('Ctrl+S'), 'ctrl+s');
    assert.equal(normalizeCombo('shift+ctrl+Z'), 'ctrl+shift+z');
    assert.equal(normalizeCombo('ArrowLeft'), 'arrowleft');
    assert.equal(normalizeCombo('CTRL+SHIFT+ARROWLEFT'), 'ctrl+shift+arrowleft');
    // 幂等：键位表里的键都是规范化形态，再规范一次不变
    for (const group of KEY_GROUPS) {
      for (const combo of Object.keys(group.combos)) {
        assert.equal(normalizeCombo(combo), combo, `${group.id} 组的键 ${combo} 不是规范化形态`);
      }
    }
  });

  it('键位表无冲突：同 route（含全局组）内规范化后键不重复', () => {
    for (const group of KEY_GROUPS) {
      const seen = new Set();
      for (const combo of Object.keys(group.combos)) {
        const norm = normalizeCombo(combo);
        assert.ok(!seen.has(norm), `${group.id} 组内键 ${combo} 规范化后重复`);
        seen.add(norm);
      }
    }
  });

  it('全局键与 route 键的分派视图一致（GLOBAL_KEYS/ROUTE_KEYS 派生自 KEY_GROUPS）', () => {
    assert.deepEqual(new Set(Object.keys(GLOBAL_KEYS)), new Set(Object.keys(KEY_GROUPS[0].combos)));
    assert.equal(Object.keys(GLOBAL_KEYS).length, 4);
    assert.deepEqual(new Set(Object.keys(ROUTE_KEYS)), new Set(['editor', 'edf', 'nwb']));
    for (const [routeName, combos] of Object.entries(ROUTE_KEYS)) {
      const group = KEY_GROUPS.find((g) => g.id === routeName);
      assert.ok(group, `ROUTE_KEYS.${routeName} 在 KEY_GROUPS 没有对应组`);
      assert.deepEqual(combos, group.combos);
    }
  });

  it('浏览器红线键永不绑定：Ctrl+T / Ctrl+W / Ctrl+N 不出现在任何组', () => {
    const forbidden = new Set(['ctrl+t', 'ctrl+w', 'ctrl+n']);
    for (const group of KEY_GROUPS) {
      for (const combo of Object.keys(group.combos)) {
        assert.ok(!forbidden.has(normalizeCombo(combo)), `${group.id} 组绑定了浏览器保留键 ${combo}`);
      }
    }
  });

  it('所有语义 id 在白名单内，且每个 id 都有文案 key', () => {
    for (const group of KEY_GROUPS) {
      for (const action of Object.values(group.combos)) {
        assert.ok(ACTION_IDS.has(action), `${group.id} 组的未知语义 id: ${action}`);
        assert.ok(ACTION_DESC_KEYS[action], `语义 id ${action} 缺快捷键总表文案 key`);
      }
    }
    // 白名单不膨胀：表里没用到的 id 允许存在（分派 switch 的全集），但文案表不得有孤儿条目
    for (const action of Object.keys(ACTION_DESC_KEYS)) {
      assert.ok(ACTION_IDS.has(action), `文案表里有白名单外的 id: ${action}`);
    }
  });

  it('快捷键总表文案 key 在中英两份字典都存在', () => {
    const keys = [...new Set(Object.values(ACTION_DESC_KEYS))];
    for (const key of keys) {
      assert.equal(typeof dictGet(zhDict, key), 'string', `zh 字典缺 ${key}`);
      assert.equal(typeof dictGet(enDict, key), 'string', `en 字典缺 ${key}`);
    }
    // 分组标题 key 同查（DocsDialog 渲染 group.titleKey）
    for (const group of KEY_GROUPS) {
      assert.equal(typeof dictGet(zhDict, group.titleKey), 'string', `zh 字典缺 ${group.titleKey}`);
      assert.equal(typeof dictGet(enDict, group.titleKey), 'string', `en 字典缺 ${group.titleKey}`);
    }
  });

  it('展示键帽与查表同源：displayCombo 输出与手写预期一致', () => {
    assert.equal(displayCombo('ctrl+s'), 'Ctrl+S');
    assert.equal(displayCombo('shift+arrowleft'), 'Shift+←');
    assert.equal(displayCombo('ctrl+shift+z'), 'Ctrl+Shift+Z');
    assert.equal(displayCombo('?'), '?');
    assert.equal(displayCombo('n'), 'N');
    assert.equal(displayCombo('home'), 'Home');
    // 键帽展示不改变查表：所有组的键经 displayCombo 后仍能回推到原组合键
    const labels = new Set();
    for (const group of KEY_GROUPS) {
      for (const combo of Object.keys(group.combos)) {
        labels.add(displayCombo(combo));
      }
    }
    assert.ok(labels.has('Ctrl+S'));
    assert.ok(labels.has('?'));
  });

  it('事件 -> 组合键口径：键帽字符匹配、Ctrl 与 Meta 合并、Shift 回退候选', () => {
    // 键帽字符匹配（e.key 口径）：Ctrl+S 事件的 e.key 是 's'
    assert.equal(keyComboOf({ key: 's', ctrlKey: true }), 'ctrl+s');
    // Ctrl 与 Meta 合并：Cmd+S 等价 Ctrl+S
    assert.equal(keyComboOf({ key: 's', metaKey: true }), 'ctrl+s');
    // 大写键帽归一：Shift+N -> shift+n（回退候选再去 shift）
    const candidatesN = keyComboCandidates({ key: 'N', shiftKey: true });
    assert.deepEqual(candidatesN, ['shift+n', 'n']);
    // US 布局 Shift+1 的 e.key 是 '!'：主候选查不到表，shiftComboFromCode 兜出 'shift+1'
    assert.equal(shiftComboFromCode({ key: '!', shiftKey: true, code: 'Digit1' }), 'shift+1');
    const candidatesBang = keyComboCandidates({ key: '!', shiftKey: true, code: 'Digit1' });
    // 中间的去 shift 候选 '!' 查不到任何表项，无害
    assert.deepEqual(candidatesBang, ['shift+!', '!', 'shift+1']);
    // Ctrl+Shift+Z 的候选顺序保证先命中"重做"（后面两个后备候选查不到表项，无害）
    assert.deepEqual(
      keyComboCandidates({ key: 'Z', ctrlKey: true, shiftKey: true, code: 'KeyZ' }),
      ['ctrl+shift+z', 'ctrl+z', 'shift+z'],
    );
    // 无修饰普通键
    assert.equal(keyComboOf({ key: 'Escape' }), 'escape');
    assert.equal(keyComboOf({ key: 'ArrowLeft' }), 'arrowleft');
  });

  it('DocsDialog 直接渲染 KEY_GROUPS（快捷键总表是键位表单一事实源的展示面）', () => {
    const vue = read('src/components/DocsDialog.vue');
    assert.match(vue, /KEY_GROUPS/);
    assert.match(vue, /ACTION_DESC_KEYS/);
    assert.match(vue, /displayCombo/);
  });
});

// ═══════════ 来源：i18nParity.test.mjs ═══════════

/**
 * i18n 中英字典自查（B5 工程收尾）：
 *  1. zh 与 en 两份字典的键集合逐层完全一致（新增 key 必须双语齐全，防止单侧漏译）；
 *  2. src/ 里所有字符串字面量形式的 t('key') / tOr('key') 调用，键在两份字典里都存在
 *     （动态拼键与结构化 code 文案不在静态检查范围，由键集合一致性兜底）；
 *  3. 占位符一致性：同一键的 zh/en 模板必须用同一组 {name} 占位符（防止单语漏占位符）。
 */


function keyPaths(obj, prefix = '') {
  const out = [];
  for (const [k, v] of Object.entries(obj)) {
    const p = prefix ? `${prefix}.${k}` : k;
    if (v !== null && typeof v === 'object') out.push(...keyPaths(v, p));
    else out.push(p);
  }
  return out;
}

const zhKeys = keyPaths(zhDict).sort();
const enKeys = keyPaths(enDict).sort();

test('zh 与 en 字典键集合完全一致', () => {
  const onlyZh = zhKeys.filter((k) => !enKeys.includes(k));
  const onlyEn = enKeys.filter((k) => !zhKeys.includes(k));
  assert.deepEqual(onlyZh, [], `只在 zh 里存在的 key: ${onlyZh.join(', ')}`);
  assert.deepEqual(onlyEn, [], `只在 en 里存在的 key: ${onlyEn.join(', ')}`);
});

/** 收集 src/ 下全部 .vue/.js 文本，扫出字符串字面量形式的 t('…') / tOr('…') 调用 */
function collectLiteralKeys() {
  const SRC = join(dirname(fileURLToPath(import.meta.url)), '..', 'src');
  const files = [];
  const walk = (dir) => {
    for (const name of readdirSync(dir)) {
      const fp = join(dir, name);
      if (statSync(fp).isDirectory()) walk(fp);
      else if (/\.(vue|js)$/.test(name) && !/locales/.test(fp)) files.push(fp);
    }
  };
  walk(SRC);
  const used = new Set();
  const re = /\b(?:t|tOr)\(\s*['"`]([A-Za-z][\w.]*)['"`]/g;
  for (const fp of files) {
    const text = readFileSync(fp, 'utf8');
    for (const m of text.matchAll(re)) used.add(m[1]);
  }
  return [...used];
}

test('src/ 里字面量引用的每个 i18n key 在两份字典都存在', () => {
  const known = new Set(zhKeys);
  const missing = collectLiteralKeys().filter((k) => !known.has(k));
  assert.deepEqual(missing, [], `代码引用了字典里不存在的 key: ${missing.join(', ')}`);
});

test('同一 key 的 zh/en 模板占位符集合一致', () => {
  const ph = (s) => [...new Set([...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]))].sort().join(',');
  const bad = [];
  for (const k of zhKeys) {
    const parts = k.split('.');
    let z = zhDict;
    let e = enDict;
    for (const p of parts) { z = z?.[p]; e = e?.[p]; }
    if (typeof z === 'string' && typeof e === 'string' && ph(z) !== ph(e)) {
      bad.push(`${k}: zh{${ph(z)}} en{${ph(e)}}`);
    }
  }
  assert.deepEqual(bad, [], `占位符不一致的 key: ${bad.join('; ')}`);
});
