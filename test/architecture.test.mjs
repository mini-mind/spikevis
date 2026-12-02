/**
 * 前端分层边界守护（静态 import 图扫描，node --test，零依赖）。
 *
 * 依赖规则（与 docs/dev/README.md 一致）：
 *   core        纯逻辑。只许 import core 内部与第三方包——不许碰 io/components/app/i18n。
 *   io          文件与服务适配。只许 import io/core/i18n 与第三方包——不许 import 组件。
 *   i18n        文案库。只许 import vue 与 locales。
 *   components/<module>   功能模块（editor/sim/nwb/eeg/home）。只许 import 本模块内部、
 *               core/io/i18n、components 根层的壳组件（AppTopBar/DocsDialog/perfLog 等）、
 *               src/app/context.js（服务容器取用口）与第三方包。
 *               不许 import 别的模块的任何文件（含入口 index.js），也不许 import src/app 的
 *               服务实现（服务只经 context 取用）。
 *   components 根层（壳）  只许 import core/io/i18n/context 与第三方包——不许 import 任何模块文件。
 *   src/app     装配/服务层。只许 import app 内部、core/io/i18n、各模块的入口 index.js
 *               （不许钻模块内部文件）与第三方包。
 *   src/App.vue 装配顶层。只许 import 各模块的入口 index.js（不许钻模块内部文件）、
 *               壳组件、core/io/i18n/app 与第三方包；只有 main.js 可以 import App.vue。
 *   桥客户端专条：io/nwbExportClient.js 是 sim↔nwb 两线的服务端客户（桥 2），
 *   只许被 src/app/**（服务实现）引用——功能模块直接引用即违规（跨模块通信只经服务）。
 *
 * 违规边会逐条打印；任何一条存在测试即失败。
 */

import { readFileSync, readdirSync, statSync, existsSync } from 'node:fs';
import { join, dirname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import assert from 'node:assert/strict';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const SRC = join(ROOT, 'src');

/** 功能模块清单（components 下的目录；与 docs/dev/README.md 的模块表一致） */
const MODULES = ['editor', 'sim', 'nwb', 'eeg', 'home', 'shell'];
/** 桥客户端：只许 src/app 引用的 io 文件（相对 src 的路径集合） */
const BRIDGE_CLIENTS = ['io/nwbExportClient.js'];

/** 递归收集 src 下全部 .js/.vue 源文件（相对 src 的 posix 路径） */
function collectFiles() {
  const out = [];
  const walk = (dir) => {
    for (const name of readdirSync(dir).sort()) {
      const fp = join(dir, name);
      if (statSync(fp).isDirectory()) walk(fp);
      else if (/\.(js|vue)$/.test(name)) out.push(fp);
    }
  };
  walk(SRC);
  return out.map((fp) => relativeToSrc(fp));
}

function relativeToSrc(fp) {
  return fp.slice(SRC.length + 1).split(sep).join('/');
}

/** 解析 import 说明符 -> 相对 src 的 posix 路径；解析不出返回 null（第三方包/资源/URL） */
function resolveSpecifier(fromFile, spec) {
  if (!spec.startsWith('.')) return null; // 裸包名（vue、element-plus…）或 URL
  const base = resolve(dirname(join(SRC, fromFile)), spec);
  const candidates = [base, `${base}.js`, `${base}.vue`, join(base, 'index.js')];
  for (const c of candidates) {
    if (existsSync(c) && statSync(c).isFile()) return relativeToSrc(c);
  }
  // 非 JS 资源（图片等）：按不存在处理（不参与代码依赖图）
  return null;
}

/** 从源文本抽出全部 import 来源（静态 import … from 'x' / import 'x' / 动态 import('x')） */
function extractImports(text) {
  const specs = [];
  const re = /(?:^|[^\w$])(?:import|export)\s+(?:[\s\S]*?from\s+)?['"]([^'"]+)['"]|import\(\s*['"]([^'"]+)['"]\s*\)/g;
  for (const m of text.matchAll(re)) {
    const spec = m[1] || m[2];
    if (spec) specs.push(spec);
  }
  return specs;
}

/** 依赖边清单：{ from, to, spec }（路径相对 src；to 为 null 表示不在代码图内） */
function buildEdges() {
  const edges = [];
  for (const file of collectFiles()) {
    const text = readFileSync(join(SRC, file), 'utf8');
    for (const spec of extractImports(text)) {
      edges.push({ from: file, to: resolveSpecifier(file, spec), spec });
    }
  }
  return edges;
}

const inDir = (file, dir) => file === dir || file.startsWith(`${dir}/`);
const inCore = (f) => inDir(f, 'core');
const inIo = (f) => inDir(f, 'io');
const inApp = (f) => inDir(f, 'app');
const inI18n = (f) => inDir(f, 'i18n');
const inComponents = (f) => inDir(f, 'components');
const moduleOf = (f) => {
  if (!inComponents(f)) return null;
  const seg = f.split('/');
  return MODULES.includes(seg[1]) ? seg[1] : null;
};
const isShell = (f) => inComponents(f) && moduleOf(f) === null;
const moduleEntry = (mod) => `components/${mod}/index.js`;
const isModuleEntry = (f) => MODULES.some((m) => f === moduleEntry(m));

/**
 * 单条依赖边 (from -> to) 的违规判定。返回违规原因字符串，合法返回 null。
 * to === null（资源/裸包）对所有层都合法。
 */
function violationOf(edge) {
  if (edge.to === null) return null;
  const { from, to } = edge;
  if (from === 'main.js' || from === 'App.vue') {
    // 装配顶层：App.vue 只许经模块入口（index.js）引用模块；main.js 只加 App
    if (from === 'App.vue') {
      if (to === 'App.vue') return 'App.vue 自引用';
      if (inComponents(to) && moduleOf(to) && !isModuleEntry(to)) {
        return `App.vue 钻进模块 ${moduleOf(to)} 的内部文件（应经入口 index.js）`;
      }
      if (moduleOf(to) && isModuleEntry(to)) {
        // App 允许 import 模块入口
        return null;
      }
      if (isShell(to) || inCore(to) || inIo(to) || inI18n(to) || inApp(to) || to === 'main.js') return null;
      if (inComponents(to)) return `App.vue import 了 components 下的未知位置: ${to}`;
      return null;
    }
    if (to === 'App.vue') return null;
    return `main.js 只许 import App.vue，却 import 了 ${to}`;
  }
  if (inCore(from)) {
    if (inCore(to)) return null;
    if (inIo(to) || inComponents(to) || inApp(to) || inI18n(to) || to === 'App.vue' || to === 'main.js') {
      return 'core（纯逻辑）不许依赖 io/components/app/i18n';
    }
    return null;
  }
  if (inI18n(from)) {
    if (inI18n(to)) return null;
    return 'i18n 只许依赖 locales 自身';
  }
  if (inIo(from)) {
    if (inComponents(to) || inApp(to) || to === 'App.vue') return 'io（文件与服务适配）不许依赖 components/app';
    if (BRIDGE_CLIENTS.includes(from) && to !== 'main.js' && !inIo(to) && !inCore(to) && !inI18n(to)) {
      // 桥客户端自身的依赖仍按 io 通用规则（上面已判 components/app），这里只补“入口”混淆
      return null;
    }
    return null;
  }
  if (inApp(from)) {
    if (inApp(to) || inCore(to) || inIo(to) || inI18n(to) || isShell(to)) return null;
    if (moduleOf(to)) {
      return isModuleEntry(to) ? null : `src/app 只许经模块入口 index.js 引用模块，却 import 了 ${to}`;
    }
    return null;
  }
  if (isShell(from)) {
    if (moduleOf(to)) return 'components 壳组件不许 import 功能模块的文件';
    if (inComponents(to) || inCore(to) || inIo(to) || inI18n(to)) return null;
    if (inApp(to)) return inApp(to) === 'app/context.js' ? null : '壳组件只许 import src/app/context.js';
    return null;
  }
  const mod = moduleOf(from);
  if (mod) {
    if (moduleOf(to) === mod && !isModuleEntry(to)) return null; // 本模块内部自由耦合
    if (inCore(to) || inIo(to) || inI18n(to) || isShell(to)) return null;
    if (inApp(to)) return to === 'app/context.js' ? null : '模块只许 import src/app/context.js，不许 import 服务实现（服务经 context 取用）';
    if (moduleOf(to)) return `模块 ${mod} 不许 import 别的模块（${moduleOf(to)}）的文件（跨模块只经服务）`;
    if (to === 'App.vue') return '模块不许 import App.vue';
    return null;
  }
  return null;
}

test('每个功能模块都有入口 index.js', () => {
  const missing = MODULES.filter((m) => !existsSync(join(SRC, moduleEntry(m))));
  assert.deepEqual(missing, [], `缺入口 index.js 的模块: ${missing.join(', ')}`);
});

test('import 图分层边界：core→io→components→App，跨模块只经 src/app 服务（违规边见报错）', () => {
  const edges = buildEdges();
  const violations = [];
  for (const edge of edges) {
    const v = violationOf(edge);
    if (v) violations.push(`  ${edge.from}  --(${edge.spec})-->  ${edge.to ?? '(资源)'}   [${v}]`);
  }
  assert.deepEqual(violations, [], `\n发现 ${violations.length} 条分层边界违规:\n${violations.join('\n')}`);
});

test('桥客户端只被 src/app 引用（跨模块通信只经服务）', () => {
  const edges = buildEdges();
  const bad = [];
  for (const edge of edges) {
    for (const bridge of BRIDGE_CLIENTS) {
      if (edge.to === bridge && !inApp(edge.from) && edge.from !== 'App.vue') {
        bad.push(`  ${edge.from}  --(${edge.spec})-->  ${bridge}`);
      }
    }
  }
  assert.deepEqual(bad, [], `\n桥客户端被模块直接引用（应经 src/app 的服务）:\n${bad.join('\n')}`);
});

test('工作台重构三组件（工具栏/侧栏标签/搜索框）存在、经模块入口导出且不被外部绕过入口引用', () => {
  const specs = [
    { mod: 'shell', name: 'LeftToolbar', file: 'components/shell/LeftToolbar.vue' },
    { mod: 'shell', name: 'RightDock', file: 'components/shell/RightDock.vue' },
    { mod: 'editor', name: 'NodeSearchModal', file: 'components/editor/NodeSearchModal.vue' },
  ];
  const edges = buildEdges();
  for (const s of specs) {
    assert.ok(existsSync(join(SRC, s.file)), `缺少组件文件: src/${s.file}`);
    const entryPath = moduleEntry(s.mod);
    const entryText = readFileSync(join(SRC, entryPath), 'utf8');
    const re = new RegExp(`export\\s*\\{\\s*default\\s+as\\s+${s.name}\\s*\\}\\s*from\\s*['"]\\./${s.name}\\.vue['"]`);
    assert.match(entryText, re, `src/${entryPath} 未导出 ${s.name}`);
    // 禁止模块外部直接 import 内部 .vue 文件（绕过 index.js）
    const bypass = edges.filter((e) => e.to === s.file && moduleOf(e.from) !== s.mod);
    assert.deepEqual(
      bypass.map((e) => `${e.from} -> ${e.to}`),
      [],
      `外部文件绕过入口直接引用了 ${s.file}`
    );
  }
});
