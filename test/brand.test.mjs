/**
 * 品牌统一自查（品牌统一轮新增）：
 *  1. 产品名 = Spike Vis：index.html 静态标题、两份字典的 app.title、AboutDialog 的 h2 + 副标题 key；
 *  2. 旧产品名零残留（用户可见的品牌位置范围抽查）；
 *  3. 图标：logo.svg 是 spike 波形（无旧节点圆圈图案，currentColor + 2.5 线宽）；
 *     favicon.svg 写死深底亮线；index.html 的 svg 图标声明在前、ico 回退保留。
 *  NIR/NWB 只允许作为格式/模式词出现，本测试只管产品名位置，不扫格式词。
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dict as zhDict } from '../src/i18n/locales/zh.js';
import { dict as enDict } from '../src/i18n/locales/en.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const read = (p) => readFileSync(join(ROOT, p), 'utf8');

test('产品名：index.html 静态标题与两份字典 app.title 都是 Spike Vis', () => {
  assert.match(read('index.html'), /<title>Spike Vis<\/title>/);
  assert.equal(zhDict.app.title, 'Spike Vis');
  assert.equal(enDict.app.title, 'Spike Vis');
});

test('产品名：AboutDialog h2 是 Spike Vis 且副标题 key 双语齐全', () => {
  const vue = read('src/components/AboutDialog.vue');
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
    'src/components/AboutDialog.vue',
    'src/components/FunctionMenu.vue',
    'src/components/HelpDialog.vue',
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
  const canvas = read('src/components/NetworkCanvas.vue');
  assert.match(canvas, /<span class="logo-text">Spike<\/span>/);
  assert.match(canvas, /<span class="logo-text">Vis<\/span>/);
  assert.ok(!/>VIS</.test(canvas), 'NetworkCanvas 空态还有独立 VIS 字块');
  assert.ok(!/>NIR</.test(canvas), 'NetworkCanvas 空态还有独立 NIR 字块');
  const dataView = read('src/components/data/DataView.vue');
  assert.match(dataView, /<span class="dv-logo-text">Spike<\/span>/);
  assert.match(dataView, /<span class="dv-logo-text">Vis<\/span>/);
  assert.ok(!/>DATA</.test(dataView), 'DataView 空态还有独立 DATA 字块');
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

test('帮助弹窗：组件存在且菜单两种模式段都挂了帮助条目', () => {
  const helpVue = read('src/components/HelpDialog.vue');
  assert.match(helpVue, /name: 'HelpDialog'/);
  assert.match(helpVue, /help\.commonTitle/);
  assert.match(helpVue, /help\.privacy/);
  // 按 mode 分派：editor 段与 data 段都在组件里
  assert.match(helpVue, /help\.editorTitle/);
  assert.match(helpVue, /help\.dataTitle/);
  const menuVue = read('src/components/FunctionMenu.vue');
  assert.match(menuVue, /t\('menu\.help'\)/);
  assert.match(menuVue, /show-help/);
});
