/**
 * 服务端说明文字机器码（i18n）守卫测试。
 *
 * 防两件事：
 * 1. 服务端加了 code、locale 忘了配文案（zh / en 任一缺都算失败）；
 * 2. zh.js 与 en.js 的 serverNote 键集合漂移，或同一 code 两语言的
 *    {placeholder} 占位符集合不一致（渲染时会漏参数）。
 *
 * 守卫静态扫描 server/spikevis_server 包源码里的字符串字面量：凡以
 * backend. / check. / unsupported. / error. 开头的字面量都视为服务端 code。
 * 阴性对照：故意往 code 集合里塞一个不存在的键，守卫必须变红（报缺失）。
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dict as zhDict } from '../src/i18n/locales/zh.js';
import { dict as enDict } from '../src/i18n/locales/en.js';
import { tServer, setLocale, locale } from '../src/i18n/index.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const SERVER_PKG = join(HERE, '..', 'server', 'spikevis_server');

/** 收集 server 包全部 .py 文件（递归，跳过 __pycache__） */
function listPyFiles(dir) {
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === '__pycache__') continue;
      out.push(...listPyFiles(p));
    } else if (entry.isFile() && entry.name.endsWith('.py')) {
      out.push(p);
    }
  }
  return out;
}

/** 服务端 code 的家族前缀（键名规范 <族>.<内容>） */
const CODE_RE = /^(backend|check|unsupported|error)\.[A-Za-z][A-Za-z0-9_.]*$/;

/** 从 Python 源码文本里抽字符串字面量（单双引号，不处理转义嵌套——code 都是纯标识符） */
function scanCodesInSource(text) {
  const found = new Set();
  const re = /"([^"\n]{2,120})"|'([^'\n]{2,120})'/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    const s = m[1] !== undefined ? m[1] : m[2];
    if (CODE_RE.test(s)) found.add(s);
  }
  return found;
}

/** 扫描 server 包源码，返回全部 code 字符串（排序） */
function scanServerCodes() {
  const codes = new Set();
  for (const p of listPyFiles(SERVER_PKG)) {
    for (const c of scanCodesInSource(readFileSync(p, 'utf8'))) codes.add(c);
  }
  return [...codes].sort();
}

/** 词典里取点路径（只认字符串叶子） */
function lookup(dictObj, key) {
  let cur = dictObj;
  for (const part of key.split('.')) {
    if (cur === undefined || cur === null) return undefined;
    cur = cur[part];
  }
  return typeof cur === 'string' ? cur : undefined;
}

/** 模板里的 {placeholder} 集合 */
function placeholders(tpl) {
  return [...tpl.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();
}

/** 守卫本体：返回缺失/不一致清单（空数组 = 全过）。codes 缺省扫服务端源码。
 * 服务端 code 在 locale 里的落点：sim.serverNote.<code>（两语言同构）；
 * code 本身含点，是该表里的平铺键，不能走按点分层的 lookup。 */
const SERVER_NOTE_SECTION = 'sim.serverNote';

/** 取词典里的 sim.serverNote 段（对象；lookup 只认字符串叶子，不能用它取段） */
function sectionOf(dictObj) {
  let cur = dictObj;
  for (const part of SERVER_NOTE_SECTION.split('.')) {
    if (cur === undefined || cur === null) return undefined;
    cur = cur[part];
  }
  return cur && typeof cur === 'object' ? cur : undefined;
}

function runGuard(codes = scanServerCodes(), zh = zhDict, en = enDict) {
  const zhSect = sectionOf(zh);
  const enSect = sectionOf(en);
  const problems = [];
  for (const code of codes) {
    const zhTpl = zhSect ? zhSect[code] : undefined;
    const enTpl = enSect ? enSect[code] : undefined;
    if (zhTpl === undefined && enTpl === undefined) {
      problems.push(`missing in both: ${code}`);
    } else if (zhTpl === undefined) {
      problems.push(`missing in zh: ${code}`);
    } else if (enTpl === undefined) {
      problems.push(`missing in en: ${code}`);
    } else {
      const pz = placeholders(zhTpl);
      const pe = placeholders(enTpl);
      if (JSON.stringify(pz) !== JSON.stringify(pe)) {
        problems.push(`placeholder mismatch for ${code}: zh={${pz}} en={${pe}}`);
      }
    }
  }
  return problems;
}

describe('serverNote i18n 守卫', () => {
  it('tServer：有 code 按当前语言渲染，无 code / 未知 code 回退原文', () => {
    const saved = locale.value;
    try {
      setLocale('en');
      assert.equal(
        tServer('backend.norse.aligned', {}, '原始中文'),
        enDict.sim.serverNote['backend.norse.aligned']
      );
      assert.equal(
        tServer('unsupported.typeNotSupported', { backend: 'snntorch', type: 'Conv2d' }, ''),
        'The snntorch backend does not support node type Conv2d.'
      );
      // 无 code：原样显示（兼容旧服务/第三方插件）
      assert.equal(tServer(null, null, '中文原文'), '中文原文');
      assert.equal(tServer(undefined, undefined, ''), '');
      // 有 code 但词典没配：也回退原文（不能把 code 本身漏给用户）
      assert.equal(tServer('backend.notInDict.xxx', {}, 'fallback text'), 'fallback text');
      setLocale('zh');
      assert.equal(
        tServer('backend.norse.aligned', {}, 'raw'),
        zhDict.sim.serverNote['backend.norse.aligned']
      );
      // 占位符替换走 {name} 约定
      assert.ok(
        tServer('check.genericTorchFallback', { node: 'c1', type: 'Conv1d', backend: 'snntorch' }, '').includes('c1')
      );
    } finally {
      setLocale(saved);
    }
  });

  it('server 包源码里扫出了 code（扫描器自身活性：集合非空）', () => {
    const codes = scanServerCodes();
    assert.ok(codes.length >= 20, `扫到的 code 太少（${codes.length}）: ${codes}`);
    assert.ok(codes.includes('check.genericTorchFallback'), codes);
    assert.ok(codes.includes('backend.norse.aligned'), codes);
    assert.ok(codes.includes('unsupported.typeNotSupported'), codes);
    assert.ok(codes.includes('error.unknownBackend'), codes);
  });

  it('zh.js 与 en.js 的 sim.serverNote 键集合完全相同', () => {
    const zhKeys = Object.keys(zhDict.sim.serverNote).sort();
    const enKeys = Object.keys(enDict.sim.serverNote).sort();
    assert.deepEqual(zhKeys, enKeys);
    assert.ok(zhKeys.length >= 20);
  });

  it('server 源码里每个 code 在两份 locale 都有文案、占位符一致（守卫）', () => {
    const problems = runGuard();
    assert.deepEqual(problems, []);
  });

  it('阴性对照：注册一个 locale 里没有的 code，守卫必须变红', () => {
    const codes = scanServerCodes();
    // 两个语言都缺
    const bothMissing = runGuard([...codes, 'backend.negativeControl.missingKey']);
    assert.ok(
      bothMissing.some((p) => p.includes('missing in both: backend.negativeControl.missingKey')),
      bothMissing
    );
    // 只缺 en（zh 有、en 没有）
    const zhOnlyDict = { sim: { serverNote: { 'check.negativeOnlyZh': '只有中文' } } };
    const enMissing = runGuard(['check.negativeOnlyZh'], zhOnlyDict, enDict);
    assert.ok(enMissing.some((p) => p.includes('missing in en: check.negativeOnlyZh')), enMissing);
    // 占位符不一致（zh 有 {n}，en 没有）
    const placeholderDrift = runGuard(
      ['check.negativeDrift'],
      { sim: { serverNote: { 'check.negativeDrift': '有 {n} 个' } } },
      { sim: { serverNote: { 'check.negativeDrift': 'has items' } } }
    );
    assert.ok(placeholderDrift.some((p) => p.includes('placeholder mismatch for check.negativeDrift')), placeholderDrift);
  });
});
