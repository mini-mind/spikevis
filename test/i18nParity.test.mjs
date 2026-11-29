/**
 * i18n 中英字典自查（B5 工程收尾）：
 *  1. zh 与 en 两份字典的键集合逐层完全一致（新增 key 必须双语齐全，防止单侧漏译）；
 *  2. src/ 里所有字符串字面量形式的 t('key') / tOr('key') 调用，键在两份字典里都存在
 *     （动态拼键与结构化 code 文案不在静态检查范围，由键集合一致性兜底）；
 *  3. 占位符一致性：同一键的 zh/en 模板必须用同一组 {name} 占位符（防止单语漏占位符）。
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dict as zhDict } from '../src/i18n/locales/zh.js';
import { dict as enDict } from '../src/i18n/locales/en.js';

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
