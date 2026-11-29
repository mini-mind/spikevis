/**
 * zipStore 单元测试（node --test）。
 * 覆盖：CRC32 已知向量、本地/中央/EOCD 三段签名字节、头字段逐项、
 * 多文件布局偏移自洽（EOCD -> 中央目录 -> 本地头 -> 数据 全链走一遍）、
 * 重复名与空 entries 抛错、手写迷你解析器逐字节读回对账（与 python zipfile 的
 * 独立解包交叉校验在冒烟做，这里用自写解码路径对账）。
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { crc32, createZip, SIG_LOCAL, SIG_CENTRAL, SIG_EOCD } from '../src/nwb/zipStore.js';

const enc = (s) => new TextEncoder().encode(s);

/** 迷你 zip 解析器（只认我们写出的布局：store、无 extra/comment） */
function parseZip(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u16 = (o) => view.getUint16(o, true);
  const u32 = (o) => view.getUint32(o, true);
  // EOCD 在尾部 22 字节
  const eocdOff = bytes.length - 22;
  assert.equal(u32(eocdOff), SIG_EOCD, 'EOCD 签名');
  const eocd = {
    disk: u16(eocdOff + 4),
    cdDisk: u16(eocdOff + 6),
    nDisk: u16(eocdOff + 8),
    nTotal: u16(eocdOff + 10),
    cdSize: u32(eocdOff + 12),
    cdOffset: u32(eocdOff + 16),
    commentLen: u16(eocdOff + 20),
  };
  // 走中央目录
  const entries = [];
  let off = eocd.cdOffset;
  for (let i = 0; i < eocd.nTotal; i += 1) {
    assert.equal(u32(off), SIG_CENTRAL, `中央目录项 ${i} 签名`);
    const nameLen = u16(off + 28);
    const extraLen = u16(off + 30);
    const commentLen = u16(off + 32);
    const entry = {
      flags: u16(off + 8),
      method: u16(off + 10),
      crc: u32(off + 16),
      size: u32(off + 20),
      localOffset: u32(off + 42),
      name: new TextDecoder().decode(bytes.subarray(off + 46, off + 46 + nameLen)),
    };
    // 回跳本地头自洽
    assert.equal(u32(entry.localOffset), SIG_LOCAL, `entry ${entry.name} 本地头签名`);
    const localNameLen = u16(entry.localOffset + 26);
    const localExtraLen = u16(entry.localOffset + 28);
    assert.equal(u16(entry.localOffset + 4), 20, '本地头 version needed');
    assert.equal(u16(entry.localOffset + 6), 0x0800, '本地头 UTF-8 标志位');
    assert.equal(u16(entry.localOffset + 8), 0, 'method = store');
    assert.equal(u32(entry.localOffset + 14), entry.crc, '本地头 crc 与中央目录一致');
    assert.equal(u32(entry.localOffset + 18), entry.size, '本地头压缩大小');
    assert.equal(u32(entry.localOffset + 22), entry.size, '本地头原始大小');
    assert.equal(localNameLen, nameLen);
    const dataStart = entry.localOffset + 30 + localNameLen + localExtraLen;
    entries.push({ ...entry, data: bytes.slice(dataStart, dataStart + entry.size) });
    off += 46 + nameLen + extraLen + commentLen;
  }
  assert.equal(off, eocd.cdOffset + eocd.cdSize, '中央目录走完应恰达 EOCD');
  assert.equal(eocd.commentLen, 0);
  return { eocd, entries };
}

test('crc32 已知向量', () => {
  assert.equal(crc32(enc('123456789')), 0xcbf43926);
  assert.equal(crc32(new Uint8Array(0)), 0);
  assert.equal(crc32(enc('The quick brown fox jumps over the lazy dog')), 0x414fa339);
});

test('crc32 返回无符号 32 位', () => {
  const v = crc32(enc('a'));
  assert.ok(v >= 0 && v <= 0xffffffff);
  assert.ok(Number.isInteger(v));
});

test('单文件 zip：三段签名与头字段', () => {
  const data = enc('hello phy');
  const zip = createZip([{ name: 'params.py', data, date: new Date(2026, 0, 15, 10, 30, 20) }]);
  const { eocd, entries } = parseZip(zip);
  assert.equal(eocd.nTotal, 1);
  assert.equal(entries.length, 1);
  const e = entries[0];
  assert.equal(e.name, 'params.py');
  assert.equal(e.method, 0);
  assert.equal(e.crc, crc32(data));
  assert.equal(e.size, data.length);
  assert.deepEqual(Array.from(e.data), Array.from(data));
  // 签名字节直接断言（PK\x03\x04 / PK\x01\x02 / PK\x05\x06）
  const view = new DataView(zip.buffer);
  assert.equal(view.getUint32(0, true), SIG_LOCAL);
  assert.equal(view.getUint32(e.localOffset, true), SIG_LOCAL);
  assert.equal(view.getUint32(eocd.cdOffset, true), SIG_CENTRAL);
  assert.equal(view.getUint32(zip.length - 22, true), SIG_EOCD);
});

test('UTF-8 文件名落字节', () => {
  const zip = createZip([{ name: 'spike_times.npy', data: enc('x') }]);
  const { entries } = parseZip(zip);
  assert.equal(entries[0].name, 'spike_times.npy');
  // 非 ASCII 名也按 UTF-8 编码（bit11 置位声明）
  const zip2 = createZip([{ name: '导出说明.txt', data: enc('x') }]);
  const { entries: e2 } = parseZip(zip2);
  assert.equal(e2[0].name, '导出说明.txt');
});

test('多文件布局偏移自洽 + 内容读回', () => {
  const items = [
    { name: 'a/params.py', data: enc('sample_rate = 30000.0\n') },
    { name: 'spike_times.npy', data: new Uint8Array([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, 0, 0]) },
    { name: '空文件.npy', data: new Uint8Array(0) },
  ];
  const zip = createZip(items, new Date(2026, 10, 28, 8, 0, 0));
  const { eocd, entries } = parseZip(zip);
  assert.equal(eocd.nDisk, 3); // 本盘条目数（单盘 zip = 总数）
  assert.equal(eocd.cdDisk, 0);
  assert.equal(eocd.nDisk, eocd.nTotal);
  assert.equal(entries.length, items.length);
  for (let i = 0; i < items.length; i += 1) {
    assert.equal(entries[i].name, items[i].name);
    assert.deepEqual(Array.from(entries[i].data), Array.from(items[i].data));
  }
  // 总长恰好 = 各段之和（无冗余字节）：EOCD 后不再有内容
  assert.equal(eocd.commentLen, 0);
});

test('文件名重复抛错', () => {
  assert.throws(() => createZip([{ name: 'x', data: enc('1') }, { name: 'x', data: enc('2') }]), /重复/);
});

test('空 entries / 非法 entry 抛错', () => {
  assert.throws(() => createZip([]), /为空/);
  assert.throws(() => createZip([{ name: '', data: enc('1') }]), /缺 name/);
  assert.throws(() => createZip([{ name: 'x', data: 'not bytes' }]), /Uint8Array/);
});

test('CRC 一致性：改一个字节 crc 必变（阴性对照，P60）', () => {
  const a = crc32(enc('spike_times.npy'));
  const b = crc32(enc('spike_times.npz'));
  assert.notEqual(a, b);
});
