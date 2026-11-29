/**
 * store-only ZIP 写入器（CONSOLIDATION 裁定三 2026-11-28 修订：不引入 fflate，自写零依赖实现）。
 *
 * 范围（phy 会话包通常 < 10MB，全部够用）：
 *  - 无压缩（method 0 = store），本地文件头 + 中央目录 + EOCD 三段式；
 *  - CRC32（IEEE 802.3，反射多项式 0xEDB88320）；
 *  - 文件名一律 UTF-8 编码（通用标志位 bit 11 置位）；
 *  - 文件数与总大小远小于 Zip64 阈值（≤ 65535 项、≤ 4GB），不做 Zip64。
 * 独立校验走 python zipfile 反向解包（预注册 S7），与自写实现天然交叉验证。
 * 纯 JS 零依赖（不 import vue / h5wasm / src/core），node --test 直接可测。
 */

/** CRC32 反射查表（多项式 0xEDB88320，标准 ZIP/PNG 用表，模块加载时建一次） */
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

/**
 * CRC-32（ZIP 约定：初值 0xFFFFFFFF，末尾异或 0xFFFFFFFF）。
 * 已知向量："123456789" -> 0xCBF43926；空 -> 0。
 * @param {Uint8Array} data
 * @returns {number} 无符号 32 位
 */
export function crc32(data) {
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i += 1) {
    c = CRC_TABLE[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/** DOS 时间：年偏 1980、月 1-12，打包成 u16（2 秒精度） */
function dosTime(d) {
  const t = ((d.getHours() & 0x1f) << 11) | ((d.getMinutes() & 0x3f) << 5) | ((Math.floor(d.getSeconds() / 2)) & 0x1f);
  return t & 0xffff;
}
/** DOS 日期：年偏 1980，打包成 u16 */
function dosDate(d) {
  const v = (((d.getFullYear() - 1980) & 0x7f) << 9) | (((d.getMonth() + 1) & 0x0f) << 5) | (d.getDate() & 0x1f);
  return v & 0xffff;
}

/** 本地文件头签名 PK\x03\x04 */
export const SIG_LOCAL = 0x04034b50;
/** 中央目录项签名 PK\x01\x02 */
export const SIG_CENTRAL = 0x02014b50;
/** EOCD 签名 PK\x05\x06 */
export const SIG_EOCD = 0x06054b50;

/**
 * 生成 store-only ZIP。
 * @param {Array<{name: string, data: Uint8Array, date?: Date}>} entries 文件名不得重复（重复抛错）
 * @param {Date} [now] 打包时间戳（默认现在；测试可注入固定值）
 * @returns {Uint8Array} 完整 zip 字节
 */
export function createZip(entries, now = new Date()) {
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new Error('createZip：entries 为空');
  }
  if (entries.length > 65535) {
    throw new Error(`createZip：文件数 ${entries.length} 超过非 Zip64 上限 65535`);
  }
  const seen = new Set();
  const dt = dosTime(now);
  const dd = dosDate(now);
  const encoder = new TextEncoder();

  // 先量总长（三段：本地头+数据 ×N，中央目录 ×N，EOCD ×1），一次分配
  let total = 22;
  for (const e of entries) {
    if (!e || typeof e.name !== 'string' || e.name.length === 0) {
      throw new Error('createZip：entry 缺 name');
    }
    if (seen.has(e.name)) throw new Error(`createZip：文件名重复 ${e.name}`);
    seen.add(e.name);
    if (!(e.data instanceof Uint8Array)) throw new Error(`createZip：${e.name} 的 data 不是 Uint8Array`);
    const nameLen = encoder.encode(e.name).length;
    total += 30 + nameLen + e.data.length; // 本地头 30 + 名 + 数据
    total += 46 + nameLen; // 中央目录项 46 + 名
  }

  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  const u16 = (off, v) => view.setUint16(off, v & 0xffff, true);
  const u32 = (off, v) => view.setUint32(off, v >>> 0, true);

  let off = 0; // 当前写入位置
  const central = []; // { nameBytes, crc, size, offset }

  for (const e of entries) {
    const nameBytes = encoder.encode(e.name);
    const crc = crc32(e.data);
    const localOffset = off;
    // ---- 本地文件头 30 字节 ----
    u32(off, SIG_LOCAL);
    u16(off + 4, 20); // version needed
    u16(off + 6, 0x0800); // gp flags：bit11 = UTF-8 文件名
    u16(off + 8, 0); // method = store
    u16(off + 10, dt);
    u16(off + 12, dd);
    u32(off + 14, crc);
    u32(off + 18, e.data.length); // compressed size（store = 原大小）
    u32(off + 22, e.data.length); // uncompressed size
    u16(off + 26, nameBytes.length);
    u16(off + 28, 0); // extra len
    out.set(nameBytes, off + 30);
    off += 30 + nameBytes.length;
    out.set(e.data, off);
    off += e.data.length;
    central.push({ nameBytes, crc, size: e.data.length, offset: localOffset });
  }

  const cdOffset = off;
  for (const c of central) {
    // ---- 中央目录项 46 字节 ----
    u32(off, SIG_CENTRAL);
    u16(off + 4, (3 << 8) | 20); // version made by：unix (3) + spec 2.0
    u16(off + 6, 20); // version needed
    u16(off + 8, 0x0800); // gp flags 同本地头
    u16(off + 10, 0); // method = store
    u16(off + 12, dt);
    u16(off + 14, dd);
    u32(off + 16, c.crc);
    u32(off + 20, c.size);
    u32(off + 24, c.size);
    u16(off + 28, c.nameBytes.length);
    u16(off + 30, 0); // extra len
    u16(off + 32, 0); // comment len
    u16(off + 34, 0); // disk number start
    u16(off + 36, 0); // internal attrs
    u32(off + 38, 0); // external attrs
    u32(off + 42, c.offset); // 本地头偏移
    out.set(c.nameBytes, off + 46);
    off += 46 + c.nameBytes.length;
  }
  const cdSize = off - cdOffset;

  // ---- EOCD 22 字节 ----
  u32(off, SIG_EOCD);
  u16(off + 4, 0); // 本盘号
  u16(off + 6, 0); // 中央目录所在盘
  u16(off + 8, central.length); // 本盘条目数
  u16(off + 10, central.length); // 总条目数
  u32(off + 12, cdSize);
  u32(off + 16, cdOffset);
  u16(off + 20, 0); // comment len
  return out;
}
