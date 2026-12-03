/**
 * 仿真服务的 HTTP 客户端（网页与服务同源，无鉴权）。
 *
 * 职责：
 * - 把当前 NIR 文档序列化成 .nir 字节（内部走 getBackend + writeNir，与导出同一管线），
 *   再 base64 编码放进请求体；
 * - 把界面侧的 Float32Array 刺激数据按 f32 小端 base64 编码，响应里的 f32 base64 解回
 *   Float32Array；
 * - 请求超时（AbortController）与错误归类：
 *     网络不通 / 服务未启动      -> code 'offline'
 *     超时                       -> code 'timeout'
 *     服务错误体 {error:{code}}  -> 透传该 code（缺失时 'http'）
 * - 所有失败都以 SimClientError 抛出（code + message），界面按 code 找文案。
 */

import { getBackend } from './nirIO.js';
import { writeNir } from '../core/nir/write.js';

/** 归一化的客户端错误：code 供界面查文案，message 是原始原因；
 * messageCode/messageParams 是服务端的机器码（有则界面按当前语言渲染整句） */
export class SimClientError extends Error {
  constructor(code, message, status, messageCode = null, messageParams = null) {
    super(message || code);
    this.name = 'SimClientError';
    this.code = code;
    this.status = status === undefined ? null : status;
    this.messageCode = messageCode;
    this.messageParams = messageParams;
  }
}

/** 默认超时：普通查询 15 秒；run/export-data 跑仿真可能很慢，120 秒 */
const DEFAULT_TIMEOUT_MS = 15000;
const RUN_TIMEOUT_MS = 120000;

/** Uint8Array -> base64（分块拼接，避免大数组把 String.fromCharCode 的参数表撑爆） */
export function bytesToBase64(bytes) {
  let bin = '';
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + CHUNK));
  }
  return btoa(bin);
}

/** base64 -> Uint8Array */
export function base64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i);
  return out;
}

/** Float32Array -> f32 小端字节（本机字节序在常见平台上即小端；这里显式按小端写出） */
function f32ToBytes(arr) {
  const out = new Uint8Array(arr.length * 4);
  const view = new DataView(out.buffer);
  for (let i = 0; i < arr.length; i += 1) view.setFloat32(i * 4, arr[i], true);
  return out;
}

/** f32 小端 base64 -> Float32Array（显式按小端读回，不依赖平台字节序） */
export function base64ToF32(b64) {
  const bytes = base64ToBytes(b64);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const count = Math.floor(bytes.byteLength / 4);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 1) out[i] = view.getFloat32(i * 4, true);
  return out;
}

/** 去掉末尾斜杠，统一 baseUrl 形态 */
function normalizeBase(baseUrl) {
  return String(baseUrl || '').trim().replace(/\/+$/, '');
}

/**
 * 本页是否由仿真服务托管（--static 托管，或 Docker 镜像）：服务在托管的 index.html
 * 里注入 <meta name="spikevis-service">；静态托管（如 GitHub Pages）没有这个标记。
 * 只看文档头、不发请求，所以静态页控制台不会出现探测失败。
 */
export function isHostedByService() {
  return document.querySelector('meta[name="spikevis-service"]') !== null
}

/**
 * 创建客户端。baseUrl 是页面自己的源；服务没有鉴权（同 ComfyUI）。
 * 返回 { health, capabilities, check, run, exportData }；所有方法失败都抛 SimClientError。
 */
export function createSimClient({ baseUrl } = {}) {
  const base = normalizeBase(baseUrl);
  if (!base) throw new SimClientError('bad-input', 'baseUrl is empty');

  const headers = () => {
    const h = { 'Content-Type': 'application/json' };
    return h;
  };

  /**
   * 统一请求：超时用 AbortController；响应按 responseType 解析
   * （'json' | 'bytes'）；非 2xx 按错误体归类抛 SimClientError。
   */
  async function request(path, { method = 'GET', body, timeoutMs = DEFAULT_TIMEOUT_MS, responseType = 'json' } = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let resp;
    try {
      resp = await fetch(base + path, {
        method,
        headers: headers(),
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: controller.signal,
      });
    } catch (e) {
      // AbortError 是超时；其余 fetch 异常（连接被拒、DNS 失败等）按"服务不可达"归类
      if (e && e.name === 'AbortError') {
        throw new SimClientError('timeout', `request timed out after ${timeoutMs} ms: ${path}`);
      }
      throw new SimClientError('offline', (e && e.message) ? e.message : 'service unreachable');
    } finally {
      clearTimeout(timer);
    }

    if (!resp.ok) {
      // 错误体形态 { error: { code, message[, message_code, message_params] } }：
      // code 透传给界面查文案；message_code/message_params 有则按当前语言渲染
      let code = 'http';
      let message = `HTTP ${resp.status}`;
      let messageCode = null;
      let messageParams = null;
      try {
        const data = await resp.json();
        if (data && data.error) {
          if (data.error.code) code = String(data.error.code);
          if (data.error.message) message = String(data.error.message);
          if (data.error.message_code) messageCode = String(data.error.message_code);
          if (data.error.message_params && typeof data.error.message_params === 'object') {
            messageParams = data.error.message_params;
          }
        }
      } catch (e) { /* 错误体不是 JSON：保留默认 code/message */ }
      throw new SimClientError(code, message, resp.status, messageCode, messageParams);
    }

    if (responseType === 'bytes') {
      const buf = await resp.arrayBuffer();
      return new Uint8Array(buf);
    }
    try {
      return await resp.json();
    } catch (e) {
      throw new SimClientError('bad-response', 'service returned non-JSON body', resp.status);
    }
  }

  /** 把文档写出 .nir 字节（与界面导出同一管线），再 base64 */
  async function nirBase64(doc) {
    const backend = await getBackend();
    const bytes = await writeNir(doc, backend);
    return bytesToBase64(bytes);
  }

  /** 刺激数据 { [Input节点名]: Float32Array } -> { [名]: base64 f32 } */
  function encodeInputs(inputs) {
    const out = {};
    for (const [name, arr] of Object.entries(inputs || {})) {
      if (!(arr instanceof Float32Array)) throw new SimClientError('bad-input', `stimulus for "${name}" is not a Float32Array`);
      out[name] = bytesToBase64(f32ToBytes(arr));
    }
    return out;
  }

  /** 响应 records 里的 base64 f32 解回 Float32Array */
  function decodeRecords(records) {
    const out = {};
    for (const [name, rec] of Object.entries(records || {})) {
      const entry = { shape: rec.shape || [], output: base64ToF32(rec.output) };
      if (rec.v) entry.v = base64ToF32(rec.v);
      out[name] = entry;
    }
    return out;
  }

  return {
    /** GET /health -> { ok, version } */
    health() {
      return request('/health');
    },

    /** GET /capabilities -> { version, backends: [{name, installed, version, error}] } */
    capabilities() {
      return request('/capabilities');
    },

    /** POST /check：先看后端是否支持当前文档；返回 supported/unsupported 清单 */
    async check(doc, backend) {
      const nir = await nirBase64(doc);
      const data = await request('/check', { method: 'POST', body: { nir, backend } });
      return {
        ok: !!data.ok,
        supported: Array.isArray(data.supported) ? data.supported : [],
        unsupported: Array.isArray(data.unsupported) ? data.unsupported : [],
        noteCodes: Array.isArray(data.note_codes) ? data.note_codes : [],
        // error：服务端原文（兼容旧服务/回退显示）；errorCode/errorParams：机器码，
        // 有则前端按当前语言渲染（见 i18n 的 t()）
        error: data.error || null,
        errorCode: data.error_code || null,
        errorParams: data.error_params || null,
      };
    },

    /**
     * POST /run：在指定后端上仿真。
     * opts = { backend, dt, steps, inputs: {名: Float32Array}, probes?: [名], timeoutMs? }
     * 返回 { dt, steps, backend, records: {名: {shape, output: Float32Array, v?: Float32Array}} }
     */
    async run(doc, opts = {}) {
      const nir = await nirBase64(doc);
      const body = {
        nir,
        backend: opts.backend,
        dt: opts.dt,
        steps: opts.steps,
        inputs: encodeInputs(opts.inputs),
      };
      if (opts.probes) body.probes = opts.probes;
      const data = await request('/run', {
        method: 'POST',
        body,
        timeoutMs: opts.timeoutMs || RUN_TIMEOUT_MS,
      });
      return {
        dt: data.dt,
        steps: data.steps,
        backend: data.backend,
        records: decodeRecords(data.records),
        notes: data.notes ? String(data.notes) : '',
        // noteCode/noteParams：服务端机器码（有则前端按当前语言渲染）；
        // 缺码（旧服务/第三方插件）回退显示 notes 原文
        noteCode: data.note_code ? String(data.note_code) : null,
        noteParams: data.note_params && typeof data.note_params === 'object' ? data.note_params : null,
      };
    },

    /**
     * POST /export-data：同 /run 的请求，响应体是 NIRData HDF5 字节（Uint8Array）。
     * 调用方自行包装 Blob 下载。
     */
    async exportData(doc, opts = {}) {
      const nir = await nirBase64(doc);
      const body = {
        nir,
        backend: opts.backend,
        dt: opts.dt,
        steps: opts.steps,
        inputs: encodeInputs(opts.inputs),
      };
      if (opts.probes) body.probes = opts.probes;
      return request('/export-data', {
        method: 'POST',
        body,
        responseType: 'bytes',
        timeoutMs: opts.timeoutMs || RUN_TIMEOUT_MS,
      });
    },

    /**
     * POST /export-nwb：同 /run 的请求，响应体是 NWB 2.x 文件字节（Uint8Array，
     * /units 表只含发放型节点）。调用方包装 File 交给数据打标视图打开
     * （薄包装见 src/io/nwbExportClient.js）。错误归类与超时与 exportData 相同。
     */
    async exportNwb(doc, opts = {}) {
      const nir = await nirBase64(doc);
      const body = {
        nir,
        backend: opts.backend,
        dt: opts.dt,
        steps: opts.steps,
        inputs: encodeInputs(opts.inputs),
      };
      if (opts.probes) body.probes = opts.probes;
      return request('/export-nwb', {
        method: 'POST',
        body,
        responseType: 'bytes',
        timeoutMs: opts.timeoutMs || RUN_TIMEOUT_MS,
      });
    },
  };
}
