"""独立环境 worker 入口：在框架自己的虚拟环境里执行后端 check/run。

由主服务启动：
    <env python> -m spikevis_server.external_worker --backend <name>
（PYTHONPATH 已指向 server/，不依赖该环境里安装过 spikevis_server；
worker 仍按 Path(__file__).resolve().parents[1] 把 server/ 兜底加进 sys.path。）

协议（stdin/stdout 每行一个 JSON；请求带 id，响应带同一 id）：
    请求  {"id": n, "method": "handshake"|"check"|"run", "module": ..., ...}
    响应  {"id": n, "ok": true, "result": ...}
        或 {"id": n, "ok": false, "error": {"code", "message", "status"}}

stdout 只走协议：worker 启动时先把 fd 1 复制为专用协议通道，再把
sys.stdout 指到 stderr——框架（brainpy/jax）偶发的 Python 层打印全部
落进 stderr（由主服务转发日志），不污染协议流。
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# server/ 加进 sys.path（不依赖该环境里安装了 spikevis_server）
SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

# 后端实例缓存：module 名 -> 已加载的 BACKEND（加载失败缓存错误信息）
_BACKENDS: Dict[str, Any] = {}
_LOAD_ERRORS: Dict[str, str] = {}


def _load_backend(module_name: Optional[str], backend_name: str):
    """按请求里的 module 名加载后端模块，取其中 name 匹配的 BACKEND 实例。"""
    if not module_name or not isinstance(module_name, str):
        raise _Bad("请求缺 module 字段（后端模块全名）")
    if module_name in _BACKENDS:
        return _BACKENDS[module_name]
    if module_name in _LOAD_ERRORS:
        raise _Bad(_LOAD_ERRORS[module_name])
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        msg = f"后端模块 {module_name} 加载失败: {type(exc).__name__}: {exc}"
        _LOAD_ERRORS[module_name] = msg
        raise _Bad(msg) from exc
    backend = getattr(mod, "BACKEND", None)
    if backend is None:
        msg = f"后端模块 {module_name} 里没有模块级 BACKEND 实例"
        _LOAD_ERRORS[module_name] = msg
        raise _Bad(msg)
    if getattr(backend, "name", None) != backend_name:
        msg = (
            f"后端模块 {module_name} 的 BACKEND.name="
            f"{getattr(backend, 'name', None)!r} 与请求的 {backend_name!r} 不一致"
        )
        _LOAD_ERRORS[module_name] = msg
        raise _Bad(msg)
    _BACKENDS[module_name] = backend
    return backend


class _Bad(Exception):
    """归 400 的协议/加载类错误。"""


def _handle(req: Dict[str, Any], backend_name: str) -> Any:
    """分发一个已解析的请求，返回 result（或抛错）。"""
    method = req.get("method")
    backend = _load_backend(req.get("module"), backend_name)
    if method == "handshake":
        # META：子进程后端的能力元数据（contracts.BackendMeta），主进程的
        # capabilities 用它展示接入方式与离散化；没提供的假后端给 None。
        meta = getattr(backend, "meta", None)
        return {
            "ready": True,
            "backend": backend_name,
            "version": backend.version(),
            "notes": getattr(backend, "notes", None),
            "meta": meta.to_dict() if meta is not None else None,
        }
    if method == "check":
        graph = _graph_from_b64(req.get("nir"))
        return backend.check(graph).to_dict()
    if method == "run":
        from .protocol import decode_b64_f32  # h5py 等重依赖按需导入

        graph = _graph_from_b64(req.get("nir"))
        data = {}
        for name, spec in (req.get("data") or {}).items():
            arr = decode_b64_f32(spec.get("b64"), f"data[{name}]")
            shape = [int(s) for s in spec.get("shape") or []]
            data[name] = arr.reshape(tuple(shape)).astype("float32")
        dt = float(req.get("dt"))
        probes = [str(p) for p in (req.get("probes") or [])]
        device = str(req.get("device") or "cpu")
        deadline = req.get("deadline")
        info: Dict[str, Any] = {}
        records = backend.run(
            graph, data, dt=dt, probes=probes, device=device,
            deadline=float(deadline) if deadline is not None else None,
            custom_sources=None, info=info,
        )
        from .protocol import encode_f32_b64

        encoded = {}
        for probe, fields in records.items():
            encoded[probe] = {
                key: {
                    "shape": [int(s) for s in arr.shape],
                    "b64": encode_f32_b64(arr),
                }
                for key, arr in fields.items()
                if arr is not None
            }
        res: Dict[str, Any] = {
            "records": encoded,
            "notes": info.get("notes"),
        }
        if info.get("note_code"):
            res["note_code"] = info["note_code"]
            res["note_params"] = dict(info.get("note_params") or {})
        return res
    raise _Bad(f"worker 不支持的方法: {method!r}")


def _graph_from_b64(nir_b64):
    from base64 import b64decode

    from .errors import APIError
    from .protocol import graph_from_bytes

    if not isinstance(nir_b64, str):
        raise APIError(400, "bad-input", "nir 字段应为 base64 字符串")
    try:
        raw = b64decode(nir_b64, validate=True)
    except Exception as exc:
        raise APIError(400, "bad-input", f"nir base64 解码失败: {exc}") from exc
    return graph_from_bytes(raw)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="spikevis_server.external_worker")
    parser.add_argument("--backend", required=True, help="后端名（BACKEND.name）")
    args = parser.parse_args(argv)

    # 协议通道与 stdout 分离：fd 1 复制一份专用；sys.stdout 改指 stderr，
    # 框架的 Python 层打印不再可能写进协议流。
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr
    print(
        f"[external-worker] backend={args.backend} pid={os.getpid()} ready",
        file=sys.stderr,
        flush=True,
    )

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("请求不是 JSON 对象")
            req_id = req.get("id")
            try:
                result = _handle(req, args.backend)
                resp: Dict[str, Any] = {"id": req_id, "ok": True, "result": result}
            except _Bad as exc:
                resp = {
                    "id": req_id,
                    "ok": False,
                    "error": {"code": "bad-request", "message": str(exc), "status": 400},
                }
            except Exception as exc:
                from .errors import APIError

                if isinstance(exc, APIError):
                    resp = {
                        "id": req_id,
                        "ok": False,
                        "error": {
                            "code": exc.code,
                            "message": exc.message,
                            "status": exc.status,
                        },
                    }
                else:
                    resp = {
                        "id": req_id,
                        "ok": False,
                        "error": {
                            "code": "backend-error",
                            "message": f"{type(exc).__name__}: {exc}",
                            "status": 500,
                        },
                    }
        except Exception as exc:  # 请求行本身不是合法 JSON
            resp = {
                "id": None,
                "ok": False,
                "error": {"code": "bad-request", "message": str(exc), "status": 400},
            }
        proto.write(json.dumps(resp, ensure_ascii=True) + "\n")
        proto.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
