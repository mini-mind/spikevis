"""pytest 公共设施。

- 进程级纪律：CUDA_VISIBLE_DEVICES 在导入 torch 前置空（全 CPU）；
- 内存客户端：直连 ASGI 应用（协议与真实 HTTP 一致）。starlette 自带的
  TestClient 需要 httpx，而服务依赖组里没有 httpx，也不许本施工方加装包，
  所以用等价的最小 ASGI 驱动器（请求头/状态码/JSON 语义完全一致）；
- 真实服务的启停测试只按自己记录的 PID 管理，随机空闲端口绑 127.0.0.1。
"""

from __future__ import annotations

import base64
import json
import os
import socket
import sys

# 必须在导入 torch/norse 等之前藏起 CUDA（P32/纪律：全 CPU）
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest

# 让测试能直接 import 服务包（不依赖安装布局）
SERVER_PKG_DIR = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.abspath(SERVER_PKG_DIR))

SAMPLE_NIR = "/home/ravin/projects/spikevis/public/samples/sample.nir"
CUBA_CONV_NIR = "/home/ravin/projects/spikevis/test/output/sim/cuba_conv.nir"

TOKEN = "test-token-0123456789abcdef"


# ---------------------------------------------------------------- 编解码工具

def f32_b64(arr) -> str:
    return base64.b64encode(
        np.ascontiguousarray(arr, dtype="<f4").tobytes()
    ).decode("ascii")


def b64_f32(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f4").copy()


def nir_file_bytes(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def read_nir(path: str):
    import nir

    return nir.read(path)


def poisson_inputs(rng_seed: int, feat_shapes, steps: int, dt: float, rates_hz):
    """固定种子的泊松脉冲输入（跨后端对比用，判据跑前写死）。

    返回 {节点名: (1, T, N) float32}，同一形状的图输入在所有后端间完全一致。
    """
    rng = np.random.default_rng(rng_seed)
    out = {}
    for name, shape in feat_shapes.items():
        n = int(np.prod(shape)) if shape else 1
        # 每个神经元的发放率：按序循环取 rates_hz
        rates = np.array([rates_hz[i % len(rates_hz)] for i in range(n)])
        p = np.minimum(rates * dt, 1.0)
        spikes = (rng.random((steps, n)) < p[None, :]).astype(np.float32)
        out[name] = spikes.reshape(1, steps, n)
    return out


# ---------------------------------------------------------------- ASGI 客户端

class ASGIResponse:
    def __init__(self):
        self.status = None
        self.headers = {}
        self.body = b""

    def json(self):
        return json.loads(self.body.decode("utf-8"))

    @property
    def content(self) -> bytes:
        return self.body


class MemoryClient:
    """最小 ASGI 驱动器：与 starlette TestClient 同语义（内存内，不开端口）。"""

    def __init__(self, app, token: str = TOKEN):
        self.app = app
        self.token = token

    def request(self, method: str, path: str, json_payload=None, auth: str = "valid"):
        import asyncio

        headers = [(b"host", b"testserver")]
        body = b""
        if json_payload is not None:
            body = json.dumps(json_payload).encode("utf-8")
            headers.append((b"content-type", b"application/json"))
        if auth == "valid":
            headers.append((b"authorization", f"Bearer {self.token}".encode()))
        elif auth == "none":
            pass
        elif auth == "wrong":
            headers.append((b"authorization", b"Bearer wrong-token"))
        elif auth.startswith("raw:"):
            headers.append((b"authorization", auth[4:].encode()))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "server": ("testserver", 80),
            "client": ("testclient", 12345),
            "headers": headers,
        }
        resp = ASGIResponse()

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            if message["type"] == "http.response.start":
                resp.status = message["status"]
                for k, v in message.get("headers", []):
                    key = k.decode().lower()
                    val = v.decode()
                    resp.headers[key] = (
                        resp.headers[key] + "," + val if key in resp.headers else val
                    )
            elif message["type"] == "http.response.body":
                resp.body += message.get("body", b"")

        async def drive():
            await self.app(scope, receive, send)

        asyncio.run(drive())
        return resp

    def get(self, path: str, **kw):
        return self.request("GET", path, **kw)

    def post(self, path: str, json_payload=None, **kw):
        return self.request("POST", path, json_payload=json_payload, **kw)


# ---------------------------------------------------------------- 夹具

@pytest.fixture()
def sample_graph_bytes() -> str:
    return nir_file_bytes(SAMPLE_NIR)


@pytest.fixture()
def client():
    """默认配置的内存客户端（不开 custom）。"""
    from spikevis_server.app import ServerState, create_app
    from spikevis_server.auth import BearerAuth
    from spikevis_server.backends import load_default_backends

    load_default_backends(None)  # 装到注册表里；缺依赖的后端会打印并跳过
    state = ServerState(auth=BearerAuth(TOKEN), allow_custom=False)
    return MemoryClient(create_app(state))


@pytest.fixture()
def client_custom():
    from spikevis_server.app import ServerState, create_app
    from spikevis_server.auth import BearerAuth

    state = ServerState(auth=BearerAuth(TOKEN), allow_custom=True)
    return MemoryClient(create_app(state))


@pytest.fixture()
def installed_backends():
    """已安装（可 import）的后端名列表。"""
    from spikevis_server.backends import backend_capabilities

    caps = backend_capabilities()
    return [c["name"] for c in caps if c["installed"]]


def sample_run_payload(sample_graph_bytes: str, backend: str, steps: int = 20,
                       dt: float = 1e-3, seed: int = 20261130):
    """sample.nir 的标准 run/check 请求体（固定种子输入）。"""
    graph = read_nir(SAMPLE_NIR)
    n = int(np.prod(graph.nodes["input"].input_type["input"]))
    rng = np.random.default_rng(seed)
    data = (rng.random((1, steps, n)) < 0.1).astype(np.float32)
    return {
        "nir": sample_graph_bytes,
        "backend": backend,
        "dt": dt,
        "steps": steps,
        "inputs": {"input": f32_b64(data)},
    }


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
