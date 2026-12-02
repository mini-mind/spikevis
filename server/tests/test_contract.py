"""契约测试：HTTP 形状、鉴权、错误码、export-data 往返（内存 ASGI 客户端）。"""

from __future__ import annotations

import base64
import tempfile
import numpy as np
import pytest

import nir

from conftest import (
    SAMPLE_NIR,
    TOKEN,
    b64_f32,
    f32_b64,
    nir_file_bytes,
    sample_run_payload,
)



# ---------------------------------------------------------------- 鉴权

def test_health_no_auth(client):
    r = client.get("/health", auth="none")
    assert r.status == 200
    body = r.json()
    assert body["ok"] is True
    assert isinstance(body["version"], str)


def test_no_token_401(client, sample_graph_bytes):
    r = client.post(
        "/check", json_payload={"nir": sample_graph_bytes, "backend": "reference"},
        auth="none",
    )
    assert r.status == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_wrong_token_401(client, sample_graph_bytes):
    r = client.post(
        "/check", json_payload={"nir": sample_graph_bytes, "backend": "reference"},
        auth="wrong",
    )
    assert r.status == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_malformed_auth_header_401(client):
    r = client.get("/capabilities", auth="raw:Token abc")
    assert r.status == 401


# ---------------------------------------------------------------- capabilities

def test_capabilities_shape(client, installed_backends):
    from spikevis_server.backends.registry import SPECS

    r = client.get("/capabilities")
    assert r.status == 200
    body = r.json()
    names = [b["name"] for b in body["backends"]]
    # 与注册表 SPECS 的冻结顺序对账（新内置后端往 SPECS 插一条即自动过）
    assert names == [spec.display_name() for spec in SPECS]
    by_name = {b["name"]: b for b in body["backends"]}
    # reference 自带，永远可用
    assert by_name["reference"]["installed"] is True
    assert by_name["reference"]["version"] is not None
    # 未安装的后端：installed:false，不报错（500 之类），带原因
    for name in ("norse", "snntorch", "sinabs", "lava-dl"):
        entry = by_name[name]
        if name not in installed_backends:
            assert entry["installed"] is False
            assert entry["error"] is None or isinstance(entry["error"], str)


# ---------------------------------------------------------------- check

def test_check_reference_sample_ok(client, sample_graph_bytes):
    r = client.post(
        "/check", json_payload={"nir": sample_graph_bytes, "backend": "reference"}
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is True
    assert sorted(body["supported"]) == ["hidden", "lif", "readout"]
    assert body["unsupported"] == []
    assert body["error"] is None


def test_check_unknown_backend(client, sample_graph_bytes):
    r = client.post(
        "/check", json_payload={"nir": sample_graph_bytes, "backend": "no-such"}
    )
    assert r.status == 400
    assert r.json()["error"]["code"] == "unknown-backend"


def test_check_bad_nir(client):
    r = client.post(
        "/check",
        json_payload={
            "nir": base64.b64encode(b"not-a-nir-file").decode(),
            "backend": "reference",
        },
    )
    assert r.status == 400
    assert r.json()["error"]["code"] == "bad-nir"


def test_check_uninstalled_backend_clear_error(client):
    """未安装后端的 check：400 backend-unavailable，不是 500。"""
    from spikevis_server.backends import backend_capabilities

    caps = {c["name"]: c for c in backend_capabilities()}
    missing = [n for n, c in caps.items() if not c["installed"]]
    if not missing:
        pytest.skip("所有后端都已安装")
    r = client.post(
        "/check",
        json_payload={"nir": nir_file_bytes(SAMPLE_NIR), "backend": missing[0]},
    )
    assert r.status == 400
    assert r.json()["error"]["code"] == "backend-unavailable"


# ---------------------------------------------------------------- run

def test_run_reference_sample(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "reference", steps=20)
    r = client.post("/run", json_payload=payload)
    assert r.status == 200
    body = r.json()
    assert body["backend"] == "reference"
    assert body["dt"] == pytest.approx(1e-3)
    assert body["steps"] == 20
    rec = body["records"]["output"]
    assert rec["shape"] == [1, 20, 2]
    out = b64_f32(rec["output"]).reshape(1, 20, 2)
    assert np.all(np.isfinite(out))
    assert set(out.flatten()) <= {0.0, 1.0}  # LIF 输出是 0/1 脉冲


def test_run_probe_node_and_v(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "reference", steps=20)
    payload["probes"] = ["lif", "output"]
    r = client.post("/run", json_payload=payload)
    assert r.status == 200
    recs = r.json()["records"]
    assert set(recs) == {"lif", "output"}
    assert recs["lif"]["shape"] == [1, 20, 8]
    assert "v" in recs["lif"]
    v = b64_f32(recs["lif"]["v"]).reshape(1, 20, 8)
    assert np.all(np.isfinite(v))
    # output 探针没有膜电位
    assert "v" not in recs["output"]


def test_run_bad_input_length(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "reference", steps=20)
    payload["inputs"] = {"input": f32_b64(np.zeros(7, dtype=np.float32))}
    r = client.post("/run", json_payload=payload)
    assert r.status == 400
    assert r.json()["error"]["code"] == "bad-input"
    assert "长度" in r.json()["error"]["message"]


def test_run_missing_input_node(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "reference", steps=20)
    del payload["inputs"]["input"]
    r = client.post("/run", json_payload=payload)
    assert r.status == 400
    assert r.json()["error"]["code"] == "bad-input"


def test_run_bad_probe_node(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "reference", steps=5)
    payload["probes"] = ["no-such-node"]
    r = client.post("/run", json_payload=payload)
    assert r.status == 400
    assert r.json()["error"]["code"] == "bad-input"


def test_run_too_large_413(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "reference")
    # sample 总神经元 = 8(hidden)+8(lif)+2(readout)+2(output) = 20
    payload["steps"] = 2_000_001  # 20 * 2000001 > 2e7
    payload["inputs"] = {"input": f32_b64(np.zeros(4, dtype=np.float32))}
    r = client.post("/run", json_payload=payload)
    assert r.status == 413
    assert r.json()["error"]["code"] == "too-large"


# ---------------------------------------------------------------- custom

CUSTOM_PASSTHROUGH = """
# 自定义 LIF：直接透传输入（判据：run 仍成功且输出有限）
def make(node, dt):
    import torch
    class Passthrough(torch.nn.Module):
        def forward(self, x):
            return x
    return Passthrough()
"""


def test_custom_disabled_403(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "reference", steps=5)
    payload["custom"] = {"lif": CUSTOM_PASSTHROUGH}
    r = client.post("/run", json_payload=payload)
    assert r.status == 403
    assert r.json()["error"]["code"] == "custom-disabled"


def _a_torch_backend():
    from spikevis_server.backends import backend_capabilities

    caps = {c["name"]: c for c in backend_capabilities()}
    for name in ("norse", "snntorch", "sinabs"):
        if caps.get(name, {}).get("installed"):
            return name
    return None


def test_custom_enabled_runs(client_custom, sample_graph_bytes):
    backend = _a_torch_backend()
    if backend is None:
        pytest.skip("没有已安装的 torch 系后端")
    payload = sample_run_payload(sample_graph_bytes, backend, steps=5)
    payload["custom"] = {"lif": CUSTOM_PASSTHROUGH}
    r = client_custom.post("/run", json_payload=payload)
    assert r.status == 200
    recs = r.json()["records"]
    assert np.all(np.isfinite(b64_f32(recs["output"]["output"])))


def test_custom_invalid_source_400(client_custom, sample_graph_bytes):
    backend = _a_torch_backend()
    if backend is None:
        pytest.skip("没有已安装的 torch 系后端")
    payload = sample_run_payload(sample_graph_bytes, backend, steps=5)
    payload["custom"] = {"lif": "def not_make(x):\n    return x"}
    r = client_custom.post("/run", json_payload=payload)
    assert r.status == 400
    assert r.json()["error"]["code"] == "custom-invalid"


def test_custom_only_torch_backends(client_custom, sample_graph_bytes):
    """custom 只对 torch 系后端有意义；reference 是 numpy，明确拒绝。"""
    payload = sample_run_payload(sample_graph_bytes, "reference", steps=5)
    payload["custom"] = {"lif": CUSTOM_PASSTHROUGH}
    r = client_custom.post("/run", json_payload=payload)
    assert r.status == 400
    assert r.json()["error"]["code"] in ("custom-unsupported", "custom-invalid")


# ---------------------------------------------------------------- export-data

def test_export_data_roundtrip(client, sample_graph_bytes):
    """export-data 的 HDF5 必须能被官方 nir.read_data 读回，且数值与 /run 一致。"""
    payload = sample_run_payload(sample_graph_bytes, "reference", steps=20)
    payload["probes"] = ["lif", "output"]
    r_run = client.post("/run", json_payload=payload)
    assert r_run.status == 200
    run_recs = r_run.json()["records"]

    r_exp = client.post("/export-data", json_payload=payload)
    assert r_exp.status == 200
    assert r_exp.headers.get("content-type", "").startswith("application/x-hdf5")
    blob = r_exp.content
    assert len(blob) > 0

    with tempfile.NamedTemporaryFile(suffix=".hdf5", delete=False) as f:
        f.write(blob)
        path = f.name
    graph_data = nir.read_data(path)
    # 读回的节点集合 = 探针集合
    assert set(graph_data.nodes.keys()) == {"lif", "output"}
    for name in ("lif", "output"):
        node_data = graph_data.nodes[name]
        obs = node_data.observables
        assert "output" in obs
        got = obs["output"]
        assert isinstance(got, nir.TimeGriddedData)
        assert got.dt == pytest.approx(1e-3)
        expect = b64_f32(run_recs[name]["output"]).reshape(
            got.data.shape
        )
        assert np.array_equal(got.data.astype(np.float32), expect), name
        if name == "lif":
            assert "v" in obs  # 参照后端 LIF 带膜电位
            v_expect = b64_f32(run_recs[name]["v"]).reshape(obs["v"].data.shape)
            assert np.array_equal(obs["v"].data.astype(np.float32), v_expect)


# ---------------------------------------------------------------- 路由与方法

def test_unknown_route_404_envelope(client):
    r = client.get("/no-such-route")
    assert r.status == 404
    assert r.json()["error"]["code"] == "not-found"


def test_wrong_method_405(client):
    r = client.request("POST", "/health", json_payload={})
    assert r.status == 405
    assert r.json()["error"]["code"] == "method-not-allowed"


def test_non_json_body_400(client):
    r = client.request("POST", "/check")
    assert r.status == 400
    assert r.json()["error"]["code"] == "bad-request"
