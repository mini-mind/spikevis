"""服务端说明文字机器码（i18n 双语化）判据测试。

判据（任务书跑前写死）：
- 每个已安装后端的 META.note_code 非空（capabilities 与 meta 两条路径都对上）；
- /run 对 sample.nir 在 norse/snntorch/sinabs/spikingjelly/rockpool（装了才判）
  返回 note_code / note_params，且与旧键 notes 并存；
- /check 对含不支持节点的图，unsupported 条目带 reason_code；
  通用 torch 回退说明条目走 code（note_codes）；
- 服务错误（unknown backend / 401）在错误信封里带 message_code。
"""

from __future__ import annotations

import numpy as np
import pytest

import nir

from conftest import sample_run_payload


RUN_BACKENDS = ("norse", "snntorch", "sinabs", "spikingjelly", "rockpool")


def _graph_b64(g) -> str:
    """nir.NIRGraph -> base64(.nir)（与 HTTP 协议同一编码）。"""
    import base64
    import io

    buf = io.BytesIO()
    nir.write(buf, g)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _installed_names(client) -> set:
    caps = client.get("/capabilities", auth="valid")
    assert caps.status == 200
    return {
        b["name"] for b in caps.json()["backends"] if b.get("installed")
    }


# ---------------------------------------------------------------- capabilities

def test_installed_backend_meta_note_code_nonempty(client):
    """判据：每个已安装后端 META.note_code 非空；capabilities 顶层带 note_code/params。"""
    caps = client.get("/capabilities")
    assert caps.status == 200
    for entry in caps.json()["backends"]:
        if not entry.get("installed"):
            continue
        code = entry.get("note_code")
        assert code, f"{entry['name']} 已安装但 note_code 为空"
        assert isinstance(entry.get("note_params"), dict), entry
        meta = entry.get("meta") or {}
        assert meta.get("note_code") == code, (
            f"{entry['name']}: meta.note_code 与顶层 note_code 不一致"
        )


def test_uninstalled_placeholder_note_code(client):
    """未加载的已知后端（占位）也有机器码，供界面按语言渲染。"""
    caps = client.get("/capabilities")
    assert caps.status == 200
    for entry in caps.json()["backends"]:
        if entry.get("installed"):
            continue
        assert entry.get("note_code"), f"{entry['name']} 占位条目缺 note_code"


# ---------------------------------------------------------------- /run note_code

@pytest.mark.parametrize("backend", RUN_BACKENDS)
def test_run_returns_note_code_on_sample(client, sample_graph_bytes, backend):
    """判据：/run 对 sample.nir 返回 note_code（装了才判），与 notes 并存。"""
    if backend not in _installed_names(client):
        pytest.skip(f"{backend} 未安装")
    payload = sample_run_payload(sample_graph_bytes, backend, steps=10)
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    body = r.json()
    assert isinstance(body.get("note_code"), str) and body["note_code"], body.get("notes")
    assert isinstance(body.get("note_params"), dict)
    # 旧键并存（CLI / 日志 / 既有测试依赖）
    assert "notes" in body


# ---------------------------------------------------------------- /check codes

def _conv1d_graph_b64() -> str:
    """构造一个合法的 Conv1d 小图（.nir base64）：check 应说明走通用 torch 实现。"""
    conv = nir.Conv1d(
        input_shape=10,
        weight=np.ones((4, 3, 3), dtype=np.float32),
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=np.zeros((4,), dtype=np.float32),
    )
    conv.input_type = {"input": np.array([3, 10])}
    conv.output_type = {"output": np.array([4, 8])}
    g = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([3, 10])}),
            "c1": conv,
            "output": nir.Output(output_type={"output": np.array([4, 8])}),
        },
        edges=[("input", "c1"), ("c1", "output")],
        type_check=False,
    )
    return _graph_b64(g)


@pytest.mark.parametrize("backend", ("snntorch", "norse"))
def test_check_generic_torch_fallback_note_code(client, backend):
    """判据：后端自己的说明条目（Conv1d 走通用 torch 实现）必须走 code。"""
    if backend not in _installed_names(client):
        pytest.skip(f"{backend} 未安装")
    r = client.post(
        "/check",
        json_payload={"nir": _conv1d_graph_b64(), "backend": backend},
    )
    assert r.status == 200, r.json()
    body = r.json()
    assert body["ok"] is True, body
    codes = body.get("note_codes") or []
    assert any(
        c.get("code") == "check.genericTorchFallback"
        and c.get("params", {}).get("node") == "c1"
        and c.get("params", {}).get("type") == "Conv1d"
        for c in codes
    ), codes
    # 旧键 notes 仍在
    assert body.get("notes"), body


def test_check_unsupported_reason_code(client):
    """判据：/check 对含不支持节点的图，unsupported 条目带 reason_code。

    给一张含 nir.I 神经元（电流输入神经元）的图打到 snntorch：
    snntorch 的映射不含该神经元类型，reason_code 应为 unsupported.typeNotSupported。
    """
    if "snntorch" not in _installed_names(client):
        pytest.skip("snntorch 未安装")
    inode = nir.I(r=np.ones((2,), dtype=np.float32))
    inode.input_type = {"input": np.array([2])}
    inode.output_type = {"output": np.array([2])}
    g = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "n1": inode,
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "n1"), ("n1", "output")],
        type_check=False,
    )
    r = client.post(
        "/check",
        json_payload={"nir": _graph_b64(g), "backend": "snntorch"},
    )
    assert r.status == 200, r.json()
    body = r.json()
    assert body["ok"] is False
    unsupported = body["unsupported"]
    assert unsupported, body
    for u in unsupported:
        assert u.get("reason_code"), f"unsupported 条目缺 reason_code: {u}"
    assert any(
        u["reason_code"] == "unsupported.typeNotSupported" and u["node"] == "n1"
        for u in unsupported
    ), unsupported


# ---------------------------------------------------------------- 错误信封机器码

def test_unknown_backend_error_message_code(client, sample_graph_bytes):
    r = client.post(
        "/check",
        json_payload={"nir": sample_graph_bytes, "backend": "no-such-backend"},
    )
    assert r.status == 400
    err = r.json()["error"]
    assert err["code"] == "unknown-backend"
    assert err.get("message_code") == "error.unknownBackend"
    assert err.get("message_params", {}).get("name") == "no-such-backend"
    # 原文保留（CLI / 日志用）
    assert "no-such-backend" in err["message"]


def test_unauthorized_error_message_code(client, sample_graph_bytes):
    r = client.post(
        "/check",
        json_payload={"nir": sample_graph_bytes, "backend": "reference"},
        auth="wrong",
    )
    assert r.status == 401
    err = r.json()["error"]
    assert err.get("message_code") == "error.unauthorized"
