"""框架后端用例：对每个已安装后端跑 sample 模型 + 阴性对照。

阴性对照（判据跑前写死）：构造该后端官方映射不含的节点类型，check 必须报
unsupported（ok=False）。这验证 check 的"真试用导入 + 逐节点判定"没有
谎报支持。
"""

from __future__ import annotations

import numpy as np
import pytest

import nir

from conftest import (
    b64_f32,
    f32_b64,
    nir_file_bytes,
    sample_run_payload,
)



# 每个后端一个"官方映射肯定不含"的节点类型（阴性对照用）
_UNSUPPORTED_PROBE = {
    # norse 映射无 LI（Linear 等）
    "norse": lambda: nir.LI(
        tau=np.array([0.02], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
    ),
    # snnTorch 映射无 LI
    "snntorch": lambda: nir.LI(
        tau=np.array([0.02], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
    ),
    # sinabs 映射不含神经元类型 CubaLIF（非神经元 Linear 可由通用 torch 执行）
    "sinabs": lambda: nir.CubaLIF(
        tau_syn=np.array([0.01], dtype=np.float32),
        tau_mem=np.array([0.02], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([1.0], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
        w_in=np.array([1.0], dtype=np.float32),
    ),
    # rockpool 官方 LI 转换把 tau 截断成整数（静默恒零输出），判不支持
    "rockpool": lambda: nir.LI(
        tau=np.array([0.02], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
    ),
    # nengo：2026-12-01 自研适配上线，映射覆盖 nir 1.0.8 全部可序列化节点
    # 类型，不存在"可序列化但不支持"的类型——类型级阴性对照在后端对象级做
    # （Identity 不可序列化，HTTP 边界上不可能出现），
    # 见 test_nengo.py::test_negative_unsupported_identity。
    # spyx 映射无 Delay（官方转换函数返回 None）
    "spyx": lambda: nir.Delay(delay=np.array([0.001], dtype=np.float32)),
    # brian2：自写映射覆盖 nir 1.0.8 全部可序列化节点类型，不存在"可序列化
    # 但不支持"的类型——类型级阴性对照在后端对象级做（Identity 不可序列化，
    # HTTP 边界上不可能出现），见 test_brian2.py::test_check_unsupported_identity。
}


def _installed(client):
    caps = client.get("/capabilities").json()["backends"]
    return [c["name"] for c in caps if c["installed"] and c["name"] != "reference"]


def graph_to_b64(graph) -> str:
    """NIRGraph → base64(.nir 字节)，用官方 nir.write 写内存缓冲。"""
    import base64
    import io

    buf = io.BytesIO()
    nir.write(buf, graph)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_installed_frameworks_run_sample(client, sample_graph_bytes):
    """对每个已安装框架后端：sample 模型能 run 且输出有限、形状一致。

    例外（如实记录）：spyx 官方 from_nir 有已知 bug（Linear/Affine 后面不是
    CubaLIF 时参数换算 UnboundLocalError），sample.nir 结尾是 Linear→Output，
    导入不了——期望 400 graph-unsupported，详见 test_other_backends.py。
    spinnaker2 同理（2026-12-01 实测）：官方 create_projections 要求权重层
    后面必须是神经元（图必须以"神经元 -> Output"结尾），sample.nir 结尾是
    lif→readout(Linear)→output，官方导入断言失败——期望 400
    graph-unsupported，详见 test_spinnaker2.py。
    jaxsnn 同理（2026-12-01 实测）：官方 from_nir 只支持 Input/CubaLIF/Linear，
    sample.nir 的 LIF 节点不在其中——期望 400 graph-unsupported，
    详见 test_jaxsnn.py。
    """
    frameworks = _installed(client)
    assert frameworks, "没有任何框架后端被安装（torch 系全缺）"
    ref_payload = sample_run_payload(sample_graph_bytes, "reference", steps=30)
    ref_shape = None
    for backend in frameworks:
        payload = sample_run_payload(sample_graph_bytes, backend, steps=30)
        r = client.post("/run", json_payload=payload)
        if backend in ("spinnaker2", "jaxsnn"):
            assert r.status == 400, f"{backend}: sample 应因官方限制被拒: {r.json()}"
            assert r.json()["error"]["code"] == "graph-unsupported"
            continue
        assert r.status == 200, f"{backend}: {r.json() if r.status != 200 else ''}"
        body = r.json()
        assert body["backend"] == backend
        rec = body["records"]["output"]
        out = b64_f32(rec["output"])
        assert np.all(np.isfinite(out)), f"{backend} 输出含非有限值"
        if ref_shape is None:
            ref_shape = client.post("/run", json_payload=ref_payload).json()[
                "records"
            ]["output"]["shape"]
        assert rec["shape"] == ref_shape, f"{backend} 输出形状与 reference 不一致"


def test_check_unsupported_node_negative_control(client, sample_graph_bytes):
    """阴性对照：构造该后端不支持的节点类型，check 必须报 unsupported。

    判据（跑前写死）：该类型不在该后端官方映射里 → 整图导入失败 →
    check.ok=False 且 unsupported 里含该节点、类型名正确。
    若判定有误（类型其实在官方映射里），本测试翻红。
    """
    frameworks = _installed(client)
    assert frameworks, "没有任何框架后端被安装"
    for backend in frameworks:
        if backend not in _UNSUPPORTED_PROBE:
            # 该后端覆盖全部可序列化节点类型（如 brian2 自写映射），
            # HTTP 级类型阴性对照不存在；对象级对照在各自测试文件里补。
            continue
        node = _UNSUPPORTED_PROBE[backend]()
        graph = nir.NIRGraph.from_list(node)
        r = client.post(
            "/check",
            json_payload={"nir": graph_to_b64(graph), "backend": backend},
        )
        assert r.status == 200
        body = r.json()
        assert body["ok"] is False, f"{backend} 竟然整图导入成功：{body}"
        assert body["unsupported"], f"{backend} 没有报出 unsupported 节点"
        types = {u["type"] for u in body["unsupported"]}
        assert type(node).__name__ in types, (
            f"{backend} 应报 {type(node).__name__} 不支持，实际: {body['unsupported']}"
        )


def test_reference_check_sample_ok(client, sample_graph_bytes):
    r = client.post(
        "/check", json_payload={"nir": sample_graph_bytes, "backend": "reference"}
    )
    assert r.status == 200
    assert r.json()["ok"] is True


def test_partial_framework_run_finite(client, sample_graph_bytes):
    """框架后端对含"映射外节点"的图也能跑（节点级退到通用 torch 实现）。

    图：input(2) → Linear(2→3) → LI(3) → Linear(3→1) → output。
    LI 不在 norse/snntorch 官方映射里——run 不得崩，输出必须有限。
    """
    frameworks = _installed(client)
    if not frameworks:
        pytest.skip("没有任何框架后端被安装")
    li = nir.LI(
        tau=np.array([0.02, 0.02, 0.02], dtype=np.float32),
        r=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        v_leak=np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    graph = nir.NIRGraph.from_list(
        nir.Linear(weight=np.ones((3, 2), dtype=np.float32)),
        li,
        nir.Linear(weight=np.ones((1, 3), dtype=np.float32)),
    )
    payload = {
        "nir": graph_to_b64(graph),
        "backend": frameworks[0],
        "dt": 1e-3,
        "steps": 10,
        "inputs": {"input": f32_b64(np.ones((1, 10, 2), dtype=np.float32) * 0.5)},
        "probes": ["li", "output"],
    }
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    recs = r.json()["records"]
    out = b64_f32(recs["output"]["output"])
    assert np.all(np.isfinite(out))
    v = b64_f32(recs["li"]["v"])
    assert np.all(np.isfinite(v))


def test_register_node_mapping_override(client):
    """register_node_mapping：注册的映射必须真的生效（载体活性断言）。

    给首个已装框架后端注册 Scale → 乘 999 的模块；跑一个含 Scale 的图，
    输出必须是 999（证明注册映射被调用，而不是走了通用实现）。
    阴性对照：删掉注册后同一图输出必须是 2（= x*scale），不是 999。
    """
    from spikevis_server.backends import _NODE_MAPPINGS, register_node_mapping

    frameworks = _installed(client)
    if not frameworks:
        pytest.skip("没有任何框架后端被安装")
    backend = frameworks[0]
    scale_node = nir.Scale(scale=np.array([2.0], dtype=np.float32))
    graph = nir.NIRGraph.from_list(scale_node)

    def factory(node, dt):
        import torch

        class Times999(torch.nn.Module):
            def forward(self, x):
                return x * 999.0

        return Times999()

    register_node_mapping(backend, nir.Scale, factory)
    try:
        payload = {
            "nir": graph_to_b64(graph),
            "backend": backend,
            "dt": 1e-3,
            "steps": 1,
            "inputs": {"input": f32_b64(np.array([[1.0]], dtype=np.float32))},
        }
        r = client.post("/run", json_payload=payload)
        assert r.status == 200, r.json()
        out = b64_f32(r.json()["records"]["output"]["output"]).reshape(-1)
        assert out[0] == 999.0, "注册映射没生效"
    finally:
        _NODE_MAPPINGS.get(backend, {}).pop(nir.Scale, None)  # 清理注册
    # 阴性对照：无注册时走通用实现，输出 = x*scale = 2（不是 999）
    payload = {
        "nir": graph_to_b64(graph),
        "backend": backend,
        "dt": 1e-3,
        "steps": 1,
        "inputs": {"input": f32_b64(np.array([[1.0]], dtype=np.float32))},
    }
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    out = b64_f32(r.json()["records"]["output"]["output"]).reshape(-1)
    assert out[0] == 2.0
    assert out[0] != 999.0
