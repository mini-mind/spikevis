"""brian2 后端用例（判据跑前写死，数字由探针预演定标）。

- 能力表 installed=True、有版本号与 notes；
- sample 模型经 /run 成功、有限、形状与 reference 一致；
- I 节点恒流下与 reference 差 ≤ 1e-4（euler 对线性 ODE v'=r*I 是精确的）；
- LIF 与 reference 差非零（euler vs 精确指数解的框架差异）但脉冲数量级一致；
- 含回边模型（recurrent.nir）run 成功且回边通路有活性（有发放）；
- 阴性对照/收敛性：dt 减半时 LIF 膜电位与 reference 的差变小（euler 一阶收敛）；
- check 对不支持节点（Identity，不可序列化，走后端对象级调用）给 reason；
- 同一步 neuron→无状态→neuron 的两波次推进正确（有活性且与 reference 有
  非零框架差）；
- cuba_conv（conv+pool+cubalif 多维形状）形状与 reference 一致、有限。

定标探针实测（2026-12-01，euler 固定）：I 节点 maxdev=1.7e-8；LIF（恒流 2.0、
tau=0.02、60 步）发放步 [13,27,41,55] 与 reference 完全一致、v maxdev=0.0174；
dt 减半后 maxdev=0.0086（精确减半，一阶收敛）；recurrent 强输入 15/15 发放。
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

RECURRENT_NIR = "/home/ravin/projects/spikevis/test/output/sim/recurrent.nir"
CUBA_CONV_NIR = "/home/ravin/projects/spikevis/test/output/sim/cuba_conv.nir"


def _brian2_available() -> bool:
    from spikevis_server.backends import get_backend, load_default_backends

    load_default_backends(None)
    backend = get_backend("brian2")
    if backend is None:
        return False
    ok, _ = backend.available()
    return ok


pytestmark = pytest.mark.skipif(
    not _brian2_available(), reason="brian2 未安装（ capability 表里 installed=False）"
)


def _backends():
    from spikevis_server.backends import get_backend, load_default_backends

    load_default_backends(None)
    return get_backend("brian2"), get_backend("reference")


def _lif_graph(tau: float = 0.02, r: float = 1.0, vth: float = 1.0) -> nir.NIRGraph:
    lif = nir.LIF(
        tau=np.array([tau], dtype=np.float32),
        r=np.array([r], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([vth], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    return nir.NIRGraph.from_list(lif)


# 判据（跑前写死）：定标探针实测 1.7e-8，余量充足
I_NODE_MAXDEV_TOL = 1e-4
# 判据（跑前写死）：脉冲数量级窗口（定标实测比值 1.0；窗口放宽到 5 倍）
SPIKE_RATIO_LO, SPIKE_RATIO_HI = 0.2, 5.0
# 判据（跑前写死）：LIF euler 与参照的膜电位差非零且有界（定标实测 0.0174）
LIF_MAXDEV_LO, LIF_MAXDEV_HI = 0.0, 0.2
# 判据（跑前写死）：两波次 CubaLI 膜电位差非零且有界（定标实测 0.0021）
WAVE_MAXDEV_LO, WAVE_MAXDEV_HI = 0.0, 0.05


# ---------------------------------------------------------------- 能力表

def test_capabilities_brian2_installed(client):
    caps = {c["name"]: c for c in client.get("/capabilities").json()["backends"]}
    assert "brian2" in caps, f"capabilities 缺 brian2: {list(caps)}"
    entry = caps["brian2"]
    assert entry["installed"] is True, entry
    assert entry["version"], "brian2 缺版本号"
    assert "notes" in entry and "euler" in entry["notes"], entry.get("notes")


# ---------------------------------------------------------------- sample run

def test_sample_run_ok_and_shape_matches_reference(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "brian2", steps=30)
    payload["probes"] = ["output", "lif"]
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    body = r.json()
    assert body["backend"] == "brian2"

    ref_payload = sample_run_payload(sample_graph_bytes, "reference", steps=30)
    ref_payload["probes"] = ["output", "lif"]
    r_ref = client.post("/run", json_payload=ref_payload)
    assert r_ref.status == 200

    rec = body["records"]
    out = b64_f32(rec["output"]["output"])
    ref_shape = r_ref.json()["records"]["output"]["shape"]
    assert rec["output"]["shape"] == ref_shape, (
        f"{rec['output']['shape']} vs reference {ref_shape}"
    )
    assert len(rec["output"]["shape"]) == 3
    assert rec["output"]["shape"][0] == 1 and rec["output"]["shape"][2] == 2  # (1, T, N)
    assert out.size == int(np.prod(rec["output"]["shape"]))
    assert np.all(np.isfinite(out)), "sample 输出含非有限值"
    v = b64_f32(rec["lif"]["v"])
    assert np.all(np.isfinite(v)), "lif 膜电位含非有限值"


# ---------------------------------------------------------------- ③ I 节点

def test_i_node_matches_reference_within_1e4():
    b2, ref = _backends()
    graph = nir.NIRGraph.from_list(nir.I(r=np.array([1.2], dtype=np.float32)))
    data = {"input": np.full((1, 50, 1), 0.5, dtype=np.float32)}
    rr = ref.run(graph, dict(data), dt=1e-3, probes=["i"])
    rb = b2.run(graph, dict(data), dt=1e-3, probes=["i"])
    maxdev = float(np.abs(rb["i"]["output"] - rr["i"]["output"]).max())
    assert maxdev <= I_NODE_MAXDEV_TOL, (
        f"I 节点与 reference 最大偏差 {maxdev:.3g} 超过 {I_NODE_MAXDEV_TOL}"
        "（euler 对 v'=r*I 应精确）"
    )


# ---------------------------------------------------------------- ④ LIF 差异

def test_lif_differs_from_reference_but_spikes_same_order():
    b2, ref = _backends()
    graph = _lif_graph()
    data = {"input": np.full((1, 60, 1), 2.0, dtype=np.float32)}
    rr = ref.run(graph, dict(data), dt=1e-3, probes=["lif"])
    rb = b2.run(graph, dict(data), dt=1e-3, probes=["lif"])
    n_ref = int((rr["lif"]["output"] > 0.5).sum())
    n_b2 = int((rb["lif"]["output"] > 0.5).sum())
    maxdev = float(np.abs(rb["lif"]["v"] - rr["lif"]["v"]).max())
    # 判据（跑前写死）：两边都有发放、数量级一致、膜电位差非零且有界
    assert n_ref > 0 and n_b2 > 0, f"发放为 0：ref={n_ref}, brian2={n_b2}"
    ratio = n_b2 / n_ref
    assert SPIKE_RATIO_LO <= ratio <= SPIKE_RATIO_HI, (
        f"脉冲数量级不一致：ref={n_ref}, brian2={n_b2}, 比值 {ratio:.2f}"
    )
    assert LIF_MAXDEV_LO < maxdev < LIF_MAXDEV_HI, (
        f"LIF 膜电位最大偏差 {maxdev:.4g} 不在 ({LIF_MAXDEV_LO}, {LIF_MAXDEV_HI})"
    )
    print(f"[brian2] LIF vs reference: spikes ref={n_ref} brian2={n_b2}, "
          f"v maxdev={maxdev:.4g}（euler vs 精确指数解的框架差异）")


# ---------------------------------------------------------------- ⑤ 回边

def test_recurrent_back_edge_runs(client):
    graph = nir.read(RECURRENT_NIR)
    rng = np.random.default_rng(1)
    data = (rng.random((1, 60, 3)) < 0.8).astype(np.float32)
    payload = {
        "nir": nir_file_bytes(RECURRENT_NIR),
        "backend": "brian2",
        "dt": 1e-3,
        "steps": 60,
        "inputs": {"input": f32_b64(data)},
        "probes": ["lif1", "output"],
    }
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    rec = r.json()["records"]
    v = b64_f32(rec["lif1"]["v"])
    out = b64_f32(rec["output"]["output"])
    assert np.all(np.isfinite(v)) and np.all(np.isfinite(out)), "回边模型输出非有限"
    n_spikes = int((b64_f32(rec["lif1"]["output"]) > 0.5).sum())
    assert n_spikes > 0, "回边通路无活性（强输入下 lif1 没有发放）"
    # 与 reference 比脉冲数量（判据跑前写死：比值窗口 [0.5, 2]）
    ref_payload = dict(payload)
    ref_payload["backend"] = "reference"
    r_ref = client.post("/run", json_payload=ref_payload)
    assert r_ref.status == 200
    n_ref = int((b64_f32(r_ref.json()["records"]["lif1"]["output"]) > 0.5).sum())
    ratio = n_spikes / n_ref
    assert 0.5 <= ratio <= 2.0, (
        f"recurrent 发放数量级不一致：ref={n_ref}, brian2={n_spikes}"
    )
    print(f"[brian2] recurrent.nir: spikes ref={n_ref} brian2={n_spikes}")


# ---------------------------------------------------------------- ⑥ 收敛性

def test_euler_convergence_dt_halving():
    """阴性对照/收敛性：dt 减半时 LIF 膜电位与 reference 的差变小。

    同一物理时长 40ms、同一恒流输入；各自 dt 下与各自的 reference 比，
    按 brian(dt/2) 的奇数步（= (k+1)*dt 时刻）与 reference(dt) 对齐。
    判据（跑前写死）：maxdev(dt/2) < maxdev(dt)。
    """
    b2, ref = _backends()
    graph = _lif_graph()
    data1 = {"input": np.full((1, 40, 1), 2.0, dtype=np.float32)}
    data2 = {"input": np.full((1, 80, 1), 2.0, dtype=np.float32)}
    rr1 = ref.run(graph, dict(data1), dt=1e-3, probes=["lif"])
    rb1 = b2.run(graph, dict(data1), dt=1e-3, probes=["lif"])
    rr2 = ref.run(graph, dict(data2), dt=5e-4, probes=["lif"])
    rb2 = b2.run(graph, dict(data2), dt=5e-4, probes=["lif"])
    d1 = float(np.abs(rb1["lif"]["v"] - rr1["lif"]["v"]).max())
    vb2 = rb2["lif"]["v"].reshape(80, 1)[1::2]          # 时刻 (k+1)*1e-3
    vr2 = rr2["lif"]["v"].reshape(80, 1)[1::2][: len(vb2)]
    d2 = float(np.abs(vb2 - vr2).max())
    assert d2 < d1, (
        f"euler 未收敛：maxdev(dt=1e-3)={d1:.4g} 不大于 maxdev(dt=5e-4)={d2:.4g}"
    )
    print(f"[brian2] euler 收敛：maxdev(dt=1e-3)={d1:.4g} -> maxdev(dt=5e-4)={d2:.4g}")


# ---------------------------------------------------------------- ⑦ 阴性对照

def test_check_unsupported_identity():
    """brian2 的映射覆盖 nir 1.0.8 全部可序列化类型；Identity 不可序列化
    （HTTP 边界上不可能出现），只能在后端对象级做类型阴性对照。"""
    from spikevis_server.backends import get_backend
    from nir.ir.graph import Identity

    b2 = get_backend("brian2")
    node = Identity(input_type={"input": np.array([4])})
    graph = nir.NIRGraph(nodes={"ident": node}, edges=[], type_check=False)
    res = b2.check(graph)
    assert res.ok is False, "check 竟然对 Identity 报支持"
    hits = [u for u in res.unsupported if u.node == "ident"]
    assert hits, f"unsupported 里没有 ident: {res.unsupported}"
    assert hits[0].type == "Identity"
    assert hits[0].reason, "缺 reason"
    print(f"[brian2] check 阴性对照 reason: {hits[0].reason}")


# ---------------------------------------------------------------- 两波次

def test_two_wave_neuron_stateless_neuron():
    """同一步 neuron→无状态→neuron（IF→Scale→CubaLI）：两波次推进正确。"""
    b2, ref = _backends()
    if1 = nir.IF(
        r=np.full(3, 500.0, dtype=np.float32),
        v_threshold=np.full(3, 2.0, dtype=np.float32),
        v_reset=np.zeros(3, dtype=np.float32),
    )
    sc1 = nir.Scale(scale=np.array([0.1, 0.2, 0.3], dtype=np.float32))
    cb1 = nir.CubaLI(
        tau_syn=np.full(3, 0.005, dtype=np.float32),
        tau_mem=np.full(3, 0.02, dtype=np.float32),
        r=np.full(3, 0.8, dtype=np.float32),
        v_leak=np.full(3, 0.05, dtype=np.float32),
        w_in=np.ones(3, dtype=np.float32),
    )
    graph = nir.NIRGraph.from_list(if1, sc1, cb1)
    rng = np.random.default_rng(3)
    data = (rng.random((1, 40, 3)) < 0.5).astype(np.float32) * 0.5
    rr = ref.run(graph, {"input": data.copy()}, dt=1e-3,
                 probes=["if", "cubali", "output"])
    rb = b2.run(graph, {"input": data.copy()}, dt=1e-3,
                probes=["if", "cubali", "output"])
    n_ref = int((rr["if"]["output"] > 0.5).sum())
    n_b2 = int((rb["if"]["output"] > 0.5).sum())
    assert n_ref > 0 and n_b2 > 0, "IF 无发放（波次通路无活性）"
    assert SPIKE_RATIO_LO <= n_b2 / n_ref <= SPIKE_RATIO_HI
    maxdev = float(np.abs(rb["cubali"]["v"] - rr["cubali"]["v"]).max())
    assert WAVE_MAXDEV_LO < maxdev < WAVE_MAXDEV_HI, (
        f"两波次 CubaLI 膜电位偏差 {maxdev:.4g} 不在 "
        f"({WAVE_MAXDEV_LO}, {WAVE_MAXDEV_HI})（若为 0 说明波次没走 brian 积分器）"
    )
    print(f"[brian2] 两波次: IF spikes ref={n_ref} brian2={n_b2}, "
          f"cubali v maxdev={maxdev:.4g}")


# ---------------------------------------------------------------- cuba_conv

def test_cuba_conv_shape_and_finite():
    """conv2d → cubalif → avgpool → flatten → affine 的多维形状通路。"""
    b2, ref = _backends()
    graph = nir.read(CUBA_CONV_NIR)
    rng = np.random.default_rng(5)
    data = (rng.random((1, 20, 2, 8, 8)) < 0.5).astype(np.float32)
    probes = ["cubalif1", "output"]
    rr = ref.run(graph, {"input": data.copy()}, dt=1e-3, probes=probes)
    rb = b2.run(graph, {"input": data.copy()}, dt=1e-3, probes=probes)
    for p in probes:
        assert rb[p]["output"].shape == rr[p]["output"].shape, (
            f"{p} 形状不一致: {rb[p]['output'].shape} vs {rr[p]['output'].shape}"
        )
        assert np.all(np.isfinite(rb[p]["output"])), f"{p} 输出非有限"
    n_ref = int((rr["cubalif1"]["output"] > 0.5).sum())
    n_b2 = int((rb["cubalif1"]["output"] > 0.5).sum())
    assert n_ref > 0 and n_b2 > 0, "cuba_conv 的 cubalif1 无发放（通路无活性）"
    print(f"[brian2] cuba_conv: cubalif1 spikes ref={n_ref} brian2={n_b2}")
