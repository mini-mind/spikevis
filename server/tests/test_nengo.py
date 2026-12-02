"""nengo 后端用例（判据跑前写死，数字由定标探针给出，2026-12-01）。

背景：nengo 4.1.0 无官方 NIR 适配（官网只有手写示例代码），本后端按用户
裁定自研——神经元按 NIR 方程写成 nengo NeuronType 子类（Nengo 内置 LIF
同款精确指数解离散化，tau_ref=0），交给 nengo.Simulator 按请求 dt 推进，
详见 backends/nengo.py 头注。

定标探针实测（本机，nengo==4.1.0）：
- LIF tau=0.02、r=1、恒流 1.5、阈值 1、dt=1e-3、100 步：首步膜电位
  0.0731559（精确解值），发放步 [21, 43, 65, 87]，与 reference 完全一致；
- 全部节点与 reference 的差异都在 float32 精度地板上（离散化与参照数学
  重合）：I 1.7e-8 / LIF 1.2e-7~3.6e-7 / LI 8.9e-7 / CubaLI 1.8e-7 /
  CubaLIF 6e-7 / IF 0（两侧同为欧拉精确解，落盘后逐位一致）；sample.nir
  的 output（发放经 Linear 读出）与 reference 逐位一致，lif v 差 2.2e-8；
- dt 减半方向（I=2.0、60ms/80ms 各自 dt）：maxdev(dt=1e-3) =
  maxdev(dt=5e-4) = 1.192e-07——差是精度地板，不随 dt 收缩（与 brian2
  的 euler 一阶收敛不同），方向判据写死为 d2 ≤ d1 且两侧 ≤ 1e-6；
- recurrent 回边 15/15 发放（ratio 1.00）；cuba_conv 全图 check ok
  （nengo 映射覆盖 nir 1.0.8 全部可序列化类型，逐节点全支持）、run 形状
  与 reference 一致、cubalif1 发放 2/2。

判据常数（跑前写死，探针数字给带）：
"""

from __future__ import annotations

import numpy as np
import pytest

import nir

from conftest import (
    b64_f32,
    f32_b64,
    nir_file_bytes,
    read_nir,
    sample_run_payload,
)

RECURRENT_NIR = "/home/ravin/projects/spikevis/test/output/sim/recurrent.nir"
CUBA_CONV_NIR = "/home/ravin/projects/spikevis/test/output/sim/cuba_conv.nir"
SAMPLE_NIR = "/home/ravin/projects/spikevis/public/samples/sample.nir"


def _nengo_available() -> bool:
    from spikevis_server.backends import get_backend, load_default_backends

    load_default_backends(None)
    backend = get_backend("nengo")
    if backend is None:
        return False
    ok, _ = backend.available()
    return ok


pytestmark = pytest.mark.skipif(
    not _nengo_available(), reason="nengo 未安装（capabilities 里 installed=False）"
)


def _backends():
    from spikevis_server.backends import get_backend, load_default_backends

    load_default_backends(None)
    return get_backend("nengo"), get_backend("reference")


# 判据（跑前写死）：I 节点与参照差（探针实测 1.7e-8；任务底线 1e-3，收紧到 1e-6）
I_NODE_MAXDEV_TOL = 1e-6
# 判据（跑前写死）：神经元/膜电位与参照差的精度地板带（探针实测 2.2e-8~8.9e-7；
# nengo 的离散化与参照数学重合，差不随 dt 收缩，故只钉上界）
PRECISION_FLOOR_HI = 1e-5
# 判据（跑前写死）：发放数量级窗口（探针实测比值恒 1.0；窗口放宽防偶发相位差）
SPIKE_RATIO_LO, SPIKE_RATIO_HI = 0.2, 5.0
# 判据（跑前写死）：dt 减半后差的上界（探针实测两侧同为 1.192e-07）
DT_HALF_MAXDEV = 1e-6


def _lif_graph(tau: float = 0.02, r: float = 1.0, vth: float = 1.0) -> nir.NIRGraph:
    lif = nir.LIF(
        tau=np.array([tau], dtype=np.float32),
        r=np.array([r], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([vth], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    return nir.NIRGraph.from_list(lif)


# ---------------------------------------------------------------- ① 能力表

def test_capabilities_nengo_installed(client):
    caps = {c["name"]: c for c in client.get("/capabilities").json()["backends"]}
    assert "nengo" in caps, f"capabilities 缺 nengo: {list(caps)}"
    entry = caps["nengo"]
    assert entry["installed"] is True, entry
    assert entry["version"], "nengo 缺版本号"
    assert entry["version"].startswith("4."), f"nengo 版本应为 4.x: {entry}"
    assert entry.get("notes"), "nengo 应带 notes（翻译方式与已知差异说明）"


# ---------------------------------------------------------------- ② sample run

def test_sample_run_ok_and_shape(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "nengo", steps=30)
    payload["probes"] = ["output", "lif"]
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    body = r.json()
    assert body["backend"] == "nengo"
    assert body["notes"], "run 响应应带 notes"
    rec = body["records"]
    out = b64_f32(rec["output"]["output"])
    assert rec["output"]["shape"] == [1, 30, 2], rec["output"]["shape"]
    assert np.all(np.isfinite(out)), "sample 输出含非有限值"
    assert "v" in rec["lif"], "nengo 应能给出 lif 的膜电位"
    v = b64_f32(rec["lif"]["v"])
    assert np.all(np.isfinite(v))
    assert "spikes" in rec["lif"], "发放型神经元探针应带 spikes 键"
    # 隐性活性检查：输入真的驱动了图（膜电位不全为 0、且不是死参数）
    assert float(np.abs(v).max()) > 0, "lif 膜电位恒 0，输入载体疑似死了"


# ---------------------------------------------------------------- ③ 探针判据

def test_lif_probe_first_step_and_spike_steps():
    """任务点 3 的定标判据：LIF tau=0.02、r=1、恒流 1.5、阈值 1、dt=1e-3。

    探针实测（跑前写死）：首步膜电位 0.0731559（RC 精确指数解
    1.5*(1-exp(-0.05))）；首个发放步索引 21（连续周期 21.97 步）；全程
    发放步 [21, 43, 65, 87]，与 reference 完全一致。
    """
    b2, ref = _backends()
    graph = _lif_graph()
    data = {"input": np.full((1, 100, 1), 1.5, dtype=np.float32)}
    rn = b2.run(graph, dict(data), dt=1e-3, probes=["lif"])
    v = rn["lif"]["v"].reshape(100)
    z = rn["lif"]["output"].reshape(100)
    assert abs(float(v[0]) - 0.0731559) <= 1e-6, f"首步膜电位 {v[0]:.8f}"
    spike_steps = np.where(z > 0.5)[0]
    assert spike_steps.size > 0 and int(spike_steps[0]) == 21, (
        f"首个发放步应为 21（索引），实测 {spike_steps.tolist()}"
    )
    assert spike_steps.tolist() == [21, 43, 65, 87], (
        f"发放步应为 [21, 43, 65, 87]，实测 {spike_steps.tolist()}"
    )
    # 与 reference 的膜电位差在精度地板带内且非零（float64 一步一算 vs
    # reference float32 预算衰减系数管线）
    rr = ref.run(graph, dict(data), dt=1e-3, probes=["lif"])
    rv = rr["lif"]["v"].reshape(100)
    maxdev = float(np.abs(v - rv).max())
    assert 0 < maxdev <= PRECISION_FLOOR_HI, f"LIF v maxdev={maxdev:.4g}"
    assert spike_steps.tolist() == np.where(rr["lif"]["output"].reshape(100) > 0.5)[0].tolist(), (
        "nengo 与 reference 发放步应完全一致（离散化数学重合）"
    )


# ---------------------------------------------------------------- ④ check

def test_check_cuba_conv_all_supported(client):
    """cuba_conv 全图逐节点判定：nengo 映射覆盖全部可序列化类型，全支持。"""
    graph = read_nir(CUBA_CONV_NIR)
    r = client.post(
        "/check", json_payload={"nir": nir_file_bytes(CUBA_CONV_NIR), "backend": "nengo"}
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is True, f"cuba_conv 应全节点支持: {body}"
    for node in ("conv2d1", "cubalif1", "avgpool1", "flatten1", "affine1"):
        assert node in body["supported"], f"{node} 应在 supported 里: {body}"
    assert body["unsupported"] == [], body["unsupported"]


# ---------------------------------------------------------------- ⑤ 与 reference 差异

def test_differs_from_reference_at_precision_level(client, sample_graph_bytes):
    """sample 模型与 reference 的差异非零但钉在精度地板带（探针实测 lif v
    差 2.2e-8、output 逐位一致——nengo 落点离参照最近，这是跨后端对比
    结论本身；若差为 0 说明浮点管线也重合了，若超带说明翻译变了）。"""
    ng, ref = _backends()
    graph = read_nir(SAMPLE_NIR)
    n_in = int(np.prod(graph.nodes["input"].input_type["input"]))
    rng = np.random.default_rng(20261130)
    data = {"input": (rng.random((1, 30, n_in)) < 0.2).astype(np.float32)}
    rn = ng.run(graph, dict(data), dt=1e-3, probes=["lif", "output"])
    rr = ref.run(graph, dict(data), dt=1e-3, probes=["lif", "output"])
    v_dev = float(np.abs(rn["lif"]["v"] - rr["lif"]["v"]).max())
    out_dev = float(np.abs(rn["output"]["output"] - rr["output"]["output"]).max())
    assert 0 < v_dev <= PRECISION_FLOOR_HI, f"lif v maxdev={v_dev:.4g}"
    assert out_dev <= PRECISION_FLOOR_HI, f"output maxdev={out_dev:.4g}"
    zn = np.where(rn["lif"]["output"].reshape(30, -1) > 0.5)
    zr = np.where(rr["lif"]["output"].reshape(30, -1) > 0.5)
    assert np.array_equal(zn[0], zr[0]) and np.array_equal(zn[1], zr[1]), (
        "发放步应与 reference 一致"
    )


# ---------------------------------------------------------------- ⑥ I 节点

def test_i_node_matches_reference_within_1e6():
    """I 节点恒流：v += r*I*dt 两侧同为欧拉精确解，差只剩精度
    （判据跑前写死 ≤1e-6；探针实测 1.7e-8；任务底线 1e-3）。"""
    ng, ref = _backends()
    graph = nir.NIRGraph.from_list(nir.I(r=np.array([1.2], dtype=np.float32)))
    data = {"input": np.full((1, 50, 1), 0.5, dtype=np.float32)}
    rr = ref.run(graph, dict(data), dt=1e-3, probes=["i"])
    rn = ng.run(graph, dict(data), dt=1e-3, probes=["i"])
    maxdev = float(np.abs(rn["i"]["output"] - rr["i"]["output"]).max())
    assert maxdev <= I_NODE_MAXDEV_TOL, (
        f"I 节点与 reference 最大偏差 {maxdev:.3g} 超过 {I_NODE_MAXDEV_TOL}"
    )


# ---------------------------------------------------------------- ⑦ 回边

def test_recurrent_back_edge_runs(client):
    """回边图（LIF↔Linear 平坦环）：回边读上一步输出（一步延迟），必须能
    跑出有限结果且有发放活性（探针实测 nengo/ref 各 15 个峰，ratio 1.00）。"""
    rng = np.random.default_rng(1)
    data = (rng.random((1, 60, 3)) < 0.8).astype(np.float32)
    payload = {
        "nir": nir_file_bytes(RECURRENT_NIR),
        "backend": "nengo",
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
    ref_payload = dict(payload)
    ref_payload["backend"] = "reference"
    r_ref = client.post("/run", json_payload=ref_payload)
    assert r_ref.status == 200
    n_ref = int((b64_f32(r_ref.json()["records"]["lif1"]["output"]) > 0.5).sum())
    ratio = n_spikes / n_ref
    assert SPIKE_RATIO_LO <= ratio <= SPIKE_RATIO_HI, (
        f"recurrent 发放数量级不一致：ref={n_ref}, nengo={n_spikes}"
    )


# ---------------------------------------------------------------- ⑧ dt 减半方向

def test_dt_halving_stays_at_precision_floor():
    """dt 减半方向（探针结论写死）：nengo 的离散化是精确指数解，与参照的
    差不随 dt 收缩（不同于 brian2 euler 的一阶收敛），而是钉在 float32
    精度地板上——判据：d1 ≤ 1e-6、d2 ≤ d1、两种 dt 下发放步与 reference
    都逐位一致（探针实测 d1 = d2 = 1.192e-07、发放步 [13,27,41,55]）。"""
    ng, ref = _backends()
    graph = _lif_graph()
    data1 = {"input": np.full((1, 60, 1), 2.0, dtype=np.float32)}
    data2 = {"input": np.full((1, 80, 1), 2.0, dtype=np.float32)}
    rn1 = ng.run(graph, dict(data1), dt=1e-3, probes=["lif"])
    rr1 = ref.run(graph, dict(data1), dt=1e-3, probes=["lif"])
    rn2 = ng.run(graph, dict(data2), dt=5e-4, probes=["lif"])
    rr2 = ref.run(graph, dict(data2), dt=5e-4, probes=["lif"])
    d1 = float(np.abs(rn1["lif"]["v"] - rr1["lif"]["v"]).max())
    vb = rn2["lif"]["v"].reshape(80, 1)[1::2]          # 时刻 (k+1)*1e-3
    vr = rr2["lif"]["v"].reshape(80, 1)[1::2][: len(vb)]
    d2 = float(np.abs(vb - vr).max())
    assert d1 <= DT_HALF_MAXDEV, f"dt=1e-3 差 {d1:.4g} 超出精度地板 {DT_HALF_MAXDEV}"
    assert d2 <= d1, (
        f"dt 减半后差反而变大：d1={d1:.4g} -> d2={d2:.4g}"
        "（nengo 是精确解，差应钉在精度地板不增）"
    )
    zn1 = np.where(rn1["lif"]["output"].reshape(60) > 0.5)[0]
    zr1 = np.where(rr1["lif"]["output"].reshape(60) > 0.5)[0]
    assert zn1.tolist() == zr1.tolist() == [13, 27, 41, 55], (
        f"dt=1e-3 发放步应为 [13,27,41,55]：nengo={zn1.tolist()} ref={zr1.tolist()}"
    )
    zn2 = np.where(rn2["lif"]["output"].reshape(80) > 0.5)[0]
    zr2 = np.where(rr2["lif"]["output"].reshape(80) > 0.5)[0]
    assert zn2.tolist() == zr2.tolist(), (
        f"dt=5e-4 发放步应与 reference 一致：nengo={zn2.tolist()} ref={zr2.tolist()}"
    )


def test_dt_takes_effect(client, sample_graph_bytes):
    """阴性对照：请求 dt 改变时输出必须变（nengo Simulator 用请求 dt 离散）。"""
    graph = read_nir(SAMPLE_NIR)
    outs = {}
    for dt in (1e-3, 3e-3):
        payload = sample_run_payload(sample_graph_bytes, "nengo", steps=30, dt=dt)
        payload["probes"] = ["lif"]
        r = client.post("/run", json_payload=payload)
        assert r.status == 200, r.json()
        outs[dt] = b64_f32(r.json()["records"]["lif"]["v"])
    diff = float(np.abs(outs[1e-3] - outs[3e-3]).max())
    assert diff > 0, f"dt 改了 3 倍膜电位不变（max diff={diff}），dt 没生效"


# ---------------------------------------------------------------- ⑨ 阴性对照

def test_negative_unsupported_identity():
    """nengo 自研映射覆盖 nir 1.0.8 全部可序列化类型，不存在"可序列化但不
    支持"的类型——类型级阴性对照只能在后端对象级做（Identity 不可序列化，
    HTTP 边界上不可能出现）：check 报 unsupported，run 报 graph-unsupported。"""
    from nir.ir.graph import Identity

    from spikevis_server.backends import get_backend
    from spikevis_server.errors import APIError

    ng = get_backend("nengo")
    node = Identity(input_type={"input": np.array([4])})
    graph = nir.NIRGraph(nodes={"ident": node}, edges=[], type_check=False)
    res = ng.check(graph)
    assert res.ok is False, "check 竟然对 Identity 报支持"
    hits = [u for u in res.unsupported if u.node == "ident"]
    assert hits, f"unsupported 里没有 ident: {res.unsupported}"
    assert hits[0].type == "Identity"
    assert hits[0].reason, "缺 reason"
    with pytest.raises(APIError) as excinfo:
        ng.run(graph, {"input": np.zeros((1, 5, 4), np.float32)},
               dt=1e-3, probes=[], device="cpu")
    assert excinfo.value.code == "graph-unsupported", excinfo.value


# ---------------------------------------------------------------- ⑩ cuba_conv

def test_cuba_conv_run_shape_and_spikes():
    """conv2d → cubalif → avgpool → flatten → affine 多维形状通路：
    形状与 reference 一致、有限、发放数量级一致（探针实测 2/2）。"""
    ng, ref = _backends()
    graph = read_nir(CUBA_CONV_NIR)
    rng = np.random.default_rng(5)
    data = {"input": (rng.random((1, 20, 2, 8, 8)) < 0.5).astype(np.float32)}
    probes = ["cubalif1", "output"]
    rr = ref.run(graph, dict(data), dt=1e-3, probes=probes)
    rn = ng.run(graph, dict(data), dt=1e-3, probes=probes)
    for p in probes:
        assert rn[p]["output"].shape == rr[p]["output"].shape, (
            f"{p} 形状不一致: {rn[p]['output'].shape} vs {rr[p]['output'].shape}"
        )
        assert np.all(np.isfinite(rn[p]["output"])), f"{p} 输出非有限"
    n_ref = int((rr["cubalif1"]["output"] > 0.5).sum())
    n_ng = int((rn["cubalif1"]["output"] > 0.5).sum())
    assert n_ref > 0 and n_ng > 0, "cuba_conv 的 cubalif1 无发放（通路无活性）"
    ratio = n_ng / n_ref
    assert SPIKE_RATIO_LO <= ratio <= SPIKE_RATIO_HI, (
        f"cubalif1 发放数量级不一致：ref={n_ref}, nengo={n_ng}"
    )
    v_dev = float(np.abs(rn["cubalif1"]["v"] - rr["cubalif1"]["v"]).max())
    assert 0 < v_dev <= PRECISION_FLOOR_HI, f"cubalif1 v maxdev={v_dev:.4g}"


# ---------------------------------------------------------------- ⑪ 两波次

def test_two_wave_neuron_stateless_neuron():
    """同一步 neuron→无状态→neuron（IF→Scale→CubaLI）：两波次推进正确。"""
    ng, ref = _backends()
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
    data = {"input": (rng.random((1, 40, 3)) < 0.5).astype(np.float32) * 0.5}
    rr = ref.run(graph, dict(data), dt=1e-3, probes=["if", "cubali", "output"])
    rn = ng.run(graph, dict(data), dt=1e-3, probes=["if", "cubali", "output"])
    n_ref = int((rr["if"]["output"] > 0.5).sum())
    n_ng = int((rn["if"]["output"] > 0.5).sum())
    assert n_ref > 0 and n_ng > 0, "IF 无发放（波次通路无活性）"
    assert SPIKE_RATIO_LO <= n_ng / n_ref <= SPIKE_RATIO_HI
    maxdev = float(np.abs(rn["cubali"]["v"] - rr["cubali"]["v"]).max())
    assert 0 < maxdev <= PRECISION_FLOOR_HI, (
        f"两波次 CubaLI 膜电位偏差 {maxdev:.4g} 不在 (0, {PRECISION_FLOOR_HI}]"
        "（若为 0 且量级异常说明波次没走 nengo 积分器）"
    )


# ---------------------------------------------------------------- ⑫ CubaLIF 恒流

def test_cubalif_constant_current_spikes():
    """CubaLIF 恒流（低通突触 + RC 膜电位 + 发放）：与 reference 同发放步，
    膜电位差钉在精度地板带（探针实测 ≤6e-7）。"""
    ng, ref = _backends()
    cub = nir.CubaLIF(
        tau_syn=np.full(2, 0.005, dtype=np.float32),
        tau_mem=np.full(2, 0.02, dtype=np.float32),
        v_leak=np.zeros(2, dtype=np.float32),
        v_threshold=np.ones(2, dtype=np.float32),
        v_reset=np.zeros(2, dtype=np.float32),
        r=np.full(2, 0.8, dtype=np.float32),
        w_in=np.ones(2, dtype=np.float32),
    )
    graph = nir.NIRGraph.from_list(cub)
    data = {"input": np.full((1, 60, 2), 2.0, dtype=np.float32)}
    rr = ref.run(graph, dict(data), dt=1e-3, probes=["cubalif"])
    rn = ng.run(graph, dict(data), dt=1e-3, probes=["cubalif"])
    n_ref = int((rr["cubalif"]["output"] > 0.5).sum())
    n_ng = int((rn["cubalif"]["output"] > 0.5).sum())
    assert n_ref > 0 and n_ng > 0, "恒流 2.0 下 CubaLIF 无发放"
    assert SPIKE_RATIO_LO <= n_ng / n_ref <= SPIKE_RATIO_HI
    maxdev = float(np.abs(rn["cubalif"]["v"] - rr["cubalif"]["v"]).max())
    assert 0 < maxdev <= PRECISION_FLOOR_HI, f"CubaLIF v maxdev={maxdev:.4g}"
    assert "spikes" in rn["cubalif"], "发放型神经元探针应带 spikes 键"
