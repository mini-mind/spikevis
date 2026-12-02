"""spikingjelly 后端用例（spikingjelly==2.1.0，入口 nir_exchange）。

判据（跑前写死）：
- capabilities 出现 spikingjelly 且 installed=True（版本 2.1.0）；
- sample 模型 /run 200、输出有限、形状 (1,T,2) 与 reference 一致；
- 含 CubaLIF 的卷积模型（cuba_conv.nir）check 返回逐节点支持情况：
  conv/avgpool/flatten/affine 支持，CubaLIF 不支持（参数逐神经元随机，
  官方映射要求全库均匀）；
- 整图官方导入与逐节点回退两条路径同一模型输出差 ≤1e-5
  （实测两条路径走同一批 LIFNode/同参数，逐位一致 0.0）；
- 与 reference 的差异非零（Euler vs 精确指数解；专用 LIF 图上脉冲
  时序发散：sj 第 4/9/14... 步发放、reference 第 5/11/17... 步发放）；
- 阴性：官方映射的参数约束被违反时 check 必须报不支持且有明确 reason。

与原任务书判据的偏离（如实记录，探针实测后修订）：
- 任务书 ⑥"含 v_reset=None 的 LIF 必须被判为不支持或导入失败"——实测
  证伪：nir 1.0.8 在节点构造时就把 v_reset=None 强转成 array([0.])，软复位
  在 NIR 边界上不可表示；spikingjelly 2.1.0 的 mapper 也没有 1.x 教程说的
  "软复位被拒"行为。因此阴性对照改用框架真拒的参数级约束（非均匀 tau、
  IF r≠1/dt），v_reset=None 的边界行为在专用用例里钉死为"到后端手里
  恒等于硬复位 0"。
"""

from __future__ import annotations

import base64
import io

import nir
import numpy as np

from conftest import (
    CUBA_CONV_NIR,
    SAMPLE_NIR,
    b64_f32,
    f32_b64,
    nir_file_bytes,
    read_nir,
    sample_run_payload,
)

DT = 1e-3
STEPS = 30


def graph_to_b64(graph) -> str:
    buf = io.BytesIO()
    nir.write(buf, graph)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------- ① 能力表

def test_capabilities_spikingjelly_installed(client):
    caps = {c["name"]: c for c in client.get("/capabilities").json()["backends"]}
    assert "spikingjelly" in caps, f"capabilities 缺 spikingjelly: {list(caps)}"
    entry = caps["spikingjelly"]
    assert entry["installed"] is True, entry
    assert entry["version"] == "2.1.0", entry
    assert entry.get("notes"), "capabilities 缺 notes（离散化观察要对外可见）"
    assert "Euler" in entry["notes"], entry["notes"]


def test_capabilities_lava_unavailable_with_reason(client):
    """lava-nc 无 NIR 导入入口：条目必须在、installed=False、原因明确。"""
    caps = {c["name"]: c for c in client.get("/capabilities").json()["backends"]}
    assert "lava" in caps, "capabilities 缺 lava 占位条目"
    entry = caps["lava"]
    assert entry["installed"] is False
    assert "NIR" in (entry.get("error") or ""), entry


# ---------------------------------------------------------------- ② sample run

def test_run_sample_ok(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "spikingjelly", steps=STEPS)
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    body = r.json()
    assert body["backend"] == "spikingjelly"
    rec = body["records"]["output"]
    out = b64_f32(rec["output"]).reshape(1, STEPS, 2)
    assert np.all(np.isfinite(out))
    # 形状与 reference 一致
    ref_payload = sample_run_payload(sample_graph_bytes, "reference", steps=STEPS)
    ref_rec = client.post("/run", json_payload=ref_payload).json()["records"]["output"]
    assert rec["shape"] == ref_rec["shape"]
    # dt 按请求生效（不再有 assumed_dt 字段）；notes 提示 Euler 离散化
    assert "assumed_dt" not in body
    assert body["notes"] and "Euler" in body["notes"]


def test_run_sample_neuron_probe_full_entry(client, sample_graph_bytes):
    """整图路径对神经元探针给全 output/spikes/v（spikingjelly 专属 runner）。"""
    payload = sample_run_payload(sample_graph_bytes, "spikingjelly", steps=STEPS)
    payload["probes"] = ["lif", "output"]
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    recs = r.json()["records"]
    assert set(recs) == {"lif", "output"}
    lif = recs["lif"]
    assert set(lif.keys()) == {"shape", "output", "v", "spikes"}, lif.keys()
    out = b64_f32(lif["output"]).reshape(1, STEPS, 8)
    v = b64_f32(lif["v"]).reshape(1, STEPS, 8)
    assert np.all(np.isfinite(out)) and np.all(np.isfinite(v))
    assert set(out.reshape(-1).tolist()) <= {0.0, 1.0}  # 脉冲 0/1


# ---------------------------------------------------------------- ③ check

def test_check_cuba_conv_per_node(client):
    """含 CubaLIF 的卷积模型：check 报逐节点支持情况，不整图一刀切。"""
    r = client.post(
        "/check",
        json_payload={"nir": nir_file_bytes(CUBA_CONV_NIR), "backend": "spikingjelly"},
    )
    assert r.status == 200
    body = r.json()
    # cuba_conv.nir 的 CubaLIF 参数逐神经元随机：整图导入失败（官方映射
    # 要求均匀），但卷积/池化/flatten/affine 逐节点全部支持
    assert body["ok"] is False
    assert "uniform" in (body.get("error") or ""), body.get("error")
    assert set(body["supported"]) == {"conv2d1", "avgpool1", "flatten1", "affine1"}
    unsupported = {u["node"]: u for u in body["unsupported"]}
    assert set(unsupported) == {"cubalif1"}
    assert unsupported["cubalif1"]["type"] == "CubaLIF"
    assert unsupported["cubalif1"]["reason"], "不支持节点必须有 reason"


# ------------------------------------------------- ④ 整图 vs 逐节点一致性

def test_whole_graph_vs_per_node_within_1e_5(client, sample_graph_bytes):
    """整图官方导入与逐节点回退同一模型输出差 ≤1e-5。

    判据依据：两条路径用同一官方 _NodeMapper 产物（同 LIFNode 同参数），
    实测逐位一致（max|d| = 0.0）；1e-5 是对 float32 矩阵乘核形状差异的容限。
    """
    payload = sample_run_payload(sample_graph_bytes, "spikingjelly", steps=STEPS)
    payload["probes"] = ["lif", "output"]
    body = client.post("/run", json_payload=payload).json()
    whole = body["records"]

    from spikevis_server.backends import get_backend

    backend = get_backend("spikingjelly")
    graph = read_nir(SAMPLE_NIR)
    n = int(np.prod(graph.nodes["input"].input_type["input"]))
    rng = np.random.default_rng(20261130)
    data = (rng.random((1, STEPS, n)) < 0.1).astype(np.float32)
    per_node = backend._run_per_node(
        graph, {"input": data}, DT, ["lif", "output"], "cpu",
        None, None, {}, fallback_reason="测试强制逐节点",
    )
    for probe in ("lif", "output"):
        w = b64_f32(whole[probe]["output"]).reshape(1, STEPS, -1)
        p = per_node[probe]["output"]
        assert float(np.abs(w - p).max()) <= 1e-5, (
            f"{probe}: 整图与逐节点输出差 {np.abs(w - p).max()}"
        )
    wv = b64_f32(whole["lif"]["v"]).reshape(1, STEPS, -1)
    pv = per_node["lif"]["v"]
    assert float(np.abs(wv - pv).max()) <= 1e-5


# ---------------------------------------------------------------- ⑤ 对照

def test_differs_from_reference_spike_timing(client):
    """与 reference 差异非零：证明是另一个框架（Euler vs 精确指数解）。

    专用 LIF 图（tau=5ms、dt=1ms、恒流 1.5、阈值 1.0）：Euler 第 4 步发放、
    精确解第 5 步发放（跑前探针写死：sj [4,9,14,19,24,29] vs
    ref [5,11,17,23,29]），输出 max|d|=1.0。
    """
    lif = nir.LIF(
        tau=np.array([0.005], np.float32),
        r=np.array([1.0], np.float32),
        v_leak=np.array([0.0], np.float32),
        v_threshold=np.array([1.0], np.float32),
        v_reset=np.array([0.0], np.float32),
    )
    graph = nir.NIRGraph.from_list(lif)
    nir_b64 = graph_to_b64(graph)
    data = f32_b64(np.full((1, 30, 1), 1.5, dtype=np.float32))

    def run_on(backend_name):
        payload = {
            "nir": nir_b64,
            "backend": backend_name,
            "dt": DT,
            "steps": 30,
            "inputs": {"input": data},
            "probes": ["lif"],
        }
        r = client.post("/run", json_payload=payload)
        assert r.status == 200, r.json()
        rec = r.json()["records"]["lif"]
        out = b64_f32(rec["output"]).reshape(30, 1)
        return out, b64_f32(rec["v"]).reshape(30, 1)

    sj_out, sj_v = run_on("spikingjelly")
    ref_out, ref_v = run_on("reference")
    assert float(np.abs(sj_out - ref_out).max()) > 0, "输出与 reference 逐位相同？"
    sj_steps = np.nonzero(sj_out.reshape(-1))[0].tolist()
    ref_steps = np.nonzero(ref_out.reshape(-1))[0].tolist()
    assert sj_steps == [4, 9, 14, 19, 24, 29], sj_steps
    assert ref_steps == [5, 11, 17, 23, 29], ref_steps
    assert float(np.abs(sj_v - ref_v).max()) > 0


# ---------------------------------------------------------------- ⑥ 阴性

def test_negative_parameter_constraints_rejected(client):
    """spikingjelly 神经元标量参数约束被违反 → check 判不支持、reason 明确。

    - LIF tau 非均匀（LIFNode.tau 须为标量 float）；
    - IF v_threshold 非均匀（IFNode.v_threshold 须为标量 float）。
    """
    # 非均匀 tau
    lif = nir.LIF(
        tau=np.array([0.02, 0.03], np.float32),
        r=np.array([1.0, 1.0], np.float32),
        v_leak=np.array([0.0, 0.0], np.float32),
        v_threshold=np.array([1.0, 1.0], np.float32),
        v_reset=np.array([0.0, 0.0], np.float32),
    )
    r = client.post(
        "/check",
        json_payload={"nir": graph_to_b64(nir.NIRGraph.from_list(lif)),
                      "backend": "spikingjelly"},
    )
    body = r.json()
    assert body["ok"] is False
    assert "uniform" in (body.get("error") or ""), body.get("error")
    types = {u["type"] for u in body["unsupported"]}
    assert "LIF" in types, body["unsupported"]

    # IF v_threshold 非均匀（IFNode 只支持标量阈值）
    if_node = nir.IF(
        r=np.array([1.0, 1.0], np.float32),
        v_threshold=np.array([1.0, 1.5], np.float32),
        v_reset=np.array([0.0, 0.0], np.float32),
    )
    r = client.post(
        "/check",
        json_payload={"nir": graph_to_b64(nir.NIRGraph.from_list(if_node)),
                      "backend": "spikingjelly"},
    )
    body = r.json()
    assert body["ok"] is False
    assert "uniform" in (body.get("error") or ""), body.get("error")
    types = {u["type"] for u in body["unsupported"]}
    assert "IF" in types, body["unsupported"]


def test_soft_reset_unrepresentable_at_nir_boundary(client):
    """v_reset=None 的边界行为（探针实测后修订的判据）。

    nir 1.0.8 在构造 LIF 时就把 v_reset=None 强转成 array([0.])，因此任何
    经官方序列化进服务的"软复位 LIF"到后端手里都是硬复位 0；spikingjelly
    2.1.0 mapper 对它按硬复位正常导入。判据：带 v_reset=None 的 LIF 与
    显式 v_reset=0 的 LIF 在 check（支持）与 run 输出（逐位一致）上等价。
    """
    soft = nir.LIF(
        tau=np.array([0.005], np.float32),
        r=np.array([1.0], np.float32),
        v_leak=np.array([0.0], np.float32),
        v_threshold=np.array([1.0], np.float32),
        v_reset=None,
    )
    # 边界事实：None 在构造时已被 nir 强转（软复位不可表示）
    assert np.asarray(soft.v_reset).tolist() == [0.0]

    hard = nir.LIF(
        tau=np.array([0.005], np.float32),
        r=np.array([1.0], np.float32),
        v_leak=np.array([0.0], np.float32),
        v_threshold=np.array([1.0], np.float32),
        v_reset=np.array([0.0], np.float32),
    )
    nir_b64 = graph_to_b64(nir.NIRGraph.from_list(soft))
    r = client.post(
        "/check", json_payload={"nir": nir_b64, "backend": "spikingjelly"}
    )
    assert r.status == 200
    assert r.json()["ok"] is True, r.json()  # 硬复位语义正常导入

    data = f32_b64(np.full((1, 30, 1), 1.5, dtype=np.float32))
    payload = {
        "nir": nir_b64, "backend": "spikingjelly", "dt": DT, "steps": 30,
        "inputs": {"input": data}, "probes": ["lif"],
    }
    out_soft = client.post("/run", json_payload=payload).json()["records"]["lif"]
    payload["nir"] = graph_to_b64(nir.NIRGraph.from_list(hard))
    out_hard = client.post("/run", json_payload=payload).json()["records"]["lif"]
    d = float(np.abs(b64_f32(out_soft["output"]) - b64_f32(out_hard["output"])).max())
    assert d == 0.0, f"v_reset=None 经 nir 强转后应与显式 0 等价，实测差 {d}"


# ---------------------------------------------------------------- 兜底

def test_partial_graph_with_unmapped_nodes_runs(client):
    """映射外节点（LI/Scale/Delay）逐节点退通用 torch 实现，run 不崩。"""
    li = nir.LI(
        tau=np.array([0.02, 0.02], np.float32),
        r=np.array([1.0, 1.0], np.float32),
        v_leak=np.array([0.0, 0.0], np.float32),
    )
    graph = nir.NIRGraph.from_list(
        nir.Scale(scale=np.array([2.0, 2.0], np.float32)),
        li,
        nir.Linear(weight=np.ones((1, 2), dtype=np.float32)),
    )
    payload = {
        "nir": graph_to_b64(graph),
        "backend": "spikingjelly",
        "dt": DT,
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
    # notes 说明离散化语义
    assert r.json().get("notes") and "Euler" in r.json()["notes"]
