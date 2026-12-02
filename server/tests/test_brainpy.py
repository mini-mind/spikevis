"""brainpy 后端（经独立环境子进程）用例（判据跑前写死，数字由探针定标）。

- 能力表 installed=True、version=brainpy 版本号、notes 含积分方法说明；
- sample 模型 run 成功、有限、形状与 reference 一致（(1,T,N)）；
- I 节点恒流与参照差 ≤ 1e-4（euler 对 v'=r*I 精确）；
- LIF 与参照差非零（euler vs 精确指数解）且方向确定：euler 首步偏高
  （0.075 vs 0.0732）；脉冲数量级一致；
- 含回边模型（recurrent.nir）run 成功且回边通路有活性；
- 收敛性：dt 减半时与参照的差变小（一阶 euler）；
- check 对坏数据（NaN delay，nir 读回不拦）给 reason（经协议往返）；
  不可序列化的 Identity 在父进程边界报 bad-nir（HTTP 边界不可能出现）。

离散化探针（2026-12-01 经 HTTP 全链路实测，跑前写死判据）：
brainpy 2.9 odeint 默认 method=euler（源码 _DEFAULT_DDE_METHOD='euler'，
method=None 运行时解析为 Euler 类），后端显式固定 euler。探针 LIF
tau=0.02、r=1、恒流 1.5、阈值 1、dt=1e-3、100 步：首步膜电位 0.075000
（参照精确解 0.073156，euler 偏高，差 0.00184）；全程 v maxdev=0.0140899；
脉冲 4/4 与参照一致。dt 减半（200 步 × 5e-4，同物理时长对齐奇数步）：
maxdev=0.00697112 < 0.0140899（一阶收敛，约减半）。recurrent.nir 强输入
发放 15/15 与参照一致。换 exp_auto 时首步 0.073156 与参照逐位一致——
即 brainpy 的框架差异来自 euler 这一步，不是状态管理。

环境不存在（envs/brainpy/.venv 未装）时整文件 skip。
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

BRAINPY_ENV_PYTHON = (
    "/home/ravin/projects/spikevis/server/envs/brainpy/.venv/bin/python"
)
BRAINPY_MODULE_FILE = (
    "/home/ravin/projects/spikevis/server/spikevis_server/backends/brainpy.py"
)


def _brainpy_available() -> bool:
    import os

    if not os.path.exists(BRAINPY_ENV_PYTHON):
        return False
    if not os.path.exists(BRAINPY_MODULE_FILE):
        return False
    from spikevis_server.backends import get_backend, load_default_backends

    load_default_backends(None)
    backend = get_backend("brainpy")
    if backend is None:
        return False
    ok, _ = backend.available()
    return ok


pytestmark = pytest.mark.skipif(
    not _brainpy_available(), reason="brainpy 环境未安装（envs/brainpy/.venv 缺失）"
)


def _backends():
    from spikevis_server.backends import get_backend, load_default_backends

    load_default_backends(None)
    bp = get_backend("brainpy")
    ref = get_backend("reference")
    assert bp is not None and ref is not None
    return bp, ref


def _lif_graph(tau: float = 0.02, r: float = 1.0, vth: float = 1.0) -> nir.NIRGraph:
    lif = nir.LIF(
        tau=np.array([tau], dtype=np.float32),
        r=np.array([r], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([vth], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    return nir.NIRGraph.from_list(lif)


# 判据（跑前写死）：I 节点 euler 对 v'=r*I 精确（探针实测 0）
I_NODE_MAXDEV_TOL = 1e-4
# 判据（跑前写死）：LIF 首步 euler 理论值 dt*(v_leak-v+r*I)/tau = 0.075
LIF_FIRST_STEP_EXPECT = 0.075
LIF_FIRST_STEP_TOL = 1e-6
# 判据（跑前写死）：LIF 与参照的膜电位差非零且有界（探针实测 0.0140899）
LIF_MAXDEV_LO, LIF_MAXDEV_HI = 0.0, 0.1
# 判据（跑前写死）：脉冲数量级窗口（探针实测比值 1.0；放宽到 5 倍）
SPIKE_RATIO_LO, SPIKE_RATIO_HI = 0.2, 5.0


# ---------------------------------------------------------------- ① 能力表

def test_capabilities_brainpy_installed(client):
    caps = {c["name"]: c for c in client.get("/capabilities").json()["backends"]}
    assert "brainpy" in caps, f"capabilities 缺 brainpy: {list(caps)}"
    entry = caps["brainpy"]
    assert entry["installed"] is True, entry
    assert entry["version"], "brainpy 缺版本号"
    assert "euler" in entry["notes"], entry.get("notes")


# ---------------------------------------------------------------- ② sample run

def test_sample_run_ok_and_shape_matches_reference(client, sample_graph_bytes):
    payload = sample_run_payload(sample_graph_bytes, "brainpy", steps=30)
    payload["probes"] = ["output", "lif"]
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    body = r.json()
    assert body["backend"] == "brainpy"
    assert body["notes"], "/run 响应应带 notes（积分方法说明）"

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
    assert rec["output"]["shape"][0] == 1 and rec["output"]["shape"][2] == 2  # (1,T,N)
    assert out.size == int(np.prod(rec["output"]["shape"]))
    assert np.all(np.isfinite(out)), "sample 输出含非有限值"
    v = b64_f32(rec["lif"]["v"])
    assert np.all(np.isfinite(v)), "lif 膜电位含非有限值"


# ---------------------------------------------------------------- ③ I 节点

def test_i_node_matches_reference_within_1e4():
    bp, ref = _backends()
    graph = nir.NIRGraph.from_list(nir.I(r=np.array([1.2], dtype=np.float32)))
    data = {"input": np.full((1, 50, 1), 0.5, dtype=np.float32)}
    rr = ref.run(graph, dict(data), dt=1e-3, probes=["i"])
    rb = bp.run(graph, dict(data), dt=1e-3, probes=["i"])
    maxdev = float(np.abs(rb["i"]["output"] - rr["i"]["output"]).max())
    assert maxdev <= I_NODE_MAXDEV_TOL, (
        f"I 节点与 reference 最大偏差 {maxdev:.3g} 超过 {I_NODE_MAXDEV_TOL}"
        "（euler 对 v'=r*I 应精确）"
    )


# ---------------------------------------------------------------- ④ LIF 差异

def test_lif_first_step_euler_and_differs_from_reference():
    """离散化探针判据（跑前写死，见文件头数字）：

    - 首步膜电位 = euler 理论值 0.075（±1e-6）——证明动力学确实走了
      BrainPy 自己的积分器（euler），不是参照公式；
    - 首步比参照精确解（0.073156）高——euler 方向性偏差，跑前写死；
    - 全程膜电位差非零且有界；脉冲数量级与参照一致。
    """
    bp, ref = _backends()
    graph = _lif_graph()
    data = {"input": np.full((1, 100, 1), 1.5, dtype=np.float32)}
    rr = ref.run(graph, dict(data), dt=1e-3, probes=["lif"])
    rb = bp.run(graph, dict(data), dt=1e-3, probes=["lif"])
    v_bp = rb["lif"]["v"].reshape(100, 1)
    v_ref = rr["lif"]["v"].reshape(100, 1)
    n_bp = int((rb["lif"]["output"] > 0.5).sum())
    n_ref = int((rr["lif"]["output"] > 0.5).sum())

    assert abs(float(v_bp[0, 0]) - LIF_FIRST_STEP_EXPECT) <= LIF_FIRST_STEP_TOL, (
        f"首步膜电位 {float(v_bp[0, 0]):.6f} 不是 euler 理论值 "
        f"{LIF_FIRST_STEP_EXPECT}（积分器不是 BrainPy euler？）"
    )
    assert float(v_bp[0, 0]) > float(v_ref[0, 0]), (
        "首步应比参照精确解高（euler 对上升段高估），方向不符"
    )
    maxdev = float(np.abs(v_bp - v_ref).max())
    assert LIF_MAXDEV_LO < maxdev < LIF_MAXDEV_HI, (
        f"LIF 膜电位最大偏差 {maxdev:.4g} 不在 ({LIF_MAXDEV_LO}, {LIF_MAXDEV_HI})"
        "（若为 0 说明没走 euler；若爆表说明离散化失控）"
    )
    assert n_ref > 0 and n_bp > 0, f"发放为 0：ref={n_ref}, brainpy={n_bp}"
    ratio = n_bp / n_ref
    assert SPIKE_RATIO_LO <= ratio <= SPIKE_RATIO_HI, (
        f"脉冲数量级不一致：ref={n_ref}, brainpy={n_bp}, 比值 {ratio:.2f}"
    )
    print(f"[brainpy] LIF vs reference: first v={float(v_bp[0, 0]):.6f} "
          f"(ref {float(v_ref[0, 0]):.6f}), spikes ref={n_ref} brainpy={n_bp}, "
          f"v maxdev={maxdev:.4g}")


# ---------------------------------------------------------------- ⑤ 回边

def test_recurrent_back_edge_runs(client):
    graph = nir.read(RECURRENT_NIR)
    rng = np.random.default_rng(1)
    data = (rng.random((1, 60, 3)) < 0.8).astype(np.float32)
    payload = {
        "nir": nir_file_bytes(RECURRENT_NIR),
        "backend": "brainpy",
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
    # 与 reference 比脉冲数量（判据跑前写死：比值窗口 [0.5, 2]；探针 15/15）
    ref_payload = dict(payload)
    ref_payload["backend"] = "reference"
    r_ref = client.post("/run", json_payload=ref_payload)
    assert r_ref.status == 200
    n_ref = int((b64_f32(r_ref.json()["records"]["lif1"]["output"]) > 0.5).sum())
    ratio = n_spikes / n_ref
    assert 0.5 <= ratio <= 2.0, (
        f"recurrent 发放数量级不一致：ref={n_ref}, brainpy={n_spikes}"
    )
    print(f"[brainpy] recurrent.nir: spikes ref={n_ref} brainpy={n_spikes}")


# ---------------------------------------------------------------- ⑥ 收敛性

def test_dt_halving_reduces_deviation():
    """收敛性（判据跑前写死）：dt 减半时与参照的差变小（一阶 euler）。

    同一物理时长 100ms、同一恒流 1.5；各自 dt 下与各自的 reference 比，
    按 brainpy(dt/2) 的奇数步（= (k+1)*dt 时刻）与 reference(dt) 对齐。
    探针实测：0.0140899 → 0.00697112（约减半）。
    """
    bp, ref = _backends()
    graph = _lif_graph()
    data1 = {"input": np.full((1, 100, 1), 1.5, dtype=np.float32)}
    data2 = {"input": np.full((1, 200, 1), 1.5, dtype=np.float32)}
    rr1 = ref.run(graph, dict(data1), dt=1e-3, probes=["lif"])
    rb1 = bp.run(graph, dict(data1), dt=1e-3, probes=["lif"])
    rr2 = ref.run(graph, dict(data2), dt=5e-4, probes=["lif"])
    rb2 = bp.run(graph, dict(data2), dt=5e-4, probes=["lif"])
    d1 = float(np.abs(rb1["lif"]["v"] - rr1["lif"]["v"]).max())
    v_half = rb2["lif"]["v"].reshape(200, 1)[1::2][:100]
    r_half = rr2["lif"]["v"].reshape(200, 1)[1::2][: len(v_half)]
    d2 = float(np.abs(v_half - r_half).max())
    assert d2 < d1, (
        f"euler 未收敛：maxdev(dt=1e-3)={d1:.4g} 应大于 maxdev(dt=5e-4)={d2:.4g}"
    )
    print(f"[brainpy] euler 收敛：maxdev(dt=1e-3)={d1:.4g} -> "
          f"maxdev(dt=5e-4)={d2:.4g}")


# ---------------------------------------------------------------- ⑦ check

def test_check_reports_bad_delay_reason(client):
    """坏数据经协议往返 check：unsupported 带 reason。

    用 NaN delay 造坏（nir 的构造期与读回校验都不拦 NaN，正好考后端
    自己的 check；参数形状类坏数据在 HTTP 边界会被 nir 读回先拦成
    bad-nir，到不了后端）。判据：worker 里 brainpy 的 check 拦得住，
    且 reason 能过协议带回来。
    """
    delay = nir.Delay(delay=np.array([float("nan")], dtype=np.float32))
    graph = nir.NIRGraph.from_list(delay)
    import base64
    import io

    buf = io.BytesIO()
    nir.write(buf, graph)
    r = client.post(
        "/check",
        json_payload={"nir": base64.b64encode(buf.getvalue()).decode(),
                      "backend": "brainpy"},
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is False
    hits = [u for u in body["unsupported"] if u["node"] == "delay"]
    assert hits, f"unsupported 里没有 delay: {body['unsupported']}"
    assert "非有限" in hits[0]["reason"], hits[0]["reason"]


def test_check_unserializable_identity_raises_at_boundary():
    """Identity 不可序列化（HTTP 边界上不可能出现）：经 external 后端调用
    只能在父进程序列化一步报 bad-nir，不会静默报支持。"""
    from nir.ir.graph import Identity

    from spikevis_server.errors import APIError

    bp, _ref = _backends()
    node = Identity(input_type={"input": np.array([4])})
    graph = nir.NIRGraph(nodes={"ident": node}, edges=[], type_check=False)
    with pytest.raises(APIError) as ei:
        bp.check(graph)
    assert ei.value.code == "bad-nir"
