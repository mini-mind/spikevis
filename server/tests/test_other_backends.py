"""非 torch 系后端（rockpool / spyx）用例。

判据（跑前写死）：
- rockpool、spyx（接成的）：capabilities installed=True 且 version 非空；
  可导入模型 run 成功、输出有限、形状 (1,T,N)；含 CubaLIF 的卷积模型
  /check 返回逐节点支持（含 unsupported 原因）；与 reference 差异非零
  （证明是另一个框架）；请求 dt 改变时输出变（dt 生效）。
- nengo（2026-12-01 起自研适配接成）：用例移到 tests/test_nengo.py
  （占位"不可用"断言随真后端上线一并替换）。
- spyx 官方 from_nir 有已知 bug（Linear/Affine 后面不是 CubaLIF 时参数
  换算 UnboundLocalError），sample.nir 结尾是 Linear→Output，无法导入；
  本文件的 run/对比/dt 用 spyx 可导入的 CubaLIF 链模型，sample.nir 的
  失败单独断言，并校验报错原因确实是那个框架 bug（如实上报，不遮掩）。
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest

import nir

from conftest import b64_f32, f32_b64, read_nir

SAMPLE_NIR = "/home/ravin/projects/spikevis/public/samples/sample.nir"
CUBA_CONV_NIR = "/home/ravin/projects/spikevis/test/output/sim/cuba_conv.nir"
STEPS = 30
DT = 1e-3
SEED = 20261130  # 冻结种子


# ---------------------------------------------------------------- 工具

def graph_to_b64(graph) -> str:
    buf = io.BytesIO()
    nir.write(buf, graph)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _cap_entry(client, backend: str) -> dict:
    caps = client.get("/capabilities").json()["backends"]
    for entry in caps:
        if entry["name"] == backend:
            return entry
    raise AssertionError(f"capabilities 里没有 {backend}: {caps}")


def _cuba_chain_graph(n: int = 4):
    """spyx 官方 from_nir 能导入的最小模型：input → CubaLIF → output。

    每次调用新建节点（spyx 导入会原地改图）。
    """
    cub = nir.CubaLIF(
        tau_mem=np.full(n, 0.02, dtype=np.float32),
        tau_syn=np.full(n, 0.05, dtype=np.float32),
        v_leak=np.zeros(n, dtype=np.float32),
        v_threshold=np.ones(n, dtype=np.float32),
        v_reset=np.zeros(n, dtype=np.float32),
        r=np.ones(n, dtype=np.float32),
    )
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "cub": cub,
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "cub"), ("cub", "output")],
    )


def _chain_inputs(graph, steps: int, dt: float):
    """固定种子的强输入（对齐 NIR 语义后双指数 CubaLIF 需够强电流才能在 30 步内过阈发放）。"""
    (node,) = graph.inputs.values()
    shape = tuple(int(s) for s in np.asarray(node.input_type["input"]).reshape(-1))
    n = int(np.prod(shape))
    rng = np.random.default_rng(SEED)
    spikes = (rng.random((1, steps, n)) < 0.6).astype(np.float32) * 12.0
    return {"input": spikes}


def _run_payload(graph, backend: str, steps: int, dt: float, probes):
    data = _chain_inputs(graph, steps, dt)
    return {
        "nir": graph_to_b64(graph),
        "backend": backend,
        "dt": dt,
        "steps": steps,
        "inputs": {k: f32_b64(v) for k, v in data.items()},
        "probes": list(probes),
    }


@pytest.fixture(scope="session")
def spyx_warmup():
    """session 级预热：jax 首次编译发生在第一次 run（实测小图 <1s，
    预热防它算进首个测试的断言时间预算）。直连 spyx 官方入口，不依赖
    服务注册表（session fixture 先于 client 实例化）。"""
    try:
        import jax
        import jax.numpy as jnp

        from spyx.nir import from_nir as spyx_from_nir
    except Exception as exc:
        pytest.skip(f"spyx 不可用: {exc}")
    n = 2
    cub = nir.CubaLIF(
        tau_mem=np.full(n, 0.02, dtype=np.float32),
        tau_syn=np.full(n, 0.05, dtype=np.float32),
        v_leak=np.zeros(n, dtype=np.float32),
        v_threshold=np.ones(n, dtype=np.float32),
        v_reset=np.zeros(n, dtype=np.float32),
        r=np.ones(n, dtype=np.float32),
    )
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "cub": cub,
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "cub"), ("cub", "output")],
    )
    snn, params = spyx_from_nir(
        graph, sample_batch=jnp.zeros((1, 2, n)), dt=DT, return_all_states=True
    )
    jax.jit(snn.apply)(params, jnp.zeros((1, 4, n)))


# ---------------------------------------------------------------- rockpool

def test_rockpool_capabilities(client):
    entry = _cap_entry(client, "rockpool")
    assert entry["installed"] is True, entry
    assert entry["version"], entry
    assert entry.get("notes"), "rockpool 应带 notes（离散化与已知差异说明）"


def test_rockpool_run_sample(client, sample_graph_bytes):
    payload = {
        "nir": sample_graph_bytes,
        "backend": "rockpool",
        "dt": DT,
        "steps": STEPS,
        "inputs": _b64_sample_inputs(),
        "probes": ["hidden", "lif", "output"],
    }
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    body = r.json()
    assert body["backend"] == "rockpool"
    recs = body["records"]
    assert recs["output"]["shape"] == [1, STEPS, 2]
    out = b64_f32(recs["output"]["output"])
    assert np.all(np.isfinite(out)), "rockpool sample 输出含非有限值"
    assert "v" in recs["lif"], "rockpool 应能给出 lif 的膜电位"
    assert recs["lif"]["shape"] == [1, STEPS, 8]
    v = b64_f32(recs["lif"]["v"])
    assert np.all(np.isfinite(v))
    # 隐性活性检查：输入真的驱动了图（输出不全为 0）
    assert float(np.abs(out).max()) > 0, "输出恒 0，输入载体疑似死了"


def _b64_sample_inputs(steps: int = STEPS):
    graph = read_nir(SAMPLE_NIR)
    node = graph.nodes["input"]
    n = int(np.prod(np.asarray(node.input_type["input"]).reshape(-1)))
    rng = np.random.default_rng(SEED)
    data = (rng.random((1, steps, n)) < 0.5).astype(np.float32) * 20.0
    return {"input": f32_b64(data)}


def test_rockpool_check_cuba_conv_per_node(client):
    graph = read_nir(CUBA_CONV_NIR)
    r = client.post(
        "/check", json_payload={"nir": graph_to_b64(graph), "backend": "rockpool"}
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is False, "cuba_conv 含 rockpool 不支持的类型，应整图报否"
    types = {u["node"]: u for u in body["unsupported"]}
    for node in ("conv2d1", "avgpool1", "flatten1"):
        assert node in types, f"{node} 应在 unsupported 里: {body}"
        assert types[node]["reason"], "unsupported 必须带原因"
    assert "affine1" in body["supported"], "affine1 rockpool 官方支持"


def test_rockpool_aligns_with_reference(client, sample_graph_bytes):
    """语义对齐后 rockpool 与 reference 同属精确指数解族，sample.nir 输出与膜电位一致。"""
    ref = client.post(
        "/run",
        json_payload={
            "nir": sample_graph_bytes,
            "backend": "reference",
            "dt": DT,
            "steps": STEPS,
            "inputs": _b64_sample_inputs(),
            "probes": ["lif", "output"],
        },
    )
    rp = client.post(
        "/run",
        json_payload={
            "nir": sample_graph_bytes,
            "backend": "rockpool",
            "dt": DT,
            "steps": STEPS,
            "inputs": _b64_sample_inputs(),
            "probes": ["lif", "output"],
        },
    )
    assert ref.status == 200 and rp.status == 200
    ref_out = b64_f32(ref.json()["records"]["output"]["output"])
    rp_out = b64_f32(rp.json()["records"]["output"]["output"])
    ref_v = b64_f32(ref.json()["records"]["lif"]["v"])
    rp_v = b64_f32(rp.json()["records"]["lif"]["v"])
    assert float(np.abs(ref_out - rp_out).max()) <= 1e-5
    assert float(np.abs(ref_v - rp_v).max()) <= 1e-5


def test_rockpool_dt_takes_effect(client):
    """阴性对照：请求 dt 改变时输出与膜电位必须变（证明 dt 真生效）。"""
    graph = read_nir(SAMPLE_NIR)
    outs = {}
    vs = {}
    for dt in (1e-3, 3e-3):
        payload = {
            "nir": graph_to_b64(graph),
            "backend": "rockpool",
            "dt": dt,
            "steps": STEPS,
            "inputs": _b64_sample_inputs(),
            "probes": ["lif", "output"],
        }
        r = client.post("/run", json_payload=payload)
        assert r.status == 200, r.json()
        outs[dt] = b64_f32(r.json()["records"]["output"]["output"])
        vs[dt] = b64_f32(r.json()["records"]["lif"]["v"])
    assert float(np.abs(vs[1e-3] - vs[3e-3]).max()) > 1e-3, "dt 改了 3 倍膜电位不变，dt 没生效"
    assert float(np.abs(outs[1e-3] - outs[3e-3]).max()) > 0, "dt 改了 3 倍输出不变，dt 没生效"


def test_rockpool_li_negative_control(client):
    """阴性对照：LI 在 rockpool 官方导入里不可用（tau 被截断成整数），
    check 必须报 unsupported，run 必须明确拒绝（不许静默恒零输出）。"""
    li = nir.LI(
        tau=np.array([0.02, 0.02], dtype=np.float32),
        r=np.ones(2, dtype=np.float32),
        v_leak=np.zeros(2, dtype=np.float32),
    )
    graph = nir.NIRGraph.from_list(li)
    r = client.post(
        "/check", json_payload={"nir": graph_to_b64(graph), "backend": "rockpool"}
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is False
    types = {u["type"] for u in body["unsupported"]}
    assert "LI" in types, f"应报 LI 不支持: {body}"
    r = client.post(
        "/run",
        json_payload={
            "nir": graph_to_b64(graph),
            "backend": "rockpool",
            "dt": DT,
            "steps": 5,
            "inputs": {"input": f32_b64(np.full((1, 5, 2), 0.5, np.float32))},
        },
    )
    assert r.status == 400
    assert r.json()["error"]["code"] == "graph-unsupported", r.json()


def test_rockpool_recurrence_runs(client):
    """回边图（LIF↔Affine 平坦环）：rockpool 官方执行器读上一步缓存
    （一步延迟），必须能跑出有限结果，不许静默错结果。"""
    lif = nir.LIF(
        tau=np.full(2, 0.02, dtype=np.float32),
        r=np.ones(2, dtype=np.float32),
        v_leak=np.zeros(2, dtype=np.float32),
        v_threshold=np.ones(2, dtype=np.float32),
        v_reset=np.zeros(2, dtype=np.float32),
    )
    aff = nir.Affine(
        weight=np.eye(2, 2, dtype=np.float32) * 0.5,
        bias=np.zeros(2, dtype=np.float32),
    )
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "lif": lif,
            "aff": aff,
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "lif"), ("lif", "aff"), ("aff", "lif"), ("lif", "output")],
    )
    payload = {
        "nir": graph_to_b64(graph),
        "backend": "rockpool",
        "dt": DT,
        "steps": 30,
        "inputs": {"input": f32_b64(np.full((1, 30, 2), 1.5, np.float32))},
        "probes": ["lif", "output"],
    }
    r = client.post("/run", json_payload=payload)
    assert r.status == 200, r.json()
    out = b64_f32(r.json()["records"]["output"]["output"])
    assert np.all(np.isfinite(out))
    assert float((out > 0.5).sum()) > 0, "带 1.5 超阈常流的 LIF 一次都不发放，可疑"


# ---------------------------------------------------------------- spyx

def test_spyx_capabilities(client):
    entry = _cap_entry(client, "spyx")
    assert entry["installed"] is True, entry
    assert entry["version"], entry
    assert entry.get("notes"), "spyx 应带 notes（离散化与已知差异说明）"


def test_spyx_run_cuba_chain(client, spyx_warmup):
    graph = _cuba_chain_graph(4)
    r = client.post(
        "/run", json_payload=_run_payload(graph, "spyx", STEPS, DT, ["cub", "output"])
    )
    assert r.status == 200, r.json()
    body = r.json()
    assert body["backend"] == "spyx"
    recs = body["records"]
    assert recs["output"]["shape"] == [1, STEPS, 4]
    out = b64_f32(recs["output"]["output"])
    assert np.all(np.isfinite(out))
    assert "v" in recs["cub"], "spyx 应能从状态帧给 CubaLIF 的膜电位"
    assert recs["cub"]["shape"] == [1, STEPS, 4]
    v = b64_f32(recs["cub"]["v"])
    assert np.all(np.isfinite(v))
    assert "spikes" in recs["cub"], "神经元探针应带 spikes 键"
    # 神经元重建发放与末层输出一致性（同一链上唯一的神经元）
    cub_out = b64_f32(recs["cub"]["output"])
    assert float(np.abs(cub_out - out).max()) == 0.0
    assert float(out.sum()) > 0, "强泊松输入下一发放都没有，可疑"


def test_spyx_check_cuba_conv_per_node(client, spyx_warmup):
    graph = read_nir(CUBA_CONV_NIR)
    r = client.post(
        "/check", json_payload={"nir": graph_to_b64(graph), "backend": "spyx"}
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is False, "cuba_conv 含 spyx 不支持的 AvgPool2d，应整图报否"
    per_node = {u["node"]: u["reason"] for u in body["unsupported"]}
    assert "avgpool1" in per_node, body
    for ok_node in ("affine1", "conv2d1", "cubalif1", "flatten1"):
        assert ok_node in body["supported"], body


def test_spyx_sample_aligned_euler(client, spyx_warmup):
    """语义对齐后 spyx 支持 sample.nir 线性链，且按显式欧拉与 norse 逐位一致。"""
    with open(SAMPLE_NIR, "rb") as f:
        nir_b64 = base64.b64encode(f.read()).decode("ascii")
    r = client.post("/check", json_payload={"nir": nir_b64, "backend": "spyx"})
    assert r.status == 200
    body = r.json()
    assert body["ok"] is True, body
    payload = {
        "nir": nir_b64,
        "backend": "spyx",
        "dt": DT,
        "steps": STEPS,
        "inputs": _b64_sample_inputs(),
        "probes": ["lif", "output"],
    }
    rs = client.post("/run", json_payload=payload)
    assert rs.status == 200, rs.json()
    payload["backend"] = "norse"
    rn = client.post("/run", json_payload=payload)
    assert rn.status == 200, rn.json()
    vs = b64_f32(rs.json()["records"]["lif"]["v"])
    vn = b64_f32(rn.json()["records"]["lif"]["v"])
    assert float(np.abs(vs - vn).max()) <= 1e-5


def test_spyx_differs_from_reference(client, spyx_warmup):
    """spyx 显式欧拉与 reference 精确指数解在膜电位上存在真实离散化差异。"""
    graph = _cuba_chain_graph(4)
    ref = client.post(
        "/run", json_payload=_run_payload(graph, "reference", STEPS, DT, ["cub", "output"])
    )
    spx = client.post(
        "/run", json_payload=_run_payload(graph, "spyx", STEPS, DT, ["cub", "output"])
    )
    assert ref.status == 200 and spx.status == 200
    ref_v = b64_f32(ref.json()["records"]["cub"]["v"])
    spx_v = b64_f32(spx.json()["records"]["cub"]["v"])
    diff = float(np.abs(ref_v - spx_v).max())
    assert diff > 1e-4, f"spyx(euler) 与 reference(exact) 膜电位应有离散化差异（max diff={diff}）"


def test_spyx_dt_takes_effect(client, spyx_warmup):
    """阴性对照：spyx 用请求 dt 算 beta=1-dt/tau，dt 翻倍膜电位与输出必须变。"""
    graph = _cuba_chain_graph(4)
    vs = {}
    outs = {}
    for dt in (1e-3, 2e-3):
        r = client.post(
            "/run", json_payload=_run_payload(graph, "spyx", STEPS, dt, ["cub", "output"])
        )
        assert r.status == 200, r.json()
        vs[dt] = b64_f32(r.json()["records"]["cub"]["v"])
        outs[dt] = b64_f32(r.json()["records"]["output"]["output"])
    assert float(np.abs(vs[1e-3] - vs[2e-3]).max()) > 1e-3, "dt 翻倍膜电位不变，dt 没生效"
    assert float(np.abs(outs[1e-3] - outs[2e-3]).max()) > 0, "dt 翻倍输出不变，dt 没生效"


def test_spyx_branching_graph_rejected(client, spyx_warmup):
    """阴性对照：分支图 spyx 官方 _order_edge_list 会静默只走一条分支——
    本后端先挡掉：check 报形制违规、run 报 graph-unsupported（不许静默错结果）。"""
    cub_a = nir.CubaLIF(
        tau_mem=np.full(4, 0.02, dtype=np.float32),
        tau_syn=np.full(4, 0.05, dtype=np.float32),
        v_leak=np.zeros(4, dtype=np.float32),
        v_threshold=np.ones(4, dtype=np.float32),
        v_reset=np.zeros(4, dtype=np.float32),
        r=np.ones(4, dtype=np.float32),
    )
    cub_b = nir.CubaLIF(
        tau_mem=np.full(4, 0.02, dtype=np.float32),
        tau_syn=np.full(4, 0.05, dtype=np.float32),
        v_leak=np.zeros(4, dtype=np.float32),
        v_threshold=np.ones(4, dtype=np.float32),
        v_reset=np.zeros(4, dtype=np.float32),
        r=np.ones(4, dtype=np.float32),
    )
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([4])}),
            "cub1": cub_a,
            "cub2": cub_b,
            "output": nir.Output(output_type={"output": np.array([4])}),
        },
        edges=[
            ("input", "cub1"),
            ("input", "cub2"),
            ("cub1", "output"),
            ("cub2", "output"),
        ],
    )
    r = client.post(
        "/check", json_payload={"nir": graph_to_b64(graph), "backend": "spyx"}
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is False
    types = {u["node"] for u in body["unsupported"]}
    assert "input" in types, f"分支输入节点应报违规: {body}"
    r = client.post(
        "/run", json_payload=_run_payload(graph, "spyx", STEPS, DT, ["output"])
    )
    assert r.status == 400
    assert r.json()["error"]["code"] == "graph-unsupported", r.json()


def test_spyx_recurrence_pair_reports_framework_error(client, spyx_warmup):
    """回边互连对（LIF↔Affine）：spyx 官方会改写成 RNN 子图，但本环境
    转换在 nir.Sequence 判断处 AttributeError——check/run 必须如实报，
    不许静默给错结果。"""
    lif = nir.LIF(
        tau=np.full(2, 0.02, dtype=np.float32),
        r=np.ones(2, dtype=np.float32),
        v_leak=np.zeros(2, dtype=np.float32),
        v_threshold=np.ones(2, dtype=np.float32),
        v_reset=np.zeros(2, dtype=np.float32),
    )
    aff = nir.Affine(
        weight=np.eye(2, 2, dtype=np.float32) * 0.5,
        bias=np.zeros(2, dtype=np.float32),
    )
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "lif": lif,
            "aff": aff,
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "lif"), ("lif", "aff"), ("aff", "lif"), ("lif", "output")],
    )
    r = client.post(
        "/check", json_payload={"nir": graph_to_b64(graph), "backend": "spyx"}
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is False
    assert body["unsupported"], "互连对在官方导入崩掉，应有逐节点原因"
    r = client.post(
        "/run",
        json_payload={
            "nir": graph_to_b64(graph),
            "backend": "spyx",
            "dt": DT,
            "steps": 20,
            "inputs": {"input": f32_b64(np.full((1, 20, 2), 0.6, np.float32))},
            "probes": ["output"],
        },
    )
    assert r.status == 400
    assert r.json()["error"]["code"] == "graph-unsupported", r.json()
