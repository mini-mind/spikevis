"""jaxsnn 后端（事件驱动，主环境）用例。

判据（跑前写死）：
- capabilities installed=True 且 version 非空，带 notes；
- 可导入模型（Input -> Linear -> CubaLIF -> Output）run 成功、有限、形状
  (1,T,N)；输入经强权重（每脉冲电荷 > 4*v_threshold，官方 ttfs 解析解门槛，
  实测标定）必有发放；膜电位不可观测（无 "v" 键），notes 写明；
- /check 逐节点：cuba_conv.nir 整图报否且逐节点带原因（官方只支持
  Input/CubaLIF/Linear；参数只读 [0]，非同质/比例非 1:2 的 CubaLIF 判否）；
  sample.nir 的 LIF 判类型不支持；
- 与 reference 差异非零（另一个框架、另一套语义）；
- dt 改变输出变（事件驱动下 dt 经输入时间戳与输出分 bin 进入：单脉冲的
  连锁发放 bins 在 dt=1e-3 全落 0，dt=1e-6 展开）；
- 回边图（LIF+Affine）明确报 graph-unsupported（Affine 官方不支持）。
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


def _chain_graph(n: int = 4, weight: float = 6.0):
    """jaxsnn 官方能导入的最小模型：input -> Linear -> CubaLIF -> output。

    weight 6.0：官方 ttfs 解析解（ratio=2）要求单脉冲电荷 > 4*v_threshold
    才发放（实测标定），6 > 4 保证泊松输入下有发放。每次调用新建节点。
    """
    cub = nir.CubaLIF(
        tau_mem=np.full(n, 0.02, dtype=np.float32),
        tau_syn=np.full(n, 0.01, dtype=np.float32),
        v_leak=np.zeros(n, dtype=np.float32),
        v_threshold=np.ones(n, dtype=np.float32),
        v_reset=np.zeros(n, dtype=np.float32),
        r=np.ones(n, dtype=np.float32),
        w_in=np.ones(n, dtype=np.float32),
    )
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "fc": nir.Linear(weight=np.full((n, n), weight, dtype=np.float32)),
            "cub": cub,
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "fc"), ("fc", "cub"), ("cub", "output")],
    )


def _chain_inputs(steps: int, n: int = 4, prob: float = 0.5):
    rng = np.random.default_rng(SEED)
    return (rng.random((1, steps, n)) < prob).astype(np.float32)


def _run_payload(graph, steps: int, dt: float, probes, inputs=None):
    data = _chain_inputs(steps) if inputs is None else inputs
    inputs_dict = data if isinstance(data, dict) else {"input": data}
    return {
        "nir": graph_to_b64(graph),
        "backend": "jaxsnn",
        "dt": dt,
        "steps": steps,
        "inputs": {k: f32_b64(v) for k, v in inputs_dict.items()},
        "probes": list(probes),
    }


@pytest.fixture(scope="session")
def jaxsnn_warmup():
    """session 级预热：jax 首次编译发生在第一次 run，防它算进断言时间预算。
    直连后端对象，不依赖服务注册表（session fixture 先于 client 实例化）。"""
    try:
        from spikevis_server.backends.jaxsnn import JaxsnnBackend
    except Exception as exc:
        pytest.skip(f"jaxsnn 不可用: {exc}")
    graph = _chain_graph(2)
    data = {"input": np.zeros((1, 4, 2), dtype=np.float32)}
    JaxsnnBackend().run(graph, data, dt=1e-3, probes=["output"], device="cpu")


# ---------------------------------------------------------------- 用例

def test_jaxsnn_capabilities(client):
    entry = _cap_entry(client, "jaxsnn")
    assert entry["installed"] is True, entry
    assert entry["version"], entry
    assert entry.get("notes"), "jaxsnn 应带 notes（事件驱动语义与已知差异说明）"


def test_jaxsnn_run_chain(client, jaxsnn_warmup):
    graph = _chain_graph(4)
    r = client.post(
        "/run", json_payload=_run_payload(graph, STEPS, DT, ["cub", "output"])
    )
    assert r.status == 200, r.json()
    body = r.json()
    assert body["backend"] == "jaxsnn"
    assert body["notes"], "jaxsnn run 应带 notes（膜电位不可观测等）"
    recs = body["records"]
    assert recs["output"]["shape"] == [1, STEPS, 4]
    out = b64_f32(recs["output"]["output"])
    assert np.all(np.isfinite(out)), "jaxsnn sample 输出含非有限值"
    assert "v" not in recs["cub"], "事件驱动拿不到膜电位，不应有 v 键"
    assert "spikes" in recs["cub"], "神经元探针应带 spikes 键"
    # 神经元探针与末层输出一致（同一条链上唯一的神经元）
    cub_out = b64_f32(recs["cub"]["output"])
    assert float(np.abs(cub_out - out).max()) == 0.0
    # 隐性活性检查：强权重下输入真的驱动了发放
    assert float(out.sum()) > 0, "电荷 > 4*v_threshold 的输入一发放都没有，可疑"


def test_jaxsnn_check_cuba_conv_per_node(client, jaxsnn_warmup):
    graph = read_nir(CUBA_CONV_NIR)
    r = client.post(
        "/check", json_payload={"nir": graph_to_b64(graph), "backend": "jaxsnn"}
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is False, "cuba_conv 含 jaxsnn 不支持的类型，应整图报否"
    assert "NotImplementedError" in (body.get("error") or ""), body
    per_node = {u["node"]: u for u in body["unsupported"]}
    for node in ("conv2d1", "avgpool1", "flatten1", "affine1"):
        assert node in per_node, f"{node} 应在 unsupported 里: {body}"
        assert per_node[node]["reason"], "unsupported 必须带原因"
    assert "cubalif1" in per_node, "cubalif1（非同质参数）也应判否: {body}"


def test_jaxsnn_check_sample(client):
    with open(SAMPLE_NIR, "rb") as f:
        nir_b64 = base64.b64encode(f.read()).decode("ascii")
    r = client.post("/check", json_payload={"nir": nir_b64, "backend": "jaxsnn"})
    assert r.status == 200
    body = r.json()
    assert body["ok"] is False
    per_node = {u["node"]: u for u in body["unsupported"]}
    assert "lif" in per_node, f"LIF 不在官方支持清单，应判否: {body}"
    assert set(body["supported"]) == {"hidden", "readout"}, body


def test_jaxsnn_differs_from_reference(client, jaxsnn_warmup):
    graph = _chain_graph(4)
    ref = client.post(
        "/run",
        json_payload={
            "nir": graph_to_b64(graph),
            "backend": "reference",
            "dt": DT,
            "steps": STEPS,
            "inputs": {"input": f32_b64(_chain_inputs(STEPS))},
            "probes": ["output"],
        },
    )
    jx = client.post(
        "/run", json_payload=_run_payload(graph, STEPS, DT, ["output"])
    )
    assert ref.status == 200 and jx.status == 200
    ref_out = b64_f32(ref.json()["records"]["output"]["output"])
    jx_out = b64_f32(jx.json()["records"]["output"]["output"])
    diff = float(np.abs(ref_out - jx_out).max())
    assert diff > 0, f"jaxsnn 与 reference 输出完全一致（max diff={diff}），不像另一个框架"


def test_jaxsnn_dt_takes_effect(client, jaxsnn_warmup):
    """阴性对照：事件驱动下 dt 经输入时间戳与输出分 bin 进入（动力学与 dt
    无关是范式本性，notes 已写明）。单脉冲连锁发放：dt=1e-3 全部落 bin 0，
    dt=1e-6 按 tau 量级的时间戳展开成多个 bin。"""
    graph = _chain_graph(1, weight=12.0)
    inputs = np.zeros((1, 40, 1), dtype=np.float32)
    inputs[0, 0, 0] = 1.5  # 单脉冲，charge 12 -> 连锁多次发放
    outs = {}
    for dt in (1e-3, 1e-6):
        r = client.post(
            "/run", json_payload=_run_payload(graph, 40, dt, ["output"], inputs)
        )
        assert r.status == 200, r.json()
        outs[dt] = b64_f32(r.json()["records"]["output"]["output"])
    diff = float(np.abs(outs[1e-3] - outs[1e-6]).max())
    assert diff > 0, f"dt 改了 1000 倍输出不变（max diff={diff}），dt 没进管线"


def test_jaxsnn_recurrence_rejected(client, jaxsnn_warmup):
    """阴性对照：回边图（LIF+Affine，官方不支持 Affine）必须明确报
    graph-unsupported，不许静默给错结果。"""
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
        "/check", json_payload={"nir": graph_to_b64(graph), "backend": "jaxsnn"}
    )
    assert r.status == 200
    body = r.json()
    assert body["ok"] is False
    types = {u["type"] for u in body["unsupported"]}
    assert "LIF" in types and "Affine" in types, body
    r = client.post(
        "/run",
        json_payload={
            "nir": graph_to_b64(graph),
            "backend": "jaxsnn",
            "dt": DT,
            "steps": 20,
            "inputs": {"input": f32_b64(np.full((1, 20, 2), 0.6, np.float32))},
            "probes": ["output"],
        },
    )
    assert r.status == 400
    assert r.json()["error"]["code"] == "graph-unsupported", r.json()
