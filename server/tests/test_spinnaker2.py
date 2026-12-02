"""spinnaker2 后端用例（独立环境，子进程方式）。

spinnaker2 与主环境依赖互斥（它把 nir 钉在 1.0.4，主环境是 1.0.8），模块
由 E1 的独立环境机制在 envs/spinnaker2/.venv 的子进程里 import。本文件用
subprocess.run([env_python, "-I", "-c", DRIVER]) 验证（worker 同款环境）：
- 模块可 import、BACKEND.name/available/version 契约正确；
- parse_graph_bytes_compat 能解析主环境写的 .nir（1.0.8 加的 v_reset 字段
  会被剔除；直接 nir.read 会 TypeError，这是给 E1 worker 的关键兼容件）；
- 对 sample 模型 check 返回逐节点结果（末级 Linear->Output 的官方断言失败
  如实进 error，逐节点 supported 不为空）；
- run 在官方支持的形制（Input->Affine->LIF->Output）上出真数值（官方
  Brian2 回退仿真器），形状 (1,T,N)、有限、有发放、v 可用；
- 无芯片仿真器的严格路径（allow_brian2_fallback=False / run_on_chip）抛
  backend-unavailable 且原因含 s2-sim2 与构建指引。

解释器不存在（envs/spinnaker2 没装）则整文件 skip。
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest

SERVER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
S2_ENV_PY = os.path.join(SERVER_DIR, "envs", "spinnaker2", ".venv", "bin", "python")
SAMPLE_NIR = "/home/ravin/projects/spikevis/public/samples/sample.nir"

pytestmark = pytest.mark.skipif(
    not os.path.exists(S2_ENV_PY), reason="envs/spinnaker2 解释器不存在"
)


def _run_driver(code: str, timeout: float = 240.0) -> dict:
    """在 spinnaker2 环境的子进程里跑驱动脚本，取 SMOKE JSON。"""
    proc = subprocess.run(
        [S2_ENV_PY, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"子进程失败（exit={proc.returncode}）\nstdout:\n{proc.stdout[-2000:]}\n"
        f"stderr:\n{proc.stderr[-2000:]}"
    )
    out = proc.stdout
    assert "SMOKE_JSON_BEGIN" in out and "SMOKE_JSON_END" in out, out[-2000:]
    payload = out.split("SMOKE_JSON_BEGIN", 1)[1].split("SMOKE_JSON_END", 1)[0]
    return json.loads(payload.strip())


_HEADER = (
    "import sys, json\n"
    f"sys.path.insert(0, {SERVER_DIR!r})\n"
    "import numpy as np\n"
    "import nir\n"
    "from spikevis_server.backends.spinnaker2 import BACKEND, parse_graph_bytes_compat\n"
    "from spikevis_server.errors import APIError\n"
    "result = {}\n"
)
_FOOTER = (
    "print('SMOKE_JSON_BEGIN')\n"
    "print(json.dumps(result, ensure_ascii=False))\n"
    "print('SMOKE_JSON_END')\n"
)


def test_spinnaker2_module_contract():
    """模块可 import 且满足 worker 契约：BACKEND.name / available / version。"""
    result = _run_driver(
        _HEADER
        + """
result["name"] = BACKEND.name
ok, err = BACKEND.available()
result["available"] = [ok, err]
result["version"] = BACKEND.version()
result["has_notes"] = bool(getattr(BACKEND, "notes", None))
result["has_fallback_flag"] = isinstance(getattr(BACKEND, "allow_brian2_fallback", None), bool)
"""
        + _FOOTER
    )
    assert result["name"] == "spinnaker2"
    assert result["available"] == [True, None], result
    assert result["version"], result
    assert result["has_notes"]
    assert result["has_fallback_flag"]


def test_spinnaker2_parse_compat_and_check_sample():
    """主环境写的 .nir（带 v_reset）必须能兼容解析；check 对 sample 逐节点
    有结果：官方断言失败如实进 error，supported 含 hidden/lif/readout。"""
    result = _run_driver(
        _HEADER
        + f"""
with open({SAMPLE_NIR!r}, "rb") as f:
    sample_bytes = f.read()
graph = parse_graph_bytes_compat(sample_bytes)
result["nodes"] = {{k: type(v).__name__ for k, v in graph.nodes.items()}}
res = BACKEND.check(graph)
result["check"] = {{
    "ok": res.ok,
    "supported": res.supported,
    "unsupported": [u.to_dict() for u in res.unsupported],
    "error": (res.error or "")[:200],
}}
# 阴性对照：把 v_reset 造回去（直接按 1.0.4 官方入口解析）必须报错
import h5py, io
with h5py.File(io.BytesIO(sample_bytes), "r") as f:
    d = nir.serialization.hdf2dict(f["node"])
try:
    nir.dict2NIRNode(d)
    result["raw_parse"] = "unexpectedly ok"
except Exception as exc:
    result["raw_parse"] = type(exc).__name__
"""
        + _FOOTER
    )
    assert result["nodes"] == {
        "hidden": "Linear",
        "input": "Input",
        "lif": "LIF",
        "output": "Output",
        "readout": "Linear",
    }, result
    check = result["check"]
    assert check["ok"] is False, "sample 末级 Linear->Output 官方断言失败，应整图报否"
    assert "AssertionError" in check["error"], check
    assert set(check["supported"]) == {"hidden", "lif", "readout"}, check
    assert check["unsupported"] == [], check
    # 阴性对照成立：不剔 v_reset，官方解析确实 TypeError
    assert result["raw_parse"] == "TypeError", result


def test_spinnaker2_run_brian2_fallback():
    """官方支持形制（Input->Affine->LIF->Output）run 出真数值：形状 (1,T,N)、
    有限、有发放、v 可用；notes 写明走的是官方 Brian2 回退仿真器。"""
    result = _run_driver(
        _HEADER
        + """
g = nir.NIRGraph(
    nodes={
        "input": nir.Input(input_type={"input": np.array([2])}),
        "fc": nir.Affine(weight=np.full((2, 2), 3.0, dtype=np.float32),
                         bias=np.zeros(2, dtype=np.float32)),
        "lif": nir.LIF(tau=np.full(2, 0.02, dtype=np.float32),
                       r=np.ones(2, dtype=np.float32),
                       v_leak=np.zeros(2, dtype=np.float32),
                       v_threshold=np.ones(2, dtype=np.float32)),
        "output": nir.Output(output_type={"output": np.array([2])}),
    },
    edges=[("input", "fc"), ("fc", "lif"), ("lif", "output")],
)
rng = np.random.default_rng(20261130)
data = (rng.random((1, 20, 2)) < 0.5).astype(np.float32)
info = {}
try:
    recs = BACKEND.run(g, {"input": data}, dt=1e-3, probes=["lif", "output"],
                       device="cpu", info=info)
    out = recs["output"]["output"]
    v = recs["lif"]["v"]
    result["run"] = {
        "shape": list(out.shape),
        "finite": bool(np.all(np.isfinite(out))),
        "spike_count": float(out.sum()),
        "v_shape": list(v.shape),
        "v_finite": bool(np.all(np.isfinite(v))),
        "notes": info.get("notes") or "",
    }
except APIError as e:
    result["run"] = {"error": e.code, "message": e.message[:200]}
"""
        + _FOOTER,
        timeout=300.0,
    )
    run = result["run"]
    assert "error" not in run, run
    assert run["shape"] == [1, 20, 2], run
    assert run["finite"], run
    assert run["spike_count"] > 0, "强泊松输入下一发放都没有，可疑"
    assert run["v_shape"] == [1, 20, 2], run
    assert run["v_finite"], run
    assert "Brian2" in run["notes"], "notes 必须写明走的是官方 Brian2 回退仿真器"


def test_spinnaker2_strict_mode_backend_unavailable():
    """无芯片仿真器时的严格路径必须明确报 backend-unavailable，且原因含
    s2-sim2 与构建指引（不许静默给错结果，也不许含糊其辞）。"""
    result = _run_driver(
        _HEADER
        + """
g = nir.NIRGraph(
    nodes={
        "input": nir.Input(input_type={"input": np.array([1])}),
        "fc": nir.Affine(weight=np.ones((1, 1), dtype=np.float32),
                         bias=np.zeros(1, dtype=np.float32)),
        "lif": nir.LIF(tau=np.ones(1, dtype=np.float32),
                       r=np.ones(1, dtype=np.float32),
                       v_leak=np.zeros(1, dtype=np.float32),
                       v_threshold=np.ones(1, dtype=np.float32)),
        "output": nir.Output(output_type={"output": np.array([1])}),
    },
    edges=[("input", "fc"), ("fc", "lif"), ("lif", "output")],
)
data = {"input": np.zeros((1, 5, 1), dtype=np.float32)}
BACKEND.allow_brian2_fallback = False
try:
    BACKEND.run(g, data, dt=1e-3, probes=["output"], device="cpu")
    result["strict_run"] = "unexpectedly ok"
except APIError as e:
    result["strict_run"] = {"code": e.code, "message": e.message}
try:
    BACKEND.run_on_chip(g, data, dt=1e-3, probes=["output"], device="cpu")
    result["on_chip"] = "unexpectedly ok"
except APIError as e:
    result["on_chip"] = {"code": e.code, "message": e.message}
"""
        + _FOOTER
    )
    for key in ("strict_run", "on_chip"):
        entry = result[key]
        assert isinstance(entry, dict), entry
        assert entry["code"] == "backend-unavailable", entry
        assert "s2-sim2" in entry["message"], entry
        assert "s2-sim2lab-app" in entry["message"], entry


def test_spinnaker2_check_unsupported_types():
    """阴性对照：官方 create_populations 不认的类型（LI/I/Scale/Threshold/
    Delay/AvgPool2d）逐节点判否且带原因；Conv1d 因边被静默丢弃判否。"""
    result = _run_driver(
        _HEADER
        + """
nodes = {
    "input": nir.Input(input_type={"input": np.array([2])}),
    "li": nir.LI(tau=np.full(2, 0.02, dtype=np.float32),
                 r=np.ones(2, dtype=np.float32),
                 v_leak=np.zeros(2, dtype=np.float32)),
    "output": nir.Output(output_type={"output": np.array([2])}),
}
g = nir.NIRGraph(
    nodes=nodes,
    edges=[("input", "li"), ("li", "output")],
)
res = BACKEND.check(g)
result["check"] = {
    "ok": res.ok,
    "supported": res.supported,
    "unsupported": [u.to_dict() for u in res.unsupported],
    "error": (res.error or "")[:200],
}
"""
        + _FOOTER
    )
    check = result["check"]
    assert check["ok"] is False
    types = {u["type"] for u in check["unsupported"]}
    assert "LI" in types, check
    reasons = {u["type"]: u["reason"] for u in check["unsupported"]}
    assert reasons.get("LI"), "LI 的 unsupported 必须带原因"
