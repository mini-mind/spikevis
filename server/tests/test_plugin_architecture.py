"""插件架构用例：contracts / registry / service 分层（重构守卫）。

判据（跑前写死）：
- registry 能把 SPECS 全部加载成功（每个 spec 的展示名都有注册实例）；
- 每个主环境后端模块都提供模块级 BACKEND 与 META，META 的
  kind/integration/discretization 在枚举内且与 BACKEND.name 一致；
- capabilities 每条带 meta 字段（枚举合法；向后兼容键保留）；
- 运行时 register_backend 插件生效（capabilities 出现、/check /run 可用），
  unregister_backend 清理干净；
- register_spec 运行时追加加载清单生效；
- service 层（含其传递依赖）不 import starlette（分层守卫，静态源码扫描）；
- service 可脱离 HTTP 直接调用；
- mapped 族的 check() 是同一份实现：reference 与 brian2/nengo 对同一图的
  check 输出逐字一致（除消息里的后端名）。
"""

from __future__ import annotations

import ast
import importlib
import io
import base64

import nir
import numpy as np

from conftest import MemoryClient, TOKEN, nir_file_bytes, SAMPLE_NIR

from spikevis_server.contracts import (
    DISCRETIZATIONS,
    INTEGRATIONS,
    KINDS,
    Backend,
    BackendMeta,
    CheckResult,
)


# ---------------------------------------------------------------- registry

def test_registry_loads_all_specs():
    from spikevis_server.backends.registry import SPECS, get_backend, load_backends

    loaded = load_backends(None)
    assert set(loaded) >= {spec.display_name() for spec in SPECS}, (
        f"有 spec 没加载成功: {loaded} vs {[s.display_name() for s in SPECS]}"
    )
    for spec in SPECS:
        backend = get_backend(spec.display_name())
        assert backend is not None, f"{spec.display_name()} 未注册"
        assert backend.name == spec.display_name() or spec.env, (
            f"{spec.display_name()} 的 BACKEND.name={backend.name!r} 与清单不一致"
        )


def test_modules_export_backend_and_meta():
    from spikevis_server.backends.registry import SPECS

    for spec in SPECS:
        if spec.env:
            continue  # 独立环境模块不在主进程 import（依赖互斥）
        mod = importlib.import_module(spec.module)
        backend = getattr(mod, "BACKEND", None)
        meta = getattr(mod, "META", None)
        assert backend is not None, f"{spec.module} 缺模块级 BACKEND"
        assert isinstance(meta, BackendMeta), f"{spec.module} 缺 META（BackendMeta）"
        assert meta.name == backend.name, (
            f"{spec.module} 的 META.name={meta.name!r} != BACKEND.name={backend.name!r}"
        )
        assert meta.kind in KINDS, meta
        assert meta.integration in INTEGRATIONS, meta
        assert meta.discretization in DISCRETIZATIONS, meta
        # 模块 META 与实例 META 是同一份（不能各写各的）
        assert getattr(backend, "meta", None) is meta


def test_capabilities_meta_fields(client):
    body = client.get("/capabilities").json()
    assert body["backends"], "capabilities 为空"
    by_name = {b["name"]: b for b in body["backends"]}
    for name, entry in by_name.items():
        meta = entry.get("meta")
        assert isinstance(meta, dict), f"{name} 缺 meta 字段: {entry}"
        assert meta["kind"] in KINDS, meta
        assert meta["integration"] in INTEGRATIONS, meta
        assert meta["discretization"] in DISCRETIZATIONS, meta
        # 向后兼容键（重构前的响应形状）
        for key in ("name", "installed", "version", "error"):
            assert key in entry, f"{name} 缺旧键 {key}: {entry}"
    # 参照实现的固定档位
    ref_meta = by_name["reference"]["meta"]
    assert ref_meta["kind"] == "reference"
    assert ref_meta["integration"] == "mapped"
    assert ref_meta["discretization"] == "exact"
    # snnTorch 按请求 dt 显式欧拉离散，不再有 assumed_dt 字段
    snn_meta = by_name["snntorch"]["meta"]
    assert "assumed_dt" not in snn_meta
    assert snn_meta["discretization"] == "euler"
    # 独立环境后端：integration=external、optional_env 指向环境目录名
    assert by_name["brainpy"]["meta"]["integration"] == "external"
    assert by_name["brainpy"]["meta"]["optional_env"] == "brainpy"
    assert by_name["spinnaker2"]["meta"]["integration"] == "external"
    assert by_name["spinnaker2"]["meta"]["optional_env"] == "spinnaker2"
    # 占位后端也是普通模块：kind=unavailable、integration=placeholder
    for name in ("lava", "lava-dl"):
        assert by_name[name]["meta"]["integration"] == "placeholder", name


# ---------------------------------------------------------------- 插件入口

class _DummyPluginBackend(Backend):
    """最小插件后端：check 全支持，run 返回全零。"""

    name = "dummy-plugin"
    meta = BackendMeta(
        name="dummy-plugin",
        kind="framework",
        integration="official",
        discretization="exact",
        notes="测试插件",
    )

    def available(self):
        return True, None

    def version(self):
        return "9.9.9"

    def check(self, graph):
        return CheckResult(ok=True, supported=list(graph.nodes), unsupported=[])

    def run(self, graph, data, dt, probes, device="cpu", deadline=None,
            custom_sources=None, info=None):
        _ = (graph, dt, deadline, custom_sources)
        if info is not None:
            info.setdefault("notes", "dummy")
        src = next(iter(data.values()))
        return {p: {"output": np.zeros_like(src)} for p in probes}


def _scale_graph_b64() -> str:
    graph = nir.NIRGraph.from_list(
        nir.Scale(scale=np.array([2.0], dtype=np.float32))
    )
    buf = io.BytesIO()
    nir.write(buf, graph)
    return base64.b64encode(buf.getvalue()).decode()


def test_runtime_register_backend_plugin(client):
    from spikevis_server.backends.registry import (
        SPECS,
        get_backend,
        register_backend,
        unregister_backend,
    )

    register_backend("dummy-plugin", _DummyPluginBackend())
    try:
        # 注册表立即可查
        assert get_backend("dummy-plugin") is not None
        # capabilities 出现该插件（带 meta），且排在 SPECS 清单之后
        caps = client.get("/capabilities").json()["backends"]
        names = [b["name"] for b in caps]
        assert names[: len(SPECS)] == [s.display_name() for s in SPECS]
        assert names[-1] == "dummy-plugin"
        entry = caps[-1]
        assert entry["installed"] is True
        assert entry["version"] == "9.9.9"
        assert entry["meta"]["name"] == "dummy-plugin"
        assert entry["meta"]["integration"] == "official"
        # HTTP 全链路可用：/check 与 /run
        nir_b64 = _scale_graph_b64()
        r = client.post(
            "/check", json_payload={"nir": nir_b64, "backend": "dummy-plugin"}
        )
        assert r.status == 200
        assert r.json()["ok"] is True
        payload = {
            "nir": nir_b64,
            "backend": "dummy-plugin",
            "dt": 1e-3,
            "steps": 3,
            "inputs": {"input": base64.b64encode(
                np.ones((1, 3, 1), dtype="<f4").tobytes()).decode()},
        }
        r = client.post("/run", json_payload=payload)
        assert r.status == 200, r.json()
        body = r.json()
        assert body["backend"] == "dummy-plugin"
        from conftest import b64_f32

        out = b64_f32(body["records"]["output"]["output"])
        assert np.all(out == 0.0)
    finally:
        unregister_backend("dummy-plugin")
    # 注销后 capabilities 回到 SPECS 清单（插件条目被摘掉）
    names = [b["name"] for b in client.get("/capabilities").json()["backends"]]
    assert names == [s.display_name() for s in SPECS]
    assert get_backend("dummy-plugin") is None


def test_register_spec_appends_to_specs():
    from spikevis_server.backends.registry import (
        KNOWN_BACKENDS,
        SPECS,
        register_spec,
    )
    from spikevis_server.contracts import BackendSpec

    n_specs, n_known = len(SPECS), len(KNOWN_BACKENDS)
    spec = BackendSpec(module="some_third_party.backend_x", name="third-party-x")
    try:
        register_spec(spec)
        assert len(SPECS) == n_specs + 1
        assert KNOWN_BACKENDS[-1] == "third-party-x"
        assert spec.display_name() == "third-party-x"
    finally:
        SPECS.remove(spec)
        KNOWN_BACKENDS.remove("third-party-x")
    assert len(SPECS) == n_specs and len(KNOWN_BACKENDS) == n_known


def test_register_node_mapping_registry_lookup():
    from spikevis_server.backends.registry import (
        node_mapping,
        register_node_mapping,
    )

    def factory(node, dt):  # pragma: no cover（只验证注册表存取）
        raise NotImplementedError

    register_node_mapping("dummy-mapping-target", nir.Scale, factory)
    try:
        assert node_mapping("dummy-mapping-target", nir.Scale) is factory
        assert node_mapping("dummy-mapping-target", nir.Linear) is None
        assert node_mapping("no-such-backend", nir.Scale) is None
    finally:
        from spikevis_server.backends.registry import _NODE_MAPPINGS

        _NODE_MAPPINGS.pop("dummy-mapping-target", None)


# ---------------------------------------------------------------- service 分层

def _local_spikevis_sources(start: str) -> dict:
    """从 start 出发，收集 spikevis_server.* 传递依赖的源码（静态扫描用）。"""
    seen: dict = {}
    stack = [start]
    while stack:
        mod_name = stack.pop()
        if mod_name in seen:
            continue
        mod = importlib.import_module(mod_name)
        path = getattr(mod, "__file__", None)
        seen[mod_name] = open(path, encoding="utf-8").read() if path else ""
        tree = ast.parse(seen[mod_name])
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("spikevis_server"):
                        stack.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:  # 绝对导入：按字面解析
                    resolved = node.module or ""
                else:  # 相对导入：按当前包解析
                    base = getattr(mod, "__package__", "") or ""
                    if node.level > 1:  # ..xxx：再往上一层
                        base = base.rsplit(".", node.level - 1)[0]
                    resolved = f"{base}.{node.module}" if node.module else base
                if resolved.startswith("spikevis_server"):
                    stack.append(resolved)
    return seen


def _starlette_imports(src: str) -> list:
    """AST 级检查：源码里真实的 starlette import 语句（docstring 提及不算）。"""
    hits = []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "starlette":
                    hits.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "starlette":
                hits.append(f"from {node.module} import ...")
    return hits


def test_service_layer_no_starlette():
    """分层守卫：service 及其传递依赖（含 backends 子树）不 import starlette。

    auth/http 才是 starlette 侧；service 必须能在测试里脱离 HTTP 直接调用。
    """
    sources = _local_spikevis_sources("spikevis_server.service")
    assert "spikevis_server.service" in sources
    assert "spikevis_server.backends.registry" in sources  # 经 registry 拿后端
    for mod_name, src in sources.items():
        hits = _starlette_imports(src)
        assert not hits, f"{mod_name} 引入了 starlette: {hits}"
    # HTTP 侧的反向对照：http.py 必然 import starlette（扫描本身有效）
    http_src = open(
        importlib.import_module("spikevis_server.http").__file__, encoding="utf-8"
    ).read()
    assert _starlette_imports(http_src)


def test_service_direct_call(sample_graph_bytes):
    """service 不经 HTTP 直接可用（check/run/export 三条路径）。"""
    from spikevis_server.backends.registry import load_backends
    from spikevis_server.service import SimulationService

    load_backends(None)
    svc = SimulationService(allow_custom=False)
    result = svc.check({"nir": sample_graph_bytes, "backend": "reference"})
    assert result["ok"] is True
    assert sorted(result["supported"]) == ["hidden", "lif", "readout"]

    run = svc.run(
        {
            "nir": sample_graph_bytes,
            "backend": "reference",
            "dt": 1e-3,
            "steps": 5,
            "inputs": {"input": base64.b64encode(
                np.ones((1, 5, 4), dtype="<f4").tobytes()).decode()},
        },
        encode=False,
    )
    assert run["backend"] == "reference"
    assert run["records"]["output"]["output"].shape == (1, 5, 2)
    # export-data 是合法 HDF5 字节（官方 nir.read_data 能读回）
    blob = svc.export_data(
        {
            "nir": sample_graph_bytes,
            "backend": "reference",
            "dt": 1e-3,
            "steps": 5,
            "inputs": {"input": base64.b64encode(
                np.ones((1, 5, 4), dtype="<f4").tobytes()).decode()},
        }
    )
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".hdf5", delete=False) as f:
        f.write(blob)
        path = f.name
    graph_data = nir.read_data(path)
    assert set(graph_data.nodes.keys()) == {"output"}


def test_unregistered_backend_clear_error(sample_graph_bytes):
    """SPECS 里的名字但本次没加载成功（模拟）：backend-unavailable 而非 unknown。"""
    from spikevis_server.backends.registry import (
        KNOWN_BACKENDS,
        get_backend,
    )
    from spikevis_server.errors import unknown_backend
    from spikevis_server.service import _load_graph_and_backend

    payload = {"nir": sample_graph_bytes, "backend": "reference"}
    # sanity：正常路径能找到
    graph, backend, name = _load_graph_and_backend(payload)
    assert name == "reference"
    # 把 reference 从注册表摘掉（模拟"已知但未加载"），必须报 backend-unavailable
    import spikevis_server.backends.registry as reg

    saved = reg._REGISTRY.pop("reference")
    try:
        try:
            _load_graph_and_backend(payload)
            raise AssertionError("应当报 backend-unavailable")
        except Exception as exc:
            code = getattr(exc, "code", "")
            assert code == "backend-unavailable", (code, exc)
    finally:
        reg._REGISTRY["reference"] = saved
    # 完全未知的名字：unknown-backend
    try:
        _load_graph_and_backend({"nir": sample_graph_bytes, "backend": "no-such"})
        raise AssertionError("应当报 unknown-backend")
    except Exception as exc:
        assert getattr(exc, "code", "") == "unknown-backend"


# ---------------------------------------------------------------- mapped 族 check

def test_mapped_check_shared_by_family(sample_graph_bytes):
    """mapped 族的 check 是同一份基类实现：reference 与 brian2/nengo 对同一
    图的判定逐字一致（消息里的后端名除外；brainpy 在子进程，不在此对）。"""
    from spikevis_server.backends.registry import get_backend, load_backends

    load_backends(None)
    ref = get_backend("reference").check(nir.read(SAMPLE_NIR))
    assert ref.ok is True
    for name in ("brian2", "nengo"):
        backend = get_backend(name)
        if backend is None or not backend.available()[0]:
            continue
        result = backend.check(nir.read(SAMPLE_NIR))
        assert result.ok == ref.ok
        assert sorted(result.supported) == sorted(ref.supported), name
        assert result.unsupported == ref.unsupported, name
        assert result.error == ref.error, name
