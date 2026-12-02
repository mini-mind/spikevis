"""后端注册表：唯一的内置后端清单（SPECS）与运行时插件入口。

架构约定（重构后的统一插件机制）：
- ``SPECS``：唯一清单，一条 ``BackendSpec`` = {module, env, optional, order,
  name}。env 为空 → 主环境直接 import 模块、取模块级 ``BACKEND`` 实例注册；
  env 非空 → 包成 ``ExternalProcessBackend``（worker 侧同一套契约：import
  模块、取 BACKEND）。没有名字映射、没有特殊分支——lava_dl 的对外名
  "lava-dl" 就写在它那条 spec 的 name 字段里，占位后端也是一个普通模块。
- 后端模块只提供模块级 ``BACKEND`` 实例与 ``META``（能力元数据），不在
  import 时自行注册——注册由本模块的加载器统一做（顺序、过滤、名字都以
  清单为准）。
- ``register_backend`` / ``register_node_mapping`` / ``register_spec`` 是
  插件入口：第三方可在运行时追加后端实例、节点映射或加载清单。

应用层（app.py / dump_node_support.py）只 import 本模块与 contracts，不
import 任何具体后端模块。
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Callable, Dict, List, Optional

from ..contracts import (
    Backend,
    BackendMeta,
    BackendSpec,
    meta_of,
)

# ---------------------------------------------------------------- 清单
# 内置后端清单（顺序刻意安排：先无重依赖的参照实现，再 torch 系官方导入，
# 占位兜底，再独立环境子进程后端，最后主环境 jax 系）。order 是加载与展示
# 的冻结顺序；新增内置后端在合适位置插一条即可。
SPECS: List[BackendSpec] = [
    BackendSpec(module="spikevis_server.backends.reference", order=10),      # 纯 numpy 参照
    BackendSpec(module="spikevis_server.backends.norse", order=20),          # torch 系官方导入
    BackendSpec(module="spikevis_server.backends.snntorch", order=30),
    BackendSpec(module="spikevis_server.backends.sinabs", order=40),
    BackendSpec(module="spikevis_server.backends.spikingjelly", order=50),
    BackendSpec(module="spikevis_server.backends.lava_dl", name="lava-dl", order=60),  # 占位（已归档）
    BackendSpec(module="spikevis_server.backends.lava", order=70),           # 占位（无 NIR 入口）
    BackendSpec(module="spikevis_server.backends.brian2", order=80),         # 自写映射
    BackendSpec(module="spikevis_server.backends.rockpool", order=90),       # torch 底座官方导入
    BackendSpec(module="spikevis_server.backends.nengo", order=100),         # 自写映射
    BackendSpec(module="spikevis_server.backends.spyx", order=110),          # jax/haiku 官方导入
    BackendSpec(module="spikevis_server.backends.brainpy",
                env="brainpy", order=120),   # 独立环境（子进程执行，见 external.py）
    BackendSpec(module="spikevis_server.backends.spinnaker2",
                env="spinnaker2", order=130),  # 独立环境（子进程执行）
    BackendSpec(module="spikevis_server.backends.jaxsnn", order=140),        # jax 事件驱动官方导入
]

# ---------------------------------------------------------------- 注册表
# 对外展示与查找顺序：内置 spec 的展示名 + 运行时插件追加的名字。
KNOWN_BACKENDS: List[str] = [spec.display_name() for spec in SPECS]

_REGISTRY: Dict[str, Backend] = {}
# backend 名 -> {nir 节点类: factory(node, dt) -> 框架模块}
_NODE_MAPPINGS: Dict[str, Dict[type, Callable[[Any, float], Any]]] = {}


def register_backend(name: str, backend: Backend) -> None:
    """注册（或覆盖）一个后端实例。name 会出现在 capabilities 里。"""
    if not isinstance(name, str) or not name:
        raise ValueError("backend name 必须是非空字符串")
    _REGISTRY[name] = backend
    if name not in KNOWN_BACKENDS:
        KNOWN_BACKENDS.append(name)


def unregister_backend(name: str) -> None:
    """注销一个后端实例（插件/测试清理用；内置清单里的名字保留展示位）。"""
    _REGISTRY.pop(name, None)
    # 只从展示清单摘掉运行时追加的名字；内置 spec 名保留（它仍"已知"，只是没加载）
    if name not in {s.display_name() for s in SPECS} and name in KNOWN_BACKENDS:
        KNOWN_BACKENDS.remove(name)


def register_spec(spec: BackendSpec) -> None:
    """运行时追加一条加载清单（下一次 load_backends 生效）。"""
    if not isinstance(spec, BackendSpec):
        raise ValueError("register_spec 需要 BackendSpec 实例")
    SPECS.append(spec)
    if spec.display_name() not in KNOWN_BACKENDS:
        KNOWN_BACKENDS.append(spec.display_name())


def register_node_mapping(
    backend: str, nir_node_class: type, factory: Callable[[Any, float], Any]
) -> None:
    """为某后端注册节点映射：nir_node_class → factory(node, dt)。

    factory 返回的模块会被该后端的执行器逐步调用。对 torch 系后端，
    约定 factory(node, dt) -> torch.nn.Module，forward 输入本步张量、
    输出本步张量，状态由模块自持（或由适配器包裹）。
    """
    _NODE_MAPPINGS.setdefault(backend, {})[nir_node_class] = factory


def get_backend(name: str) -> Optional[Backend]:
    return _REGISTRY.get(name)


def registered_backends() -> Dict[str, Backend]:
    return dict(_REGISTRY)


def node_mapping(backend: str, nir_node_class: type) -> Optional[Callable]:
    return _NODE_MAPPINGS.get(backend, {}).get(nir_node_class)


# ---------------------------------------------------------------- 能力表

def backend_capabilities() -> List[Dict[str, Any]]:
    """capabilities 接口的 backends 数组：逐个探测，缺依赖不报错。

    每条含旧键（name/installed/version/error[/notes]，前端与既有测试依赖）
    与新键 meta（contracts.BackendMeta 的字段，统一展示接入方式与离散化）。
    """
    entries = []
    for name in KNOWN_BACKENDS:
        backend = _REGISTRY.get(name)
        if backend is None:
            entries.append(
                {
                    "name": name,
                    "installed": False,
                    "version": None,
                    "error": "后端未注册（服务启动时未加载）",
                    "meta": BackendMeta(
                        name=name,
                        kind="unavailable",
                        integration="placeholder",
                        discretization="none",
                        notes="已知后端，但本次服务启动未加载成功（缺依赖等）",
                        note_code="backend.unregistered",
                    ).to_dict(),
                }
            )
            continue
        ok, err = backend.available()
        version = backend.version() if ok else None
        meta = meta_of(backend)
        entry: Dict[str, Any] = {
            "name": name,
            "installed": bool(ok),
            "version": version,
            "error": err if not ok else None,
            "meta": meta.to_dict(),
        }
        # notes：后端实例的动态说明（如 external 握手后换成的子进程说明）优先，
        # 没有就用 META 里的静态说明（重构前四个 torch 后端只有类属性 notes，
        # 现在统一进了 META——键保持原样，前端与测试依赖不变）
        notes = getattr(backend, "notes", None) or meta.notes
        if notes:
            entry["notes"] = notes
        if meta.note_code:
            entry["note_code"] = meta.note_code
            entry["note_params"] = dict(meta.note_params)
        entries.append(entry)
    return entries


# ---------------------------------------------------------------- 加载器

def load_backends(enabled: Optional[List[str]] = None,
                  envs_dir: Optional[str] = None) -> List[str]:
    """按 SPECS 清单加载内置后端；依赖缺失就跳过，返回成功加载的名字。

    enabled 为 None 表示全部尝试；按 spec.order 升序加载（与展示顺序一致）。
    envs_dir：独立环境后端的环境根目录（CLI --envs-dir），缺省 server/envs。
    独立环境 spec 只注册 ExternalProcessBackend 实例，不在主进程导入其模块
    ——模块要在各自 .venv 的子进程里才 import 得动（worker 侧同一套契约：
    import 模块、取 BACKEND）。
    """
    specs = sorted(
        enumerate(SPECS), key=lambda pair: pair[1].sort_key(fallback=1000 + pair[0])
    )
    loaded: List[str] = []
    for _, spec in specs:
        display = spec.display_name()
        if enabled is not None and display not in enabled:
            continue
        if spec.env:
            _load_external_spec(spec, display, envs_dir)
            loaded.append(display)
            continue
        try:
            mod = importlib.import_module(spec.module)
        except Exception as exc:  # 缺 torch/缺框架都不致命
            _report_load_failure(spec, display, exc)
            continue
        backend = getattr(mod, "BACKEND", None)
        if backend is None or not hasattr(backend, "name"):
            _report_load_failure(
                spec, display,
                RuntimeError(f"模块 {spec.module} 缺模块级 BACKEND 实例"),
            )
            continue
        register_backend(backend.name, backend)
        loaded.append(backend.name)
    return loaded


def _load_external_spec(spec: BackendSpec, display: str,
                        envs_dir: Optional[str]) -> None:
    # 延迟导入：external 依赖较重，且避免 import 环
    from ..external import ExternalProcessBackend

    register_backend(
        display,
        ExternalProcessBackend(
            name=display, env_dir=spec.env, module=spec.module, envs_dir=envs_dir
        ),
    )


def _report_load_failure(spec: BackendSpec, display: str, exc: Exception) -> None:
    stream = sys.stderr if not spec.optional else sys.stdout
    level = "警告" if not spec.optional else "加载"
    print(
        f"[spikevis-server] 后端 {display} {level}失败（{spec.module}）: "
        f"{type(exc).__name__}: {exc}",
        file=stream,
        flush=True,
    )


# 兼容别名：旧调用方（conftest / __main__ / 文档）沿用旧名
load_default_backends = load_backends
