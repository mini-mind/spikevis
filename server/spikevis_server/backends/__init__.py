"""后端包：统一契约 + 注册表 + 各后端模块。

分层（重构后的插件架构，见 docs/dev/README.md）：
- ``spikevis_server.contracts``：Backend 接口、BackendMeta 能力元数据、
  CheckResult/UnsupportedNode——唯一权威定义处；
- ``spikevis_server.backends.registry``：SPECS 内置清单与
  register_backend / register_node_mapping / register_spec 插件入口——
  唯一清单处；
- 本包其余模块：一个个后端实现（official / mapped / external / placeholder
  四类接入，对外接口完全一致），每个模块提供模块级 ``BACKEND`` 与 ``META``。

本包命名空间保留旧 API 的再导出（Backend / CheckResult / register_backend /
load_default_backends 等），既有调用方（含第三方插件）不用改 import。
应用层（app 层与 dump_node_support）只依赖 contracts + registry，不 import
任何具体后端模块。

外部扩展方式（Python 侧）：
    from spikevis_server.contracts import Backend, BackendMeta
    from spikevis_server.backends.registry import register_backend, register_node_mapping
    register_backend("my-backend", MyBackend())          # 注册一个后端实例
    register_node_mapping("norse", nir.Scale, factory)   # 覆盖某后端的节点映射
"""

from __future__ import annotations

from ..contracts import (  # noqa: F401  （再导出：兼容旧 import 路径）
    KINDS,
    DISCRETIZATIONS,
    INTEGRATIONS,
    Backend,
    BackendMeta,
    BackendSpec,
    CheckResult,
    UnsupportedNode,
    meta_of,
)
from .registry import (  # noqa: F401  （再导出：兼容旧 import 路径）
    KNOWN_BACKENDS,
    SPECS,
    _NODE_MAPPINGS,
    backend_capabilities,
    get_backend,
    load_backends,
    load_default_backends,
    register_backend,
    register_node_mapping,
    register_spec,
    registered_backends,
    unregister_backend,
)
