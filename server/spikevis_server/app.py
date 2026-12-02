"""兼容 shim：应用装配已拆到 http.py（路由/鉴权）+ service.py（纯逻辑）。

本模块保留旧的 import 路径（``from spikevis_server.app import ServerState,
create_app``），既有调用方（conftest、dump_node_support、文档示例）不用改；
新代码请直接 import spikevis_server.http。
"""

from __future__ import annotations

from .http import (  # noqa: F401  （再导出：兼容旧 import 路径）
    ServerState,
    create_app,
)

__all__ = ["ServerState", "create_app"]
