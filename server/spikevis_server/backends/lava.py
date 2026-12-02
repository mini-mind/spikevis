"""lava 后端占位（lava-nc==0.10.0：无 NIR 导入入口，如实拒绝、不写映射）。

探针记录（2026-12-01，本机 server/.venv 实测）：
- ``import lava`` 成功，lava-nc 0.10.0；包是 namespace 布局，顶层只有
  proc / utils / networks / magma / frameworks；
- 对整包（含全部子目录的 .py）做大小写不敏感的 "nir" 搜索：**0 处引用**；
- ``import lava.lib`` → ModuleNotFoundError（lava.lib 这个命名空间属于
  另一个包 lava-dl，本服务装的不是 lava-dl；lava-dl 已归档，见 lava_dl.py）；
- 结论：lava-nc 0.10.0 没有任何官方 NIR 导入入口，"整图官方导入优先"无从
  做起；按 leader 裁定不为它写半成品映射后端，只保留能力表条目并说明原因。

占位后端也是一个普通模块（META.integration='placeholder'）：提供 BACKEND /
META，走统一的 Backend 契约。若将来 lava-nc（或重启维护的 lava-dl）提供
NIR 入口，把本占位换成真正的适配器、或在 register_node_mapping("lava", ...)
里注册节点映射即可。
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import nir

from ..contracts import (
    DISCRET_NONE,
    INTEGRATION_PLACEHOLDER,
    KIND_UNAVAILABLE,
    Backend,
    BackendMeta,
    CheckResult,
    UnsupportedNode,
)

META = BackendMeta(
    name="lava",
    kind=KIND_UNAVAILABLE,
    integration=INTEGRATION_PLACEHOLDER,
    discretization=DISCRET_NONE,
    notes=(
        "lava-nc 0.10.0 无官方 NIR 导入入口（整包无 nir 引用，lava.lib 不存在——"
        "那是已归档的 lava-dl 的命名空间），按约定不写映射后端，只列条目说明原因。"
    ),
    note_code="backend.lava.placeholder",
)


def _nir_entry_probe() -> Optional[str]:
    """探测 lava-nc 是否有可导入的 NIR 入口。返回失败原因，None = 有入口。"""
    try:
        import lava  # noqa: F401
    except Exception as exc:
        # 未装（本仓库已不再把 lava-nc 列为依赖：它无 NIR 入口且把 numpy 钉在旧版）
        return f"lava-nc 未安装（它没有官方 NIR 导入入口，本仓库不默认安装）: {type(exc).__name__}: {exc}"
    try:
        import importlib

        importlib.import_module("lava.lib")
    except Exception as exc:
        return (
            f"lava-nc 已安装但无 NIR 导入入口（包内无 nir 引用、lava.lib 命名空间"
            f"不存在——那是 lava-dl 的；实测 {type(exc).__name__}），"
            "没有官方入口可对接，不提供 run"
        )
    return None  # 将来 lava.lib.dl.nir 之类出现时在此接入


class LavaBackend(Backend):
    name = "lava"
    meta = META
    notes = META.notes

    def available(self) -> Tuple[bool, Optional[str]]:
        reason = _nir_entry_probe()
        if reason is not None:
            return False, reason
        return True, None

    def version(self) -> Optional[str]:
        try:
            import importlib.metadata as im

            return im.version("lava-nc")
        except Exception:
            return None

    def check(self, graph: nir.NIRGraph) -> CheckResult:
        ok, err = self.available()
        if ok:
            # 将来真有入口时这里换成整图导入；当前占位不可能走到
            return CheckResult(ok=False, error="lava 后端未实现 NIR 导入", error_code="check.lavaNoNir")
        unsupported = [
            UnsupportedNode(
                name,
                type(node).__name__,
                err or "lava-nc 无官方 NIR 导入入口，无法转换",
                reason_code="unsupported.lavaNoNir",
            )
            for name, node in graph.nodes.items()
            if not isinstance(node, (nir.Input, nir.Output))
        ]
        return CheckResult(
            ok=False,
            supported=[],
            unsupported=unsupported,
            error=err,
            error_code="check.lavaNoNir",
        )

    def run(
        self,
        graph: nir.NIRGraph,
        data: dict,
        dt: float,
        probes: List[str],
        device: str = "cpu",
        **kwargs: Any,
    ) -> dict:
        from ..errors import APIError

        ok, err = self.available()
        if not ok:
            raise APIError(400, "backend-unavailable", f"lava 不可用: {err}")
        raise APIError(
            400,
            "unsupported-backend",
            "lava-nc 无官方 NIR 导入入口，本服务不支持用 lava 跑图",
        )


# 模块级实例（registry 加载器按约定取 BACKEND / META）
BACKEND = LavaBackend()
