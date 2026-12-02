"""lava-dl 后端适配（可选；已归档，装了才出现为可用）。

lava-dl（Lava 的深度学习库）已停止维护，不在服务默认安装组里。本适配器：
- available() 探测 `lava.lib.dl` 是否可导入；导入不了就在 capabilities 里
  显示 installed:false，不报错；
- 即使装了 lava-dl，其官方包里也没有稳定的 NIR 导入入口（上游归档），
  所以 check/run 返回明确的"不支持"而不是猜一个映射。

占位后端也是一个普通模块（META.integration='placeholder'）：提供 BACKEND /
META，走统一的 Backend 契约。对外名是 "lava-dl"（registry 清单里的 spec
name 字段），模块文件名仍按 Python 惯例用下划线。若将来 lava-dl 恢复 NIR
支持，在 register_node_mapping("lava-dl", ...) 里注册节点映射即可接入本
服务的共享执行器。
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
    name="lava-dl",
    kind=KIND_UNAVAILABLE,
    integration=INTEGRATION_PLACEHOLDER,
    discretization=DISCRET_NONE,
    notes="lava-dl 已归档（上游停止维护），官方无稳定 NIR 导入入口；装了也只是列出。",
    note_code="backend.lavaDl.placeholder",
)


class LavaDlBackend(Backend):
    name = "lava-dl"
    meta = META
    notes = META.notes

    def available(self) -> Tuple[bool, Optional[str]]:
        try:
            import lava.lib.dl  # noqa: F401

            return True, None
        except Exception as exc:
            return False, f"lava-dl 未安装或不可导入: {type(exc).__name__}"

    def version(self) -> Optional[str]:
        try:
            import importlib.metadata as im

            return im.version("lava-dl")
        except Exception:
            return None

    def check(self, graph: nir.NIRGraph) -> CheckResult:
        ok, err = self.available()
        if not ok:
            return CheckResult(ok=False, error=err)
        # 装了 lava-dl 也没有官方 NIR 导入入口：如实拒绝，不猜映射
        unsupported = []
        for name, node in graph.nodes.items():
            if isinstance(node, (nir.Input, nir.Output)):
                continue
            unsupported.append(
                UnsupportedNode(
                    name,
                    type(node).__name__,
                    "lava-dl 已归档，无官方 NIR 导入入口，无法转换",
                    reason_code="unsupported.lavaDlArchived",
                )
            )
        return CheckResult(
            ok=False,
            supported=[],
            unsupported=unsupported,
            error="lava-dl 无官方 NIR 导入入口（上游已归档）",
            error_code="check.lavaDlArchived",
        )

    def run(
        self,
        graph: nir.NIRGraph,
        data: dict,
        dt: float,
        probes: List[str],
        device: str = "cpu",
        **kwargs,
    ) -> dict:
        ok, err = self.available()
        if not ok:
            from ..errors import APIError

            raise APIError(400, "backend-unavailable", f"lava-dl 不可用: {err}")
        from ..errors import APIError

        raise APIError(
            400,
            "unsupported-backend",
            "lava-dl 已归档，无官方 NIR 导入入口，本服务不支持用 lava-dl 跑图",
        )


# 模块级实例（registry 加载器按约定取 BACKEND / META）
BACKEND = LavaDlBackend()
