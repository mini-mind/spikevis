"""后端统一契约（唯一权威定义处）。

所有后端——不管用哪种方式接入（官方整图导入 / 本仓库自写映射 / 独立环境
子进程 / 占位）——都实现同一个 ``Backend`` 接口、带同一份 ``BackendMeta``
能力元数据；应用层（http.py / service.py）只依赖本模块与 backends/registry.py，
不 import 任何具体后端模块。

接口（与冻结契约一致）：
- ``available() -> (bool, reason|None)``：能力表用，缺依赖不许抛异常；
- ``version() -> str|None``：依赖框架的版本号，拿不到返回 None；
- ``check(graph) -> CheckResult``：真试用该后端导入，返回逐节点支持情况；
- ``run(graph, data, dt, probes, device) -> records``：真跑仿真，返回每个
  探针节点的记录（另带 deadline / custom_sources / info 三个执行期参数，
  见 ``Backend.run`` 文档）。

外部扩展方式（Python 侧，运行时插件）：
    from spikevis_server.contracts import Backend, BackendMeta
    from spikevis_server.backends.registry import (
        register_backend, register_node_mapping, register_spec, BackendSpec,
    )
    register_backend("my-backend", MyBackend())          # 注册一个后端实例
    register_spec(BackendSpec(module="my_pkg.backends.x"))  # 追加一条加载清单
    register_node_mapping("norse", nir.Scale, factory)   # 覆盖某后端的节点映射
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import nir
import numpy as np

# ---------------------------------------------------------------- 枚举常量
# kind：这个后端"是什么"
KIND_REFERENCE = "reference"      # 自带参照实现（跨后端对比的基准）
KIND_FRAMEWORK = "framework"      # 对接某个脉冲网络框架
KIND_HARDWARE = "hardware"        # 对接真实硬件（或其仿真器）
KIND_UNAVAILABLE = "unavailable"  # 已知但没有可用接入（占位/未加载）
KINDS = (KIND_REFERENCE, KIND_FRAMEWORK, KIND_HARDWARE, KIND_UNAVAILABLE)

# integration：这个后端"怎么接进来的"
INTEGRATION_OFFICIAL = "official"      # 上游有官方 NIR 入口
INTEGRATION_MAPPED = "mapped"          # 本仓库自写映射
INTEGRATION_EXTERNAL = "external"      # 经独立环境子进程
INTEGRATION_PLACEHOLDER = "placeholder"  # 占位：只列条目说明原因
INTEGRATIONS = (
    INTEGRATION_OFFICIAL,
    INTEGRATION_MAPPED,
    INTEGRATION_EXTERNAL,
    INTEGRATION_PLACEHOLDER,
)

# discretization：这个框架"怎么把连续方程离散到 dt 上"（界面统一展示用）
DISCRET_EXACT = "exact"                  # 精确指数解 exp(-dt/tau)
DISCRET_EULER = "euler"                  # 显式欧拉（1 - dt/tau）
DISCRET_EVENT = "event"                  # 事件驱动（无固定步长）
DISCRET_FIXED_POINT = "fixed-point"      # 硬件定点（权重量化等）
DISCRET_SUBTHRESHOLD_RATE = "subthreshold-rate"  # 阈下速率编码
DISCRET_NONE = "none"                    # 不适用（占位/不可用）
DISCRETIZATIONS = (
    DISCRET_EXACT,
    DISCRET_EULER,
    DISCRET_EVENT,
    DISCRET_FIXED_POINT,
    DISCRET_SUBTHRESHOLD_RATE,
    DISCRET_NONE,
)


# ---------------------------------------------------------------- 能力元数据

@dataclass(frozen=True)
class BackendMeta:
    """后端能力元数据：capabilities 接口逐字段输出，界面统一展示。"""

    name: str
    kind: str                          # KINDS 之一
    integration: str                   # INTEGRATIONS 之一
    discretization: str = DISCRET_NONE  # DISCRETIZATIONS 之一
    supports_custom: bool = False       # 是否支持 HTTP custom 节点模块
    notes: str = ""                     # 人类可读的差异/限制说明
    note_code: str = ""                 # 机器可读说明键（前端 i18n 用）
    note_params: Dict[str, Any] = field(default_factory=dict)  # 说明模板参数（原生类型）
    optional_env: Optional[str] = None  # 独立环境目录名（仅 external 接入）

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"BackendMeta.kind 非法: {self.kind!r}（允许: {KINDS}）")
        if self.integration not in INTEGRATIONS:
            raise ValueError(
                f"BackendMeta.integration 非法: {self.integration!r}"
                f"（允许: {INTEGRATIONS}）"
            )
        if self.discretization not in DISCRETIZATIONS:
            raise ValueError(
                f"BackendMeta.discretization 非法: {self.discretization!r}"
                f"（允许: {DISCRETIZATIONS}）"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "integration": self.integration,
            "discretization": self.discretization,
            "supports_custom": self.supports_custom,
            "notes": self.notes,
            "note_code": self.note_code,
            "note_params": dict(self.note_params),
            "optional_env": self.optional_env,
        }


@dataclass(frozen=True)
class BackendSpec:
    """注册表里的一条后端加载清单（见 backends/registry.py 的 SPECS）。

    - module：后端模块全名；模块里约定有模块级 ``BACKEND`` 实例与 ``META``；
    - env：独立环境目录名（None = 主环境直接 import；非 None = 经
      ExternalProcessBackend 在 server/envs/<env>/.venv 的子进程里执行）；
    - optional：True = 缺依赖加载失败是正常情况（静默跳过）；
      False = 失败要在日志里响亮提示；
    - order：加载与展示顺序（升序）；None 时按清单书写顺序排在后面；
    - name：对外后端名；None = 取模块名最后一段（模块里 BACKEND.name 不一致
      时以 BACKEND.name 为准，此处显式给出用于加载前排序与展示清单）。
    """

    module: str
    env: Optional[str] = None
    optional: bool = True
    order: Optional[int] = None
    name: Optional[str] = None

    def display_name(self) -> str:
        """加载前能知道的对外名（显式 name 优先，否则模块尾段）。"""
        if self.name:
            return self.name
        return self.module.rsplit(".", 1)[-1]

    def sort_key(self, fallback: int) -> int:
        return self.order if self.order is not None else fallback


# ---------------------------------------------------------------- check 结果

@dataclass
class UnsupportedNode:
    """check 结果里单个不支持节点的描述。"""

    node: str
    type: str
    reason: str
    reason_code: Optional[str] = None
    reason_params: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"node": self.node, "type": self.type, "reason": self.reason}
        if self.reason_code is not None:
            d["reason_code"] = self.reason_code
        if self.reason_params:
            d["reason_params"] = dict(self.reason_params)
        return d


@dataclass
class CheckResult:
    """check 接口的返回：哪些节点支持、哪些不支持、整图导入是否成功。"""

    ok: bool
    supported: List[str] = field(default_factory=list)
    unsupported: List[UnsupportedNode] = field(default_factory=list)
    error: Optional[str] = None
    error_code: Optional[str] = None
    error_params: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)
    note_codes: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "ok": self.ok,
            "supported": list(self.supported),
            "unsupported": [u.to_dict() for u in self.unsupported],
            "error": self.error,
        }
        if self.error_code is not None:
            d["error_code"] = self.error_code
        if self.error_params:
            d["error_params"] = dict(self.error_params)
        if self.notes:
            d["notes"] = list(self.notes)
        if self.note_codes:
            d["note_codes"] = [dict(nc) for nc in self.note_codes]
        return d


# ---------------------------------------------------------------- 后端契约

class Backend:
    """后端适配契约。name 为对外固定的后端名；meta 为能力元数据。

    本类刻意不做成 ABC：占位后端与测试假后端可以只实现需要的部分
    （未实现的方法调用时才报 NotImplementedError）。
    """

    name: str = "abstract"
    # 能力元数据：正式后端必须提供（模块级 META 与 BACKEND.meta 同一份）；
    # None = 未提供（capabilities 合成一条 kind=unavailable 的占位）。
    meta: Optional[BackendMeta] = None

    @property
    def supports_custom(self) -> bool:
        """是否支持 HTTP custom 节点模块（torch 系为 True）。

        从 meta 读；没给 meta 的第三方后端恒为 False。
        （子类若把它覆盖成普通类属性，以子类为准——向后兼容。）
        """
        if self.meta is not None:
            return bool(self.meta.supports_custom)
        return False

    def available(self) -> Tuple[bool, Optional[str]]:
        """返回 (能否使用, 失败原因)。缺依赖时不许抛异常。"""
        raise NotImplementedError

    def version(self) -> Optional[str]:
        """依赖框架的版本号；拿不到返回 None。"""
        return None

    def check(self, graph: nir.NIRGraph) -> CheckResult:
        """真试用该后端导入整张图；失败时逐节点判定原因。"""
        raise NotImplementedError

    def run(
        self,
        graph: nir.NIRGraph,
        data: Dict[str, np.ndarray],
        dt: float,
        probes: List[str],
        device: str = "cpu",
        deadline: Optional[float] = None,
        custom_sources: Optional[Dict[str, str]] = None,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """跑 steps 步仿真。

        data：{Input 节点名: (1, T, N) float32}；返回
        {节点名: {"output": (1,T,N) float32, "v": 可选, "spikes": 可选}}。
        执行期参数：deadline（monotonic 软截止）、custom_sources（HTTP 自定义
        节点源码，仅 torch 系接受）、info（可选出参，回填 notes）。
        """
        raise NotImplementedError


def meta_of(backend: Backend) -> BackendMeta:
    """取后端的 META；没提供的合成一条 unavailable 占位（不猜、不炸）。"""
    meta = getattr(backend, "meta", None)
    if meta is not None:
        return meta
    return BackendMeta(
        name=getattr(backend, "name", "?"),
        kind=KIND_UNAVAILABLE,
        integration=INTEGRATION_PLACEHOLDER,
        discretization=DISCRET_NONE,
        notes="该后端未提供能力元数据（META）",
        note_code="backend.metaMissing",
    )


# 供 registry 转发的工厂类型注解（节点映射：nir 节点类 -> factory(node, dt)）
NodeMappingFactory = Callable[[Any, float], Any]
