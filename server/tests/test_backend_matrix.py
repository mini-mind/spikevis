"""backendMatrix.json 守卫测试：矩阵重实测后与入库 JSON 逐字段比对。

单一数据源纪律：前端文档总表与 README 的 Markdown 表都读
src/core/nir/backendMatrix.json；本测试每次重新跑一遍
scripts/dump_backend_matrix.py 的实测（14 后端 × 16 节点类型，
brainpy / spinnaker2 经独立环境子进程），若后端支持情况变了而
JSON 没重新生成，这里必须红——防止总表悄悄过时。

判据（跑前写死）：
- 全字段深度相等（generatedAt 除外——它是生成日期，内容漂移由其余字段锁定）；
- 结构锚：14 行、16 列（节点类型）、reference 全 yes、两个占位后端
  （lava / lava-dl）installed=false 且全 no；
- 语义锚（阴性对照成对）：spyx / spinnaker2 的 Conv1d 必须 no（官方映射
  缺分支/静默丢边）、jaxsnn 的 LIF 必须 no（官方只认 Input/Linear/CubaLIF）、
  snntorch 的 CubaLIF 必须 yes（语义对齐后固定步长约束已不存在）。

环境不存在（envs/*/.venv 未装）时整文件 skip——矩阵内容会因环境而异，
比对只在"能复现实测"的机器上有意义。
"""

from __future__ import annotations

import json
import os
import sys

import pytest

_SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS_DIR = os.path.join(_SERVER_DIR, "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import dump_backend_matrix as dbm  # noqa: E402

ENV_PYTHONS = [
    os.path.join(_SERVER_DIR, "envs", "brainpy", ".venv", "bin", "python"),
    os.path.join(_SERVER_DIR, "envs", "spinnaker2", ".venv", "bin", "python"),
]


def _envs_ready() -> bool:
    return all(os.path.exists(p) for p in ENV_PYTHONS)


pytestmark = pytest.mark.skipif(
    not _envs_ready(), reason="独立环境未安装（envs/brainpy 或 envs/spinnaker2 缺失）"
)


def _committed() -> dict:
    with open(dbm.JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _first_diff(a, b, path="") -> str:
    """找第一个不一致字段，给出人话定位（失败信息可直接照着改 JSON）。"""
    if type(a) is not type(b):
        return f"{path}: 类型 {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                return f"{path}.{k}: 只在重实测结果里出现"
            if k not in b:
                return f"{path}.{k}: 入库 JSON 缺这个键（后端清单变了？）"
            sub = _first_diff(a[k], b[k], f"{path}.{k}")
            if sub:
                return sub
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: 长度 {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            sub = _first_diff(x, y, f"{path}[{i}]")
            if sub:
                return sub
        return ""
    if a != b:
        return f"{path}: 重实测 {a!r} != 入库 {b!r}"
    return ""


def test_matrix_rebuild_matches_committed():
    """重实测与入库 JSON 深度一致（generatedAt 除外）。"""
    fresh = dbm.build_matrix()
    committed = _committed()
    fresh.pop("generatedAt", None)
    committed.pop("generatedAt", None)
    diff = _first_diff(fresh, committed)
    assert not diff, (
        "backendMatrix.json 与重实测不一致（后端支持情况变了，请重新生成："
        f"cd server && uv run python scripts/dump_backend_matrix.py）→ {diff}"
    )


def test_matrix_structure_anchors():
    """结构锚：行/列数、reference 全支持、占位后端全 no（读入库 JSON）。"""
    m = _committed()
    assert len(m["backends"]) == 14
    assert m["nodeTypes"] == [
        "LIF", "LI", "IF", "I", "CubaLIF", "CubaLI",
        "Linear", "Affine", "Conv1d", "Conv2d", "AvgPool2d", "SumPool2d",
        "Flatten", "Scale", "Threshold", "Delay",
    ]
    by_name = {row["name"]: row for row in m["backends"]}
    assert set(by_name) == {
        "reference", "norse", "snntorch", "sinabs", "spikingjelly", "lava-dl",
        "lava", "brian2", "rockpool", "nengo", "spyx", "brainpy", "spinnaker2",
        "jaxsnn",
    }
    # 正锚：reference 全 yes
    ref = by_name["reference"]
    assert ref["installed"] is True
    assert set(ref["nodes"].values()) == {"yes"}
    # 占位后端：installed=false 且全 no
    for name in ("lava", "lava-dl"):
        row = by_name[name]
        assert row["installed"] is False, name
        assert set(row["nodes"].values()) == {"no"}, name


def test_matrix_semantic_anchors():
    """语义锚（阴性对照成对）：几格判读方向锁死，改错方向必须能红。"""
    m = _committed()
    by_name = {row["name"]: row for row in m["backends"]}
    # 阴性：官方映射不收的类型必须保持 no
    assert by_name["spyx"]["nodes"]["Conv1d"] == "no"
    assert by_name["spinnaker2"]["nodes"]["Conv1d"] == "no"
    assert by_name["jaxsnn"]["nodes"]["LIF"] == "no"
    # 正锚：语义对齐后 snntorch CubaLIF 不再带固定步长条件
    assert by_name["snntorch"]["nodes"]["CubaLIF"] == "yes"
    # 条件格必须带说明（cond 与 nodeNotes 成对）
    for row in m["backends"]:
        for node_type, cell in row["nodes"].items():
            if cell == "cond":
                assert node_type in row["nodeNotes"], (
                    f"{row['name']}.{node_type} 标 cond 但没有条件说明"
                )
