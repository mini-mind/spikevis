#!/usr/bin/env python3
"""各后端支持情况总表（单一数据源）：逐后端 × 逐节点类型 check() 实测。

对 16 种 NIR 节点类型各构造一张最小合法图（Input -> 节点 -> Output，参数取
常规值；Delay 按通道给延迟、卷积用小核），逐后端调 BACKEND.check()（真试用
该后端的导入路径），把结果落成 src/core/nir/backendMatrix.json——前端文档
弹窗的总表与 README 的 Markdown 总表都从这里出，别处不再手抄。

格子取值：
- "yes"：节点在 check 结果的 supported 里且整图导入 ok；
- "cond"：类型可支持但带条件——两种情况：整图导入因结构约束失败但该节点
  本身被判支持（如 SpiNNaker2 要求图以"神经元 -> Output"结尾）；或该节点
  因参数/形状原因被判不支持（reason_code 不是"类型不支持"类）；
- "no"：类型不被支持（reason_code 属于类型拒绝类），或后端未安装/占位，
  或 check 抛异常（异常摘要写进行级 notes）。

用法（server 环境）：
    cd server && uv run python scripts/dump_backend_matrix.py            # 写 JSON
    cd server && uv run python scripts/dump_backend_matrix.py --markdown           # 中文 Markdown
    cd server && uv run python scripts/dump_backend_matrix.py --markdown --lang en # 英文 Markdown

纪律：全 CPU（torch/jax 在导入前置 CUDA_VISIBLE_DEVICES/JAX_PLATFORMS）；
brainpy / spinnaker2 经 server/envs/*/.venv 子进程执行，envs 目录只读。
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import sys

# 全 CPU 纪律：必须在导入 torch / jax / 各框架之前设置
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

REPO_ROOT = os.path.dirname(SERVER_DIR)
JSON_PATH = os.path.join(REPO_ROOT, "src", "core", "nir", "backendMatrix.json")

import numpy as np  # noqa: E402
import nir  # noqa: E402

from spikevis_server.backends.registry import SPECS, get_backend, load_backends  # noqa: E402
from spikevis_server.contracts import meta_of  # noqa: E402

# ---------------------------------------------------------------- 常量

# 参考引擎支持的 16 种节点类型（矩阵列序，即 JSON nodes 的键序）
NODE_TYPES = [
    "LIF", "LI", "IF", "I", "CubaLIF", "CubaLI",
    "Linear", "Affine", "Conv1d", "Conv2d", "AvgPool2d", "SumPool2d",
    "Flatten", "Scale", "Threshold", "Delay",
]

DT = 1e-3  # 实测步长（秒）；Delay 的延迟量按它折算成步数

# 类型拒绝类的 reason_code：出现即判 "no"（类型不被支持），不判 "cond"
TYPE_REJECT_CODES = {
    "unsupported.typeNotImplemented",       # mapped 后端类型表没有该类型
    "unsupported.typeNotSupported",         # torch 系神经元类型不在适配表
    "unsupported.cannotConvert",            # torch 系类型在表里但转换器返回空
    "unsupported.spyxTypeNotSupported",     # spyx 适配类型表没有该类型
    "unsupported.jaxsnnTypeNotSupported",   # jaxsnn 官方 from_nir 只认三类
    "unsupported.spinnaker2TypeNotSupported",  # spinnaker2 官方映射未实现
    "unsupported.spinnaker2Conv1d",         # spinnaker2 官方会静默丢弃 Conv1d 边
    "unsupported.lavaNoNir",                # lava 占位：无官方 NIR 入口
    "unsupported.lavaDlArchived",           # lava-dl 占位：上游已归档
}

# 占位后端：行级 installed=false、nodes 全 "no"（与 check 结果无关，写死）
PLACEHOLDER_BACKENDS = {"lava", "lava-dl"}

# 展示名（框架名语言中立，两种 README 与文档弹窗共用）
LABELS = {
    "reference": "Reference",
    "norse": "Norse",
    "snntorch": "snnTorch",
    "sinabs": "Sinabs",
    "spikingjelly": "SpikingJelly",
    "lava-dl": "Lava-DL",
    "lava": "Lava",
    "brian2": "Brian2",
    "rockpool": "Rockpool",
    "nengo": "Nengo",
    "spyx": "Spyx",
    "brainpy": "BrainPy",
    "spinnaker2": "SpiNNaker2",
    "jaxsnn": "jaxsnn",
}


# ---------------------------------------------------------------- 最小图

def _f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def _build_node(node_type: str) -> nir.NIRNode:
    """按常规值构造单个计算节点（参数与 test/sim/gen_sim_models.py 同口径）。"""
    # 单通道形状 (1,)（NIR 标量参数会推成 0 维类型，与 Input 的形状对不上）
    if node_type == "LIF":
        return nir.LIF(tau=_f32([0.02]), r=_f32([1.0]), v_leak=_f32([0.0]),
                       v_threshold=_f32([1.0]), v_reset=_f32([0.0]))
    if node_type == "LI":
        return nir.LI(tau=_f32([0.02]), r=_f32([1.0]), v_leak=_f32([0.0]))
    if node_type == "IF":
        return nir.IF(r=_f32([1.0]), v_threshold=_f32([1.0]), v_reset=_f32([0.0]))
    if node_type == "I":
        return nir.I(r=_f32([1.0]))
    if node_type == "CubaLIF":
        return nir.CubaLIF(tau_syn=_f32([0.01]), tau_mem=_f32([0.03]), r=_f32([1.0]),
                           w_in=_f32([1.0]), v_leak=_f32([0.0]),
                           v_threshold=_f32([1.0]), v_reset=_f32([0.0]))
    if node_type == "CubaLI":
        return nir.CubaLI(tau_syn=_f32([0.01]), tau_mem=_f32([0.03]), r=_f32([1.0]),
                          w_in=_f32([1.0]), v_leak=_f32([0.0]))
    if node_type == "Linear":
        return nir.Linear(weight=_f32([[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6]]))
    if node_type == "Affine":
        return nir.Affine(weight=_f32([[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6]]),
                          bias=_f32([0.05, -0.05]))
    if node_type == "Conv1d":
        # 小核：2 出通道 x 1 入通道 x 宽 3
        return nir.Conv1d(input_shape=5, weight=_f32([[[0.1, 0.2, 0.3]], [[-0.2, 0.1, 0.0]]]),
                          stride=1, padding="valid", dilation=1, groups=1,
                          bias=_f32([0.05, 0.05]))
    if node_type == "Conv2d":
        w = _f32(np.linspace(-0.15, 0.15, num=2 * 2 * 3 * 3).reshape(2, 2, 3, 3))
        return nir.Conv2d(input_shape=(4, 4), weight=w, stride=1, padding="valid",
                          dilation=1, groups=1, bias=_f32([0.05, 0.05]))
    if node_type == "AvgPool2d":
        return nir.AvgPool2d(kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
                             padding=np.array([0, 0]))
    if node_type == "SumPool2d":
        return nir.SumPool2d(kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
                             padding=np.array([0, 0]))
    if node_type == "Flatten":
        return nir.Flatten(input_type=np.array([2, 3]), start_dim=0, end_dim=-1)
    if node_type == "Scale":
        return nir.Scale(scale=_f32([1.5, 0.5]))
    if node_type == "Threshold":
        return nir.Threshold(threshold=_f32([0.5, 0.5]))
    if node_type == "Delay":
        return nir.Delay(delay=_f32([0.001, 0.002]))  # 按通道：1 步 / 2 步
    raise ValueError(f"未知节点类型 {node_type}")


# 各节点类型的输入特征形状（Output 形状由 infer_types 推）
_INPUT_SHAPES = {
    "LIF": (1,), "LI": (1,), "IF": (1,), "I": (1,),
    "CubaLIF": (1,), "CubaLI": (1,),
    "Linear": (3,), "Affine": (3,),
    "Conv1d": (1, 5), "Conv2d": (2, 4, 4),
    "AvgPool2d": (1, 4, 4), "SumPool2d": (1, 4, 4),
    "Flatten": (2, 3), "Scale": (2,), "Threshold": (2,), "Delay": (2,),
}


def _roundtrip(graph: nir.NIRGraph) -> nir.NIRGraph:
    """经 .nir 序列化往返（与服务 HTTP 边界同表示：类型已具化）。"""
    buf = io.BytesIO()
    nir.write(buf, graph)
    buf.seek(0)
    return nir.read(buf)


def build_graphs() -> dict:
    """节点类型 -> 最小合法 NIR 图（Input -> 节点 -> Output）。"""
    graphs = {}
    for node_type in NODE_TYPES:
        node = _build_node(node_type)
        nodes = {
            "in": nir.Input(input_type=np.array(_INPUT_SHAPES[node_type])),
            "n": node,
            "out": nir.Output(output_type=None),
        }
        graph = nir.NIRGraph(nodes=nodes, edges=[("in", "n"), ("n", "out")])
        graph.infer_types()
        graphs[node_type] = _roundtrip(graph)
    return graphs


# ---------------------------------------------------------------- 实测

def _classify(result) -> tuple:
    """CheckResult -> (格子取值, 条件说明)。node 已知在图里是唯一计算节点。"""
    if result is None:
        return "no", ""
    # 整图导入 ok 且节点在 supported 里：无条件支持
    if result.ok and result.supported:
        return "yes", ""
    # ok=False 但没有逐节点 unsupported（结构约束导致整图导入失败，节点类型本身支持）
    if not result.unsupported:
        if result.supported:
            return "cond", result.error or "整图导入失败（图结构约束），节点类型本身支持"
        return "no", result.error or "整图导入失败"
    uns = result.unsupported[0]
    if uns.reason_code in TYPE_REJECT_CODES:
        return "no", ""
    # 参数/形状级拒绝：类型可支持但带条件
    return "cond", uns.reason


def _check_backend(backend, graphs: dict) -> tuple:
    """逐节点类型调 check()，返回 (nodes, nodeNotes, error)。

    error 非 None 表示 check 抛了异常（摘要进这里，行级 notes 拼接）。
    """
    nodes = {}
    node_notes = {}
    errors = []
    for node_type, graph in graphs.items():
        try:
            result = backend.check(graph)
        except Exception as exc:  # check 抛异常：该格记 no，摘要收进行级 notes
            summary = f"{node_type}: {type(exc).__name__}: {exc}"
            errors.append(summary if len(summary) <= 160 else summary[:157] + "...")
            nodes[node_type] = "no"
            continue
        cell, note = _classify(result)
        nodes[node_type] = cell
        if cell == "cond" and note:
            node_notes[node_type] = note
    error = "; ".join(errors) if errors else None
    return nodes, node_notes, error


def build_matrix() -> dict:
    """加载全部后端并实测，返回矩阵 dict（可 JSON 序列化的纯原生类型）。"""
    load_backends(None)
    graphs = build_graphs()
    rows = []
    for spec in SPECS:
        name = spec.display_name()
        backend = get_backend(name)
        # 先探可用（external 后端在 available() 里完成握手，META 才是子进程
        # 回传的正式版），再取 meta_of
        ok, err = (backend.available() if backend is not None else (False, "后端未注册"))
        meta = meta_of(backend) if backend is not None else None
        row = {
            "name": name,
            "label": LABELS.get(name, name),
            "integration": meta.integration if meta else "placeholder",
            "discretization": meta.discretization if meta else "none",
            "installed": False,
            "version": None,
            "noteCode": (meta.note_code if meta else "") or "",
            "notes": (meta.notes if meta else "") or "",
            "nodes": {t: "no" for t in NODE_TYPES},
            "nodeNotes": {},
        }
        if backend is None:
            row["notes"] = (row["notes"] + " " if row["notes"] else "") + \
                "本次加载失败（缺依赖），未实测。"
            rows.append(row)
            continue
        row["installed"] = bool(ok)
        if ok:
            try:
                row["version"] = backend.version()
            except Exception:
                row["version"] = None
        if name in PLACEHOLDER_BACKENDS:
            # 占位后端：无 run 入口，格子写死全 no（行级 notes 用 META 自带的
            # 说明即可，不再拼可用性探测的原始报错——README 总表读这份 notes）
            rows.append(row)
            continue
        if not ok:
            row["notes"] = (row["notes"] + " " if row["notes"] else "") + \
                f"本机不可用（{err}），未实测。"
            rows.append(row)
            continue
        nodes, node_notes, error = _check_backend(backend, graphs)
        row["nodes"] = nodes
        row["nodeNotes"] = node_notes
        if error:
            row["notes"] = (row["notes"] + " " if row["notes"] else "") + \
                f"部分节点 check 异常：{error}"
        rows.append(row)
    return {
        "generator": "server/scripts/dump_backend_matrix.py",
        "generatedAt": datetime.date.today().isoformat(),
        "dt": DT,
        "nodeTypes": list(NODE_TYPES),
        "backends": rows,
    }


# ---------------------------------------------------------------- Markdown

_INT_LABELS = {
    "zh": {"official": "官方接入", "mapped": "自写映射", "external": "独立环境",
           "placeholder": "占位"},
    "en": {"official": "official", "mapped": "mapped", "external": "external env",
           "placeholder": "placeholder"},
}
_DISC_LABELS = {
    "zh": {"exact": "精确指数解", "euler": "显式欧拉", "event": "事件驱动",
           "fixed-point": "硬件定点", "subthreshold-rate": "阈下速率", "none": "—"},
    "en": {"exact": "exact exp", "euler": "explicit Euler", "event": "event-driven",
           "fixed-point": "fixed-point", "subthreshold-rate": "subthreshold rate",
           "none": "—"},
}
_COL_HEADERS = {
    "zh": ["后端", "接入", "离散", "限制说明"],
    "en": ["Backend", "Integration", "Discretization", "Limitations"],
}
_CELL_MARKS = {"yes": "Y", "cond": "Y*", "no": "–"}
_LEGEND = {
    "zh": "Y = 支持，Y* = 支持但带条件，– = 不支持。数据由 "
          "server/scripts/dump_backend_matrix.py 对每种节点类型构造最小图、"
          "逐后端调 check() 实测生成。",
    "en": "Y = supported, Y* = supported with conditions, – = not supported. "
          "Generated by server/scripts/dump_backend_matrix.py: a minimal graph "
          "per node type is checked against every backend via check().",
}
# 限制说明的英文版（对应各后端 META.notes / serverNote 的英文要点；中文直接用 notes）
_NOTES_EN = {
    "reference": "Pure-numpy reference implementation, frozen semantics.",
    "norse": "Norse neuron cells (LIFBoxCell / IAFCell / LIBoxCell) aligned to NIR semantics at the requested dt; explicit Euler.",
    "snntorch": "snnTorch Leaky / Synaptic aligned to NIR semantics at the requested dt; explicit Euler; requires dt <= tau.",
    "sinabs": "sinabs LIF / IAF / ExpLeak aligned to NIR semantics (tau in steps, single-spike hard reset); exact exponential solution.",
    "spikingjelly": "SpikingJelly LIFNode / IFNode / CUBALIFNode aligned to NIR semantics; explicit Euler (decay = 1 - dt/tau); taus, threshold and reset must be uniform and tau > dt.",
    "lava-dl": "Placeholder: upstream archived, no stable official NIR entry point.",
    "lava": "Placeholder: lava-nc has no official NIR import entry.",
    "brian2": "Mapped by the local service: neurons integrated by Brian2's own Euler solver (differs from the exact solution); stateless nodes routed through numpy.",
    "rockpool": "Rockpool LIFNeuronTorch / LIFTorch / LinearTorch aligned to NIR semantics; exact exponential solution; supports Linear / Affine / LIF / CubaLIF only.",
    "nengo": "Custom adapter (no official NIR entry): neurons via a Nengo NeuronType with the exact exponential solution; closest to the reference.",
    "spyx": "spyx.nn LIF / IF / LI / CuBaLIF (jax/haiku) aligned to NIR semantics; explicit Euler; single-input linear chains only.",
    "brainpy": "Mapped by the local service: neurons integrated by BrainPy's own fixed Euler solver (O(dt) deviation from the exact solution); runs in a separate-environment subprocess.",
    "spinnaker2": "SpiNNaker2 chip semantics (fixed-point weights, pulse-only input, exponential integration); restricted graph shapes; runs in a separate-environment subprocess.",
    "jaxsnn": "Event-driven (exact solution between events); homogeneous Input/Linear/CubaLIF graphs only (r=1, w_in=1, tau_mem/tau_syn in {1,2}); pulse-only input.",
}


def to_markdown(matrix: dict, lang: str = "zh") -> str:
    """矩阵 -> Markdown 总表（README 用；列头按语言翻译）。"""
    headers = _COL_HEADERS[lang]
    marks = _CELL_MARKS
    short = {  # 列头短名
        "LIF": "LIF", "LI": "LI", "IF": "IF", "I": "I",
        "CubaLIF": "CubaLIF", "CubaLI": "CubaLI",
        "Linear": "Lin", "Affine": "Aff", "Conv1d": "C1d", "Conv2d": "C2d",
        "AvgPool2d": "AvgP", "SumPool2d": "SumP", "Flatten": "Flat",
        "Scale": "Scale", "Threshold": "Thr", "Delay": "Dly",
    }
    lines = []
    lines.append("| " + " | ".join(headers[:3] + [short[t] for t in matrix["nodeTypes"]]
                                  + [headers[3]]) + " |")
    lines.append("|" + "---|" * (3 + len(matrix["nodeTypes"]) + 1))
    for row in matrix["backends"]:
        integ = _INT_LABELS[lang].get(row["integration"], row["integration"])
        disc = _DISC_LABELS[lang].get(row["discretization"], row["discretization"])
        note = _NOTES_EN.get(row["name"], "") if lang == "en" else row["notes"]
        if not row["installed"]:
            tag = "（未安装）" if lang == "zh" else " (not installed)"
            note = note + tag
        cells = [marks.get(row["nodes"].get(t, "no"), "–") for t in matrix["nodeTypes"]]
        lines.append("| " + " | ".join([row["label"], integ, disc] + cells + [note]) + " |")
    lines.append("")
    lines.append(_LEGEND[lang])
    return "\n".join(lines)


# ---------------------------------------------------------------- 入口

def main() -> int:
    parser = argparse.ArgumentParser(description="后端支持情况总表（check 实测）")
    parser.add_argument("--markdown", action="store_true", help="打印 Markdown 总表")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh",
                        help="Markdown 语言（列头与说明翻译）")
    parser.add_argument("--out", default=JSON_PATH, help="JSON 输出路径")
    args = parser.parse_args()

    matrix = build_matrix()
    if args.markdown:
        print(to_markdown(matrix, args.lang))
        return 0
    text = json.dumps(matrix, ensure_ascii=False, indent=2)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"wrote {args.out} ({len(matrix['backends'])} backends x "
          f"{len(matrix['nodeTypes'])} node types)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
