"""逐节点支持情况实测（leader 要的兼容性校正数据）。

对 sample.nir 与 test/output/sim/all_types_sim.nir，逐个后端调 /check
（真试用官方导入），把 supported / unsupported 逐节点落盘成表。
判据（跑前写死）：无——这是纯测量，不设断言。
输出：server/tests/output/node_support.md 与 node_support.json。
"""

import base64
import io
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import nir

from conftest import MemoryClient, TOKEN
from spikevis_server.auth import BearerAuth
from spikevis_server.backends.registry import SPECS, load_backends
from spikevis_server.http import ServerState, create_app

MODELS = {
    "sample": "/home/ravin/projects/spikevis/public/samples/sample.nir",
    "all_types_sim": "/home/ravin/projects/spikevis/test/output/sim/all_types_sim.nir",
}
# 后端清单从注册表读，不再写死（新后端往 SPECS 插一条自动进矩阵）
BACKENDS = [spec.display_name() for spec in SPECS]
OUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def graph_b64(graph) -> str:
    buf = io.BytesIO()
    nir.write(buf, graph)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    load_backends(None)
    client = MemoryClient(create_app(ServerState(BearerAuth(TOKEN), False)))
    results = {}
    lines = [
        "# 逐节点 /check 实测（兼容性校正数据）",
        "",
        "判据：无——纯测量。每个后端对每张图真试用官方导入（/check），",
        "unsupported 的 reason 是框架导入时的原始报错归类。",
        "",
    ]
    for model, path in MODELS.items():
        graph = nir.read(path)
        node_types = {
            k: type(v).__name__
            for k, v in graph.nodes.items()
            if not isinstance(v, (nir.Input, nir.Output, nir.NIRGraph))
        }
        results[model] = {"node_types": node_types, "backends": {}}
        lines += [f"## {model}（{len(node_types)} 个计算节点）", ""]
        header = "| 节点 | 类型 | " + " | ".join(BACKENDS) + " |"
        sep = "|---|---|" + "---|" * len(BACKENDS)
        lines += [header, sep]
        per_backend = {}
        for backend in BACKENDS:
            r = client.post(
                "/check", json_payload={"nir": graph_b64(graph), "backend": backend}
            )
            body = r.json()
            if r.status != 200:
                body = {"ok": False, "supported": [], "unsupported": [],
                        "error": body.get("error", {}).get("message", r.json())}
            per_backend[backend] = body
            results[model]["backends"][backend] = body
        for node, typ in node_types.items():
            cells = []
            for backend in BACKENDS:
                body = per_backend[backend]
                if node in body.get("supported", []):
                    cells.append("支持")
                    continue
                uns = [u for u in body.get("unsupported", []) if u["node"] == node]
                if uns:
                    reason = uns[0]["reason"]
                    short = reason if len(reason) <= 60 else reason[:57] + "..."
                    cells.append(f"不支持（{short}）")
                else:
                    cells.append("整图导入失败" if not body.get("ok") else "?")
            lines.append(f"| {node} | {typ} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append(f"{model} 整图导入结论：" + "; ".join(
            f"{b}: ok={per_backend[b]['ok']}"
            + (f", error={per_backend[b]['error']}" if per_backend[b].get("error") else "")
            for b in BACKENDS
        ))
        lines.append("")

    os.makedirs(OUT_DIR, exist_ok=True)
    text = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "node_support.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(OUT_DIR, "node_support.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(text)


if __name__ == "__main__":
    main()
