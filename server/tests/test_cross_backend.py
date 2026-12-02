"""跨后端对比：同一模型、同一固定输入（种子 20261130 泊松脉冲），所有已安装
后端各跑一遍，打印并落盘各后端相对 reference 的最大逐步差与发放数差。

判据（跑前写死）：
- 每个可执行后端都产出有限值，输出形状与 reference 完全一致；
- sample.nir（T=200, dt=1e-3, 种子 20261130）按每个后端一行记录离散方式、
  最大逐步差（v 与 output）、发放数差、残留差异与原因，落盘到
  server/tests/output/cross_backend.md 与 server/tests/output/summary.json。
"""

from __future__ import annotations

import base64
import io
import json
import os

import nir
import numpy as np

from conftest import b64_f32, f32_b64, poisson_inputs


SEED = 20261130  # 冻结种子
STEPS = 200
DTS = (1e-3, 1e-4)  # 两档步长各跑一遍
RATES_HZ = np.array([200.0, 400.0, 800.0, 1600.0])  # 泊松率（按神经元循环取）

SAMPLE_NIR = "/home/ravin/projects/spikevis/public/samples/sample.nir"
CUBA_CONV_NIR = "/home/ravin/projects/spikevis/test/output/sim/cuba_conv.nir"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
OUTPUT_MD = os.path.join(OUTPUT_DIR, "cross_backend.md")

MODELS = [("sample", SAMPLE_NIR)]
if os.path.exists(CUBA_CONV_NIR):
    MODELS.append(("cuba_conv", CUBA_CONV_NIR))


def _graph_file_b64(graph) -> str:
    buf = io.BytesIO()
    nir.write(buf, graph)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _model_payload(graph: nir.NIRGraph, backend: str, dt: float, probes=None):
    inputs = {}
    for name, node in graph.inputs.items():
        shape = tuple(int(s) for s in np.asarray(node.input_type["input"]).reshape(-1))
        data = poisson_inputs(SEED, {name: shape}, STEPS, dt, RATES_HZ)
        inputs[name] = f32_b64(data[name])
    payload = {
        "nir": _graph_file_b64(graph),
        "backend": backend,
        "dt": dt,
        "steps": STEPS,
        "inputs": inputs,
    }
    if probes is not None:
        payload["probes"] = list(probes)
    return payload


def _residual_reason(entry: dict, status_ok: bool, max_v_diff: float, spk_diff: int, err_msg: str) -> str:
    disc = (entry.get("meta") or {}).get("discretization", "none")
    if not entry["installed"]:
        return entry.get("error") or "未安装"
    if not status_ok:
        return err_msg or "图或节点不受该后端支持"
    if disc == "exact":
        if max_v_diff <= 1e-5 and spk_diff == 0:
            return "同为精确指数解，仅 float32/float64 舍入差"
        return "精确指数解，存在轻微数值/触发边界差"
    if disc == "euler":
        return "显式欧拉 (1-dt/tau) vs 参照精确指数解 exp(-dt/tau) 的一阶离散差"
    return (entry.get("notes") or "")[:80]


def test_cross_backend_table(client):
    caps = client.get("/capabilities").json()["backends"]
    installed = ["reference"] + [
        c["name"] for c in caps if c["installed"] and c["name"] != "reference"
    ]
    assert len(installed) >= 1

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    lines = [
        "# 跨后端对比（语义对齐后；同模型、同输入：种子 20261130 泊松脉冲）",
        "",
        f"- steps={STEPS}, dt={list(DTS)} 两档，输入率={list(RATES_HZ)} Hz（按神经元循环）",
        "- 所有后端按请求 dt 与 NIR 语义对齐；允许的残留差异仅来自离散化方式（精确指数解 vs 显式欧拉）及框架不支持的图结构。",
        "",
    ]
    summary = {}
    for dt in DTS:
        for model_name, path in MODELS:
            graph = nir.read(path)
            probes = ["lif", "output"] if model_name == "sample" else None
            ref_payload = _model_payload(graph, "reference", dt, probes=probes)
            r = client.post("/run", json_payload=ref_payload)
            assert r.status == 200
            ref = r.json()["records"]
            ref_out = {
                name: b64_f32(rec["output"]).reshape(1, STEPS, -1)
                for name, rec in ref.items()
            }
            ref_v = b64_f32(ref["lif"]["v"]).reshape(1, STEPS, -1) if "lif" in ref and "v" in ref["lif"] else None
            ref_spk = int((ref_out["lif"] > 0.5).sum()) if "lif" in ref_out else int((ref_out["output"] > 0.5).sum())

            tag = f"{model_name} @ dt={dt}"
            lines += [f"## 模型 {tag}（{os.path.basename(path)}）", ""]
            lines += [
                "| 后端 | 状态 | 离散方式 | 最大逐步差 (output) | 最大逐步差 (v) | 发放数 / 差值 vs reference | 残留差异与原因 |",
                "|---|---|---|---|---|---|---|",
            ]
            lines.append(
                f"| reference | ok | exact | 0（基准） | 0（基准） | {ref_spk}（基准） | 精确指数解参照 |"
            )
            summary.setdefault(tag, {
                "reference": {
                    "discretization": "exact",
                    "max_out_diff": 0.0,
                    "max_v_diff": 0.0,
                    "spike_count": ref_spk,
                    "spike_count_diff": 0,
                }
            })
            for entry in caps:
                backend = entry["name"]
                if backend == "reference":
                    continue
                disc = (entry.get("meta") or {}).get("discretization", "none")
                if not entry["installed"]:
                    reason = _residual_reason(entry, False, 0.0, 0, "")
                    lines.append(f"| {backend} | 未安装 | {disc} | - | - | - | {reason} |")
                    summary[tag][backend] = {"status": "uninstalled", "discretization": disc, "reason": reason}
                    continue
                payload = _model_payload(graph, backend, dt, probes=probes)
                r = client.post("/run", json_payload=payload)
                if r.status != 200:
                    err = r.json().get("error", {})
                    code = err.get("code", "?")
                    msg = (err.get("message") or "").replace("\n", " ")[:100]
                    lines.append(
                        f"| {backend} | 不支持 ({code}) | {disc} | - | - | - | {msg} |"
                    )
                    summary[tag][backend] = {
                        "status": "unsupported",
                        "discretization": disc,
                        "error_code": code,
                        "reason": msg,
                    }
                    continue
                body = r.json()
                recs = body["records"]
                all_finite = True
                shapes_ok = True
                max_out_diff = 0.0
                for probe, rec in recs.items():
                    if probe not in ref_out or "output" not in rec:
                        continue
                    arr = b64_f32(rec["output"]).reshape(1, STEPS, -1)
                    if not np.all(np.isfinite(arr)):
                        all_finite = False
                    if arr.shape != ref_out[probe].shape:
                        shapes_ok = False
                        continue
                    max_out_diff = max(max_out_diff, float(np.abs(arr - ref_out[probe]).max()))
                assert all_finite, f"{backend} 输出含非有限值"
                assert shapes_ok, f"{backend} 输出形状与 reference 不一致"

                max_v_diff = 0.0
                v_str = "-"
                if ref_v is not None and "lif" in recs and "v" in recs["lif"]:
                    v_arr = b64_f32(recs["lif"]["v"]).reshape(1, STEPS, -1)
                    assert np.all(np.isfinite(v_arr)), f"{backend} v 含非有限值"
                    max_v_diff = float(np.abs(v_arr - ref_v).max())
                    v_str = f"{max_v_diff:.3e}"

                if "lif" in recs and "output" in recs["lif"]:
                    spk_cnt = int((b64_f32(recs["lif"]["output"]) > 0.5).sum())
                else:
                    spk_cnt = int((b64_f32(recs["output"]["output"]) > 0.5).sum())
                spk_diff = spk_cnt - ref_spk
                reason = _residual_reason(entry, True, max_v_diff, spk_diff, "")
                lines.append(
                    f"| {backend} | ok | {disc} | {max_out_diff:.3e} | {v_str} | "
                    f"{spk_cnt} ({spk_diff:+d}) | {reason} |"
                )
                summary[tag][backend] = {
                    "status": "ok",
                    "discretization": disc,
                    "max_out_diff": max_out_diff,
                    "max_v_diff": max_v_diff if v_str != "-" else None,
                    "spike_count": spk_cnt,
                    "spike_count_diff": spk_diff,
                    "reason": reason,
                }
            lines.append("")

    table = "\n".join(lines)
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(table + "\n本文件由 tests/test_cross_backend.py 自动生成。\n")
    print("\n===== 跨后端对比表 =====")
    print(table)
    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
