#!/usr/bin/env python3
"""NIR 脉冲网络跨后端评估工具（桥 3）：
1. --estimate-scales：Python 侧估计 ONNX 各 ReLU 层的激活尺度 λ（与 JS
   estimateActivationScales 同算法：训练集逐层前向，每样本取 pre-activation
   最大值，跨样本取 quantile=0.999）。
2. 评估 .nir 网络在指定测试集上的准确率：
   - js：调用 node server/scripts/eeg/nir_js_eval.mjs（本仓库 JS 参考引擎）
   - 本机 HTTP 服务后端（reference / norse / snntorch / sinabs / spikingjelly）：
     通过 HTTP POST /run 调用已启动的 spikevis-server（只读调用，不改服务端）。
   输出各后端准确率表与混淆矩阵（JSON + stdout 表格）。
"""
import argparse
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

import nir
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
JS_EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nir_js_eval.mjs")


def _attr(node, key, default=None):
    for a in node.attribute:
        if a.name == key:
            if a.ints:
                return list(a.ints)
            if a.type == onnx.AttributeProto.INT:
                return int(a.i)
            if a.type == onnx.AttributeProto.FLOAT:
                return float(a.f)
            if a.type == onnx.AttributeProto.STRING:
                return a.s.decode("utf-8")
    return default


def _conv_np(x, W, B, pads, strides, dilations, group):
    ndim = W.ndim - 2
    if ndim == 1:
        pL, pR = pads
        st = strides[0]
        dil = dilations[0]
        N, C, L = x.shape
        Cout, CinG, K = W.shape
        xp = np.pad(x, ((0, 0), (0, 0), (pL, pR)))
        Lp = xp.shape[2]
        Lout = (Lp - dil * (K - 1) - 1) // st + 1
        out = np.zeros((N, Cout, Lout), dtype=np.float32)
        cpg = Cout // group
        for g in range(group):
            xg = xp[:, g * CinG:(g + 1) * CinG, :]
            Wg = W[g * cpg:(g + 1) * cpg]
            for ox in range(Lout):
                idx = ox * st + np.arange(K) * dil
                # xg[:, :, idx] -> [N, CinG, K]
                out[:, g * cpg:(g + 1) * cpg, ox] = np.einsum("nck,ock->no", xg[:, :, idx], Wg)
        if B is not None:
            out += B[None, :, None]
        return out
    # 2D
    pt, pl, pb, pr = pads
    sh, sw = strides
    dh, dw = dilations
    assert dh == 1 and dw == 1, "estimate_scales 2D conv 暂只支持 dilation=1"
    xs = np.split(x, group, axis=1)
    Ws = np.split(W, group, axis=0)
    Bs = np.split(B, group, axis=0) if B is not None else [None] * group
    outs = []
    for a, w, b in zip(xs, Ws, Bs):
        ap = np.pad(a, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
        n, c, H, Wd = ap.shape
        kh, kw = w.shape[2], w.shape[3]
        Ho, Wo = (H - kh) // sh + 1, (Wd - kw) // sw + 1
        s = ap.strides
        win = np.lib.stride_tricks.as_strided(
            ap, (n, c, Ho, Wo, kh, kw), (s[0], s[1], s[2] * sh, s[3] * sw, s[2], s[3])
        )
        y = np.einsum("nchwkl,ockl->nohw", win, w, optimize=True)
        if b is not None:
            y = y + b[None, :, None, None]
        outs.append(y.astype(np.float32))
    return np.concatenate(outs, axis=1)


def _avgpool2d_np(x, k, st, p):
    pt, pl, pb, pr = p
    ap = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
    n, c, H, Wd = ap.shape
    kh, kw = k
    sh, sw = st
    Ho, Wo = (H - kh) // sh + 1, (Wd - kw) // sw + 1
    s = ap.strides
    win = np.lib.stride_tricks.as_strided(
        ap, (n, c, Ho, Wo, kh, kw), (s[0], s[1], s[2] * sh, s[3] * sw, s[2], s[3])
    )
    return win.mean(axis=(4, 5)).astype(np.float32)


def _sanitize_name(raw, fallback, used):
    import re
    base = re.sub(r"[^A-Za-z0-9_.-]", "_", raw or "") or fallback
    if base not in used:
        used.add(base)
        return base
    i = 1
    while f"{base}_{i}" in used:
        i += 1
    name = f"{base}_{i}"
    used.add(name)
    return name


def estimate_activation_scales(onnx_path, X_train, quantile=0.999, batch_size=32, min_scale=1e-6):
    """Python 侧逐层激活尺度估计（与 JS estimateActivationScales 同口径：每样本 max 取 quantile）。"""
    m = onnx.load(onnx_path)
    init = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}
    in_name = m.graph.input[0].name
    in_dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    # 适配输入维数：[N, 1, C, T] 或 [N, C, T]
    X = X_train.astype(np.float32)
    if len(in_dims) == 4 and X.ndim == 3:
        X = X[:, None, :, :]

    # 按与 JS convert.js 相同规则生成 nirName（保证键名一致）
    used = set()
    for vi in m.graph.input:
        if vi.name not in init:
            _sanitize_name(vi.name, "input", used)
    nir_names = {}
    relu_nodes = []
    for idx, node in enumerate(m.graph.node):
        op = "ReLU" if node.op_type == "Relu" else node.op_type
        if op in ("Identity", "Constant"):
            continue
        nname = _sanitize_name(node.name, op.lower(), used)
        nir_names[idx] = nname
        if op == "ReLU":
            relu_nodes.append((idx, nname, node.name))

    max_per_layer = {idx: [] for idx, _, _ in relu_nodes}
    for start in range(0, len(X), batch_size):
        xb = X[start:start + batch_size]
        vals = {in_name: xb}
        for idx, node in enumerate(m.graph.node):
            op = "ReLU" if node.op_type == "Relu" else node.op_type
            if op == "Constant":
                for attr in node.attribute:
                    if attr.name == "value":
                        init[node.output[0]] = numpy_helper.to_array(attr.t).astype(np.float32)
                continue
            a = init[node.input[0]] if node.input[0] in init else vals[node.input[0]]
            if op == "Identity":
                vals[node.output[0]] = a
                continue
            if op == "Conv":
                W = init[node.input[1]] if node.input[1] in init else vals[node.input[1]]
                B = (init[node.input[2]] if node.input[2] in init else vals[node.input[2]]) if len(node.input) > 2 and node.input[2] else None
                ndim = W.ndim - 2
                pads = _attr(node, "pads", [0] * (ndim * 2))
                strides = _attr(node, "strides", [1] * ndim)
                dilations = _attr(node, "dilations", [1] * ndim)
                group = _attr(node, "group", 1)
                vals[node.output[0]] = _conv_np(a, W, B, pads, strides, dilations, group)
            elif op == "ReLU":
                m_batch = np.maximum(a.reshape(a.shape[0], -1).max(axis=1), 0.0)
                max_per_layer[idx].append(m_batch)
                vals[node.output[0]] = np.maximum(a, 0.0)
            elif op == "AveragePool":
                k = _attr(node, "kernel_shape")
                st = _attr(node, "strides", k)
                p = _attr(node, "pads", [0, 0, 0, 0])
                vals[node.output[0]] = _avgpool2d_np(a, k, st, p)
            elif op == "Flatten":
                vals[node.output[0]] = a.reshape(a.shape[0], -1)
            elif op == "Gemm":
                W = init[node.input[1]]
                transB = _attr(node, "transB", 0)
                alpha = _attr(node, "alpha", 1.0)
                beta = _attr(node, "beta", 1.0)
                y = (a @ (W.T if transB == 1 else W)) * alpha
                if len(node.input) > 2 and node.input[2]:
                    y = y + beta * init[node.input[2]]
                vals[node.output[0]] = y.astype(np.float32)
            elif op == "MatMul":
                vals[node.output[0]] = (a @ init[node.input[1]]).astype(np.float32)
            elif op == "Add":
                b = init[node.input[1]] if node.input[1] in init else vals[node.input[1]]
                vals[node.output[0]] = (a + b).astype(np.float32)
            else:
                raise ValueError(f"unsupported op in estimate_activation_scales: {node.op_type}")

    scales = {}
    by_onnx = {}
    ordered = []
    for idx, nname, oname in relu_nodes:
        arr = np.concatenate(max_per_layer[idx])
        lam = max(float(np.quantile(arr, quantile)), min_scale)
        scales[nname] = lam
        if oname:
            by_onnx[oname] = lam
        ordered.append({"nirName": nname, "onnxName": oname, "lambda": lam})
    return {
        "scales": scales,
        "byOnnxName": by_onnx,
        "ordered": ordered,
        "quantile": quantile,
        "mode": "sample-max",
        "nSamples": int(len(X)),
    }


def _http_post_json(url, token, payload, timeout=180):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            err = json.loads(body)
        except Exception:
            err = {"raw": body}
        return e.code, err


def eval_js_engine(nir_path, X_te, steps, dt, input_mode="constant", input_name=None, output_name=None, output_scale=None, workers=1):
    t0 = time.time()
    n = len(X_te)
    workers = max(1, min(int(workers), n))
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        chunks = np.array_split(np.arange(n), workers)
        def _run_chunk(idxs):
            return eval_js_engine(
                nir_path, X_te[idxs], steps, dt,
                input_mode=input_mode, input_name=input_name,
                output_name=output_name, output_scale=output_scale, workers=1,
            )
        with ThreadPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_run_chunk, chunks))
        for o in outs:
            if not o["ok"]:
                return o
        logits = np.concatenate([o["logits"] for o in outs], axis=0)
        return {"ok": True, "logits": logits, "elapsed_s": time.time() - t0}

    with tempfile.TemporaryDirectory() as td:
        bin_path = os.path.join(td, "inputs.f32")
        meta_path = os.path.join(td, "meta.json")
        out_path = os.path.join(td, "out.json")
        X_f32 = np.ascontiguousarray(X_te, dtype="<f4")
        X_f32.tofile(bin_path)
        sample_len = int(X_f32[0].size) if input_mode == "constant" else int(X_f32[0].size // steps)
        meta = {
            "n_samples": int(len(X_f32)),
            "sample_len": sample_len,
            "steps": int(steps),
            "dt": float(dt),
            "input_mode": input_mode,
        }
        if input_name:
            meta["input_name"] = input_name
        if output_name:
            meta["output_name"] = output_name
        if output_scale is not None:
            meta["output_scale"] = float(output_scale)
        with open(meta_path, "w") as fh:
            json.dump(meta, fh)
        res = subprocess.run(
            ["node", JS_EVAL, nir_path, bin_path, meta_path, out_path],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0:
            return {"ok": False, "error": (res.stderr or res.stdout).strip()}
        with open(out_path) as fh:
            out = json.load(fh)
        return {"ok": True, "logits": np.asarray(out["logits"], dtype=np.float32), "elapsed_s": out["elapsed_s"]}


def eval_http_backend(server_url, token, backend_name, nir_bytes_b64, input_name, output_name, X_te, steps, dt, input_mode="constant", output_scale=1.0):
    t0 = time.time()
    logits = []
    notes = None
    for i in range(len(X_te)):
        x = np.ascontiguousarray(X_te[i], dtype="<f4")
        if input_mode == "constant":
            seq = np.broadcast_to(x[None, ...], (steps, *x.shape)).copy()
        elif input_mode == "sequence":
            seq = x
        else:
            raise ValueError(f"unknown input_mode: {input_mode}")
        inp_b64 = base64.b64encode(np.ascontiguousarray(seq, dtype="<f4").tobytes()).decode("ascii")
        payload = {
            "nir": nir_bytes_b64,
            "backend": backend_name,
            "dt": float(dt),
            "steps": int(steps),
            "inputs": {input_name: inp_b64},
            "probes": [output_name],
            "timeout_s": 120.0,
        }
        status, resp = _http_post_json(f"{server_url.rstrip('/')}/run", token, payload)
        if status != 200:
            err = resp.get("error", resp) if isinstance(resp, dict) else resp
            return {"ok": False, "status": status, "error": err}
        if notes is None:
            notes = resp.get("notes")
        rec = resp["records"][output_name]
        raw = base64.b64decode(rec["output"])
        arr = np.frombuffer(raw, dtype="<f4").reshape(steps, -1)
        logits.append(arr.mean(axis=0) * float(output_scale))
        if (i + 1) % 30 == 0 or i + 1 == len(X_te):
            print(f"[{backend_name}] {i + 1}/{len(X_te)} done ({time.time() - t0:.1f}s)", flush=True)
    return {
        "ok": True,
        "logits": np.stack(logits, axis=0),
        "elapsed_s": time.time() - t0,
        "notes": notes,
    }


def _metrics(logits, y_true):
    pred = logits.argmax(axis=1)
    acc = float((pred == y_true).mean())
    n_cls = int(max(int(y_true.max()), int(pred.max())) + 1)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, pred):
        cm[int(t), int(p)] += 1
    return acc, cm.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--estimate-scales", action="store_true", help="只估计 ONNX 各层 ReLU 尺度并写出 JSON")
    ap.add_argument("--onnx", default=None, help="ONNX 路径（--estimate-scales 用）")
    ap.add_argument("--nir", default=None, help=".nir 路径（评估用）")
    ap.add_argument("--npz", required=True, help="预处理数据集 npz")
    ap.add_argument("--split-json", default=None, help="含 split.test_subjects 的 JSON（如 train_result.json）")
    ap.add_argument("--test-subjects", default=None, help="逗号分隔的留出被试列表")
    ap.add_argument("--quantile", type=float, default=0.999)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--input-mode", choices=["constant", "sequence"], default="constant")
    ap.add_argument("--max-samples", type=int, default=None, help="截断测试样本数（探针/冒烟用）")
    ap.add_argument("--backends", default="js", help="逗号分隔：js,reference,norse,snntorch,sinabs,spikingjelly")
    ap.add_argument("--server-url", default="http://127.0.0.1:8809")
    ap.add_argument("--token", default=None)
    ap.add_argument("--js-workers", type=int, default=8, help="JS 引擎并行工作进程数")
    ap.add_argument("--output-scale", type=float, default=1.0)
    ap.add_argument("--out", default=None, help="输出 JSON 路径")
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    meta = d["meta"]
    subj = np.array([m["subject"] if isinstance(m, dict) else str(m) for m in meta])

    if args.split_json:
        with open(args.split_json) as fh:
            sp = json.load(fh)
        test_subs = sp["split"]["test_subjects"] if "split" in sp else sp["test_subjects"]
    elif args.test_subjects:
        test_subs = [s.strip() for s in args.test_subjects.split(",") if s.strip()]
    else:
        subs = sorted(set(subj.tolist()))
        k = max(1, int(round(len(subs) * 0.75)))
        test_subs = subs[k:]

    te_mask = np.isin(subj, test_subs)
    tr_mask = ~te_mask

    if args.estimate_scales:
        assert args.onnx, "--estimate-scales 需要 --onnx"
        est = estimate_activation_scales(args.onnx, X[tr_mask], quantile=args.quantile)
        est["train_samples"] = int(tr_mask.sum())
        est["test_subjects"] = list(test_subs)
        print(json.dumps(est, indent=2, ensure_ascii=False))
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(est, fh, indent=2, ensure_ascii=False)
        return

    assert args.nir, "评估模式需要 --nir"
    X_te = X[te_mask]
    y_te = y[te_mask]
    if args.max_samples is not None:
        X_te = X_te[:args.max_samples]
        y_te = y_te[:args.max_samples]

    # 读 NIR 节点名与输入形状（type_check=False 兼容非方形 Conv2d）
    g = nir.read(args.nir, type_check=False)
    input_name = next(k for k, v in g.nodes.items() if isinstance(v, nir.Input))
    output_name = next(k for k, v in g.nodes.items() if isinstance(v, nir.Output))
    in_shape = tuple(int(v) for v in g.nodes[input_name].input_type["input"])
    # 按 NIR 输入形状对齐样本维数（例如 [1, 64, 480] vs [64, 480]）
    if args.input_mode == "constant":
        if X_te.shape[1:] != in_shape:
            if int(np.prod(X_te.shape[1:])) == int(np.prod(in_shape)):
                X_te = X_te.reshape(len(X_te), *in_shape)
            else:
                raise ValueError(f"测试样本形状 {X_te.shape[1:]} 与 NIR 输入形状 {in_shape} 元素数不符")
    elif args.input_mode == "sequence":
        # X_te 可能是 [N, C, T_sig] 或 [N, steps, *in_shape]
        if X_te.shape[1:] == (in_shape[0], args.steps):
            X_te = np.transpose(X_te, (0, 2, 1))
        elif X_te.shape[1:] != (args.steps, *in_shape):
            if int(np.prod(X_te.shape[1:])) == int(args.steps * np.prod(in_shape)):
                X_te = X_te.reshape(len(X_te), args.steps, *in_shape)
            else:
                raise ValueError(f"序列模式样本形状 {X_te.shape[1:]} 与 (steps={args.steps}, *{in_shape}) 不符")

    with open(args.nir, "rb") as fh:
        nir_b64 = base64.b64encode(fh.read()).decode("ascii")

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    results = {
        "nir": os.path.abspath(args.nir),
        "npz": os.path.abspath(args.npz),
        "test_subjects": list(test_subs),
        "n_test": int(len(y_te)),
        "steps": int(args.steps),
        "dt": float(args.dt),
        "input_mode": args.input_mode,
        "input_name": input_name,
        "output_name": output_name,
        "backends": {},
    }

    for b in backends:
        if b == "js":
            r = eval_js_engine(
                args.nir, X_te, args.steps, args.dt,
                input_mode=args.input_mode,
                input_name=input_name,
                output_name=output_name,
                output_scale=args.output_scale,
                workers=args.js_workers,
            )
        else:
            assert args.token, f"调用 HTTP 后端 '{b}' 需要 --token"
            r = eval_http_backend(
                args.server_url, args.token, b, nir_b64,
                input_name, output_name, X_te, args.steps, args.dt,
                input_mode=args.input_mode,
                output_scale=args.output_scale,
            )
        if r["ok"]:
            acc, cm = _metrics(r["logits"], y_te)
            entry = {
                "ok": True,
                "acc": round(acc, 6),
                "confusion": cm,
                "elapsed_s": round(float(r["elapsed_s"]), 2),
            }
            if r.get("notes"):
                entry["notes"] = r["notes"]
            results["backends"][b] = entry
            print(f"RESULT {b:14s}: acc={acc:.4f} cm={cm} ({entry['elapsed_s']}s)", flush=True)
        else:
            results["backends"][b] = {"ok": False, "error": r.get("error"), "status": r.get("status")}
            print(f"RESULT {b:14s}: FAILED -> {r.get('error')}", flush=True)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
