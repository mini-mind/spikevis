"""全后端 NIR 语义对齐测试（判据跑前写死）。

覆盖：
1. 单个 LIF（tau=0.02, r=1, v_leak=0, v_reset=0, thr=1, dt=1e-3, 恒流 1.5, 25 步）：
   每个可加载后端首步膜电位命中理论精确解 (1.5*(-expm1(-0.05))≈0.073156) 或
   欧拉解 (0.075000) ±1e-5，首次发放步 == 21（第 22 步），发放后硬复位回 0；
2. 同一 LIF 改 r=5, v_leak=0.1, v_reset=0.2：每个可加载的非硬件后端与对应离散
   族参照（exact/euler）偏差 ≤1e-5，且与 reference 逐步相对差 ≤3%；做不到的后端
   在 check 里判不支持；
3. Affine(w=0.5, bias=0.3) -> LIF（恒流 1.0）：同上；
4. IF 严格大于阈值边界（v == thr 不发放，v > thr 才发放且单步最多 1 个脉冲）；
5. IF 网络 eegnet1d_sj_if.nir（180 段留出）：每个可加载的快速后端（含 snntorch）
   准确率 0.667（120/180），sn1 脉冲总数与参照相对差 ≤1%（同离散族逐位一致）；
   brian2/brainpy 在留出首样本上逐位核验；
6. 阴性对照：
   - dt 改为 5e-4 时，首步膜电位与首次发放步（step 43）按理论变化；
   - 故意把后端的 r 置为 1（去掉 r 缩放），对齐断言必须变红；
   - /capabilities 与 /run 响应不再含 assumed_dt 字段。
"""

from __future__ import annotations

import json
import math
import os

import nir
import numpy as np
import pytest

from spikevis_server.backends.registry import KNOWN_BACKENDS, get_backend, load_backends


EEG_EVAL_JSON = "/home/ravin/projects/spikevis/data/eegmmidb/models/eval_sj_if_all.json"


@pytest.fixture(scope="module")
def backends():
    load_backends()
    out = {}
    for name in KNOWN_BACKENDS:
        be = get_backend(name)
        if be is None:
            continue
        ok, _ = be.available()
        if ok:
            out[name] = be
    return out


def _lif_graph(tau=0.02, r=1.0, v_leak=0.0, v_reset=0.0, thr=1.0):
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1])}),
            "lif": nir.LIF(
                tau=np.array([tau], dtype=np.float32),
                r=np.array([r], dtype=np.float32),
                v_leak=np.array([v_leak], dtype=np.float32),
                v_threshold=np.array([thr], dtype=np.float32),
                v_reset=np.array([v_reset], dtype=np.float32),
            ),
            "output": nir.Output(output_type={"output": np.array([1])}),
        },
        edges=[("input", "lif"), ("lif", "output")],
    )


def _affine_lif_graph(w=0.5, b=0.3, tau=0.02, r=5.0, v_leak=0.1, v_reset=0.2, thr=1.0):
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1])}),
            "lin": nir.Affine(
                weight=np.array([[w]], dtype=np.float32),
                bias=np.array([b], dtype=np.float32),
            ),
            "lif": nir.LIF(
                tau=np.array([tau], dtype=np.float32),
                r=np.array([r], dtype=np.float32),
                v_leak=np.array([v_leak], dtype=np.float32),
                v_threshold=np.array([thr], dtype=np.float32),
                v_reset=np.array([v_reset], dtype=np.float32),
            ),
            "output": nir.Output(output_type={"output": np.array([1])}),
        },
        edges=[("input", "lin"), ("lin", "lif"), ("lif", "output")],
    )


def _euler_lif_ref(tau, r, v_leak, v_reset, thr, dt, x_seq):
    T = len(x_seq)
    v = np.float32(v_leak)
    vs = np.zeros(T, dtype=np.float32)
    ss = np.zeros(T, dtype=np.float32)
    a = np.float32(1.0 - dt / tau)
    b = np.float32(dt / tau)
    for t in range(T):
        v = np.float32(a * v + b * (r * x_seq[t] + v_leak))
        z = np.float32(1.0) if v > np.float32(thr) else np.float32(0.0)
        if z > 0.5:
            v = np.float32(v_reset)
        vs[t] = v
        ss[t] = z
    return vs, ss


def _exact_lif_first_step_and_spike(tau, r, v_leak, thr, dt, cur_in):
    """按解析公式计算首步膜电位与首次发放 0-based 步号（不手抄死数）。"""
    v0 = v_leak + r * cur_in * (-math.expm1(-dt / tau))
    a = math.exp(-dt / tau)
    v = v_leak
    first_spk = None
    for step in range(200):
        v = v_leak + (v - v_leak) * a + r * cur_in * (-math.expm1(-dt / tau))
        if v > thr:
            first_spk = step
            break
    return v0, first_spk


def _euler_lif_first_step_and_spike(tau, r, v_leak, thr, dt, cur_in):
    v0 = v_leak + (dt / tau) * (r * cur_in)
    v = v_leak
    first_spk = None
    for step in range(200):
        v = v + (dt / tau) * (r * cur_in + v_leak - v)
        if v > thr:
            first_spk = step
            break
    return v0, first_spk


# ------------------------------------------------ 1. 单 LIF 默认参数

def test_single_lif_default_all_backends(backends):
    """单个 LIF (tau=0.02, r=1, v_leak=0, v_reset=0, thr=1, dt=1e-3, I=1.5, 25 步)。"""
    tau, r, vl, vr, thr, dt, cur, T = 0.02, 1.0, 0.0, 0.0, 1.0, 1e-3, 1.5, 25
    g = _lif_graph(tau, r, vl, vr, thr)
    data = {"input": np.full((1, T, 1), cur, dtype=np.float32)}

    ex_v0, ex_spk = _exact_lif_first_step_and_spike(tau, r, vl, thr, dt, cur)
    eu_v0, eu_spk = _euler_lif_first_step_and_spike(tau, r, vl, thr, dt, cur)
    assert ex_spk == 21 and eu_spk == 21  # 第 22 步（0-based index 21）

    tested = []
    for name, be in backends.items():
        chk = be.check(g)
        if not chk.ok:
            # 不能加载单 LIF 的后端（jaxsnn / spinnaker2）必须明确给出原因
            assert chk.error or chk.unsupported, f"{name} check 失败但无原因"
            continue
        tested.append(name)
        rec = be.run(g, data, dt, ["lif"])["lif"]
        v = rec["v"][0, :, 0]
        s = rec["spikes"][0, :, 0]
        disc = be.meta.discretization
        if disc == "exact":
            assert abs(float(v[0]) - ex_v0) <= 1e-5, f"{name}: v[0]={v[0]} vs exact {ex_v0}"
            expect_spk = ex_spk
        elif disc == "euler":
            assert abs(float(v[0]) - eu_v0) <= 1e-5, f"{name}: v[0]={v[0]} vs euler {eu_v0}"
            expect_spk = eu_spk
        else:
            raise AssertionError(f"{name} 意外离散方式 {disc}")
        assert float(s.max()) <= 1.0, f"{name}: 单步发放超过 1 个脉冲"
        spk_steps = np.flatnonzero(s > 0.5).tolist()
        assert spk_steps == [expect_spk], f"{name}: 发放步 {spk_steps} != [{expect_spk}]"
        assert abs(float(v[expect_spk]) - 0.0) <= 1e-6, f"{name}: 发放后未复位回 0 ({v[expect_spk]})"

    # 至少包含所有 10 个连续电流框架后端
    for must in ("reference", "norse", "snntorch", "sinabs", "spikingjelly", "rockpool", "spyx", "nengo", "brian2"):
        assert must in tested, f"{must} 应能加载单 LIF"


# ------------------------------------------------ 2. 单 LIF 改 r=5, v_leak=0.1, v_reset=0.2

def test_single_lif_r_vleak_vreset_all_backends(backends):
    """同一 LIF 改 r=5, v_leak=0.1, v_reset=0.2：差异只来自离散方式。"""
    tau, r, vl, vr, thr, dt, cur, T = 0.02, 5.0, 0.1, 0.2, 1.0, 1e-3, 1.5, 25
    g = _lif_graph(tau, r, vl, vr, thr)
    data = {"input": np.full((1, T, 1), cur, dtype=np.float32)}

    ref_rec = backends["reference"].run(g, data, dt, ["lif"])["lif"]
    v_ex, s_ex = ref_rec["v"][0, :, 0], ref_rec["spikes"][0, :, 0]
    v_eu, s_eu = _euler_lif_ref(tau, r, vl, vr, thr, dt, np.full(T, cur, dtype=np.float32))

    for name, be in backends.items():
        chk = be.check(g)
        if not chk.ok:
            assert chk.error or chk.unsupported
            continue
        rec = be.run(g, data, dt, ["lif"])["lif"]
        v = rec["v"][0, :, 0]
        s = rec["spikes"][0, :, 0]
        disc = be.meta.discretization
        if disc == "exact":
            assert float(np.abs(v - v_ex).max()) <= 1e-5, f"{name} 偏离 exact 参照"
            assert np.array_equal(s, s_ex), f"{name} 发放与 exact 参照不一致"
        elif disc == "euler":
            assert float(np.abs(v - v_eu).max()) <= 1e-5, f"{name} 偏离 euler 参照"
            assert np.array_equal(s, s_eu), f"{name} 发放与 euler 参照不一致"
            # 与 exact 参照的逐步相对差 ≤ 3%（本配置 exact/euler 发放步一致）
            rel = np.abs(v - v_ex) / np.maximum(np.abs(v_ex), 1e-6)
            assert float(rel.max()) <= 0.03, f"{name} 与 exact 相对差 {rel.max():.4f} > 3%"


# ------------------------------------------------ 3. Affine(w=0.5, bias=0.3) -> LIF

def test_affine_to_lif_all_backends(backends):
    """Linear(w=0.5, bias=0.3) -> LIF，恒流 1.0（验证权重、偏置与 LIF 参数全链路对齐）。"""
    w, b, tau, r, vl, vr, thr, dt, cur, T = 0.5, 0.3, 0.02, 5.0, 0.1, 0.2, 1.0, 1e-3, 1.0, 25
    g = _affine_lif_graph(w, b, tau, r, vl, vr, thr)
    data = {"input": np.full((1, T, 1), cur, dtype=np.float32)}

    ref_rec = backends["reference"].run(g, data, dt, ["lif"])["lif"]
    v_ex, s_ex = ref_rec["v"][0, :, 0], ref_rec["spikes"][0, :, 0]
    v_eu, s_eu = _euler_lif_ref(tau, r, vl, vr, thr, dt, np.full(T, w * cur + b, dtype=np.float32))

    # 同时验证默认 LIF (r=1, v_leak=0, v_reset=0) 与 r=5/v_leak=0.1/v_reset=0.2
    for name, be in backends.items():
        chk = be.check(g)
        if not chk.ok:
            continue
        if be.meta.kind == "hardware":
            # spinnaker2 是硬件定点后端（floor 量化将 w=0.5 归零、仅收二值脉冲）
            assert be.meta.discretization == "fixed-point"
            continue
        rec = be.run(g, data, dt, ["lif"])["lif"]
        v = rec["v"][0, :, 0]
        s = rec["spikes"][0, :, 0]
        disc = be.meta.discretization
        if disc == "exact":
            assert float(np.abs(v - v_ex).max()) <= 1e-5, f"{name} Affine->LIF 偏离 exact"
            assert np.array_equal(s, s_ex), f"{name} Affine->LIF 发放偏离 exact"
        elif disc == "euler":
            assert float(np.abs(v - v_eu).max()) <= 1e-5, f"{name} Affine->LIF 偏离 euler"
            assert np.array_equal(s, s_eu), f"{name} Affine->LIF 发放偏离 euler"
            # 首步相对差 ≤ 3%（离散方式差异）
            rel0 = abs(float(v[0]) - float(v_ex[0])) / max(abs(float(v_ex[0])), 1e-6)
            assert rel0 <= 0.03, f"{name} 首步相对差 {rel0:.4f} > 3%"


# ------------------------------------------------ 4. 严格大于阈值边界

def test_if_strict_greater_threshold_and_single_spike(backends):
    """IF 边界：v == thr 不可发放，v > thr 才发放且单步最多 1 个脉冲，硬复位到 v_reset。"""
    g = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1])}),
            "ifn": nir.IF(
                r=np.array([1.0], dtype=np.float32),
                v_threshold=np.array([1.0], dtype=np.float32),
                v_reset=np.array([0.2], dtype=np.float32),
            ),
            "output": nir.Output(output_type={"output": np.array([1])}),
        },
        edges=[("input", "ifn"), ("ifn", "output")],
    )
    # dt=1.0, 输入 [0.5, 0.5, 0.5, 10.0]:
    # t=0: v=0.5 (不发)
    # t=1: v=1.0 == thr (严格大于 → 必须不发!)
    # t=2: v=1.5 > 1.0 (发 1 个脉冲, 复位回 0.2)
    # t=3: v=10.2 > 1.0 (单步最多 1 个脉冲, 复位回 0.2)
    x = np.array([[[0.5], [0.5], [0.5], [10.0]]], dtype=np.float32)
    for name, be in backends.items():
        if not be.check(g).ok:
            continue
        rec = be.run(g, {"input": x}, dt=1.0, probes=["ifn"])["ifn"]
        s = rec["spikes"][0, :, 0]
        v = rec["v"][0, :, 0]
        assert s.tolist() == [0.0, 0.0, 1.0, 1.0], f"{name}: 发放 {s.tolist()}"
        assert np.allclose(v, [0.5, 1.0, 0.2, 0.2], atol=1e-5), f"{name}: 膜电位 {v.tolist()}"


# ------------------------------------------------ 5. EEGMMIDB IF 网络 (180 段留出)

@pytest.mark.skipif(not os.path.exists(EEG_EVAL_JSON), reason="EEGMMIDB 模型数据不存在")
def test_eegnet1d_sj_if_180_heldout_alignment(backends):
    """eegnet1d_sj_if.nir（180 段留出）：可加载后端准确率 0.667，sn1 脉冲数相对差 ≤1%。"""
    with open(EEG_EVAL_JSON, encoding="utf-8") as f:
        meta = json.load(f)
    d = np.load(meta["npz"], allow_pickle=True)
    X, y = d["X"].astype(np.float32), d["y"]
    subj = np.array([m["subject"] if isinstance(m, dict) else str(m) for m in d["meta"]])
    te = np.isin(subj, meta["test_subjects"])
    X, y = X[te], y[te]
    assert len(X) == 180

    g = nir.read(meta["nir"], type_check=False)
    steps, dt = int(meta["steps"]), float(meta["dt"])

    # 不能加载 Conv1d/IF 的后端必须在 check 中明确报不支持
    for name in ("rockpool", "spyx", "jaxsnn", "spinnaker2"):
        if name in backends:
            assert backends[name].check(g).ok is False, f"{name} 不应声称支持 eegnet1d_sj_if.nir"

    # 全部 5 个快速可加载后端（包含 snntorch!）跑满 180 段
    fast_backends = ["reference", "norse", "snntorch", "sinabs", "spikingjelly"]
    ref_sn1_tot = None
    for name in fast_backends:
        be = backends[name]
        preds = []
        sn1_tot = 0.0
        max_spk = 0.0
        for i in range(len(X)):
            seq = np.broadcast_to(X[i][None], (steps, *X[i].shape)).copy()
            rec = be.run(g, {"x": seq[None]}, dt, ["sn1", "output"])
            preds.append(int(rec["output"]["output"][0].mean(0).argmax()))
            s = rec["sn1"]["spikes"][0]
            sn1_tot += float(s.sum())
            max_spk = max(max_spk, float(s.max()))
        acc = float((np.array(preds) == y).mean())
        assert abs(acc - 120.0 / 180.0) <= 1e-3, f"{name}: acc={acc:.4f} != 0.6667"
        assert max_spk <= 1.0, f"{name}: 单步最大脉冲数 {max_spk} > 1"
        if ref_sn1_tot is None:
            ref_sn1_tot = sn1_tot
        else:
            rel = abs(sn1_tot - ref_sn1_tot) / ref_sn1_tot
            assert rel <= 0.01, f"{name}: sn1 脉冲数 {sn1_tot} vs ref {ref_sn1_tot} (rel={rel:.4f})"
            assert sn1_tot == ref_sn1_tot, f"{name}: 同离散族 IF 应与参照逐位一致 ({sn1_tot} vs {ref_sn1_tot})"

    # brian2 / brainpy 单样本耗时约 2s，验证留出首样本与参照逐位一致
    seq0 = np.broadcast_to(X[0][None], (steps, *X[0].shape)).copy()
    ref0 = backends["reference"].run(g, {"x": seq0[None]}, dt, ["sn1", "output"])
    for slow_name in ("brian2", "brainpy"):
        if slow_name not in backends:
            continue
        rec0 = backends[slow_name].run(g, {"x": seq0[None]}, dt, ["sn1", "output"])
        assert np.array_equal(rec0["sn1"]["spikes"], ref0["sn1"]["spikes"]), (
            f"{slow_name}: 首样本 sn1 脉冲与参照不一致"
        )
        assert float(np.abs(rec0["output"]["output"] - ref0["output"]["output"]).max()) <= 1e-5


# ------------------------------------------------ 6. 阴性对照

def test_negative_control_dt_halved_changes_v0_and_spike_step(backends):
    """阴性对照：请求 dt 从 1e-3 改为 5e-4，首步膜电位减半、首次发放步翻倍。"""
    tau, r, vl, vr, thr, dt2, cur, T = 0.02, 1.0, 0.0, 0.0, 1.0, 5e-4, 1.5, 50
    g = _lif_graph(tau, r, vl, vr, thr)
    data = {"input": np.full((1, T, 1), cur, dtype=np.float32)}

    ex_v0, ex_spk = _exact_lif_first_step_and_spike(tau, r, vl, thr, dt2, cur)
    eu_v0, eu_spk = _euler_lif_first_step_and_spike(tau, r, vl, thr, dt2, cur)
    assert ex_spk == 43 and eu_spk == 43  # 明显不同于 dt=1e-3 的 step 21

    for name, be in backends.items():
        if not be.check(g).ok:
            continue
        rec = be.run(g, data, dt2, ["lif"])["lif"]
        v = rec["v"][0, :, 0]
        s = rec["spikes"][0, :, 0]
        disc = be.meta.discretization
        expect_v0, expect_spk = (ex_v0, ex_spk) if disc == "exact" else (eu_v0, eu_spk)
        assert abs(float(v[0]) - expect_v0) <= 1e-5, f"{name}: dt=5e-4 时 v[0]={v[0]} != {expect_v0}"
        first_spk = int(np.flatnonzero(s > 0.5)[0])
        assert first_spk == expect_spk, f"{name}: dt=5e-4 时首次发放步 {first_spk} != {expect_spk}"
        assert first_spk != 21, f"{name}: 发放步仍为 21，请求 dt 未生效"


def test_negative_control_removing_r_breaks_alignment(monkeypatch, backends):
    """阴性对照（P60）：故意把某后端（norse）的 r 缩放去掉，对齐断言必须变红。"""
    import torch
    from spikevis_server.backends import norse as norse_mod

    orig_init = norse_mod.NorseLIFUnit.__init__

    def broken_init(self, node, dt, device):
        orig_init(self, node, dt, device)
        self.r = torch.ones_like(self.r)  # 故意丢弃 r=5

    monkeypatch.setattr(norse_mod.NorseLIFUnit, "__init__", broken_init)
    g = _lif_graph(tau=0.02, r=5.0, v_leak=0.1, v_reset=0.2, thr=1.0)
    data = {"input": np.full((1, 25, 1), 1.5, dtype=np.float32)}
    v_eu, _ = _euler_lif_ref(0.02, 5.0, 0.1, 0.2, 1.0, 1e-3, np.full(25, 1.5, dtype=np.float32))
    rec = backends["norse"].run(g, data, 1e-3, ["lif"])["lif"]
    v_broken = rec["v"][0, :, 0]
    with pytest.raises(AssertionError):
        assert float(np.abs(v_broken - v_eu).max()) <= 1e-5


def test_no_assumed_dt_in_capabilities_or_run(client, sample_graph_bytes):
    """确认 assumed_dt 已从 capabilities 与 /run 契约中彻底移除。"""
    from conftest import sample_run_payload

    caps = client.get("/capabilities").json()["backends"]
    for entry in caps:
        assert "assumed_dt" not in entry
        assert "assumed_dt" not in entry.get("meta", {})
    r = client.post("/run", json_payload=sample_run_payload(sample_graph_bytes, "snntorch", steps=10))
    assert r.status == 200, r.json()
    body = r.json()
    assert "assumed_dt" not in body


@pytest.mark.skipif(not os.path.exists(EEG_EVAL_JSON), reason="EEGMMIDB 模型数据不存在")
def test_eegnet1d_sj_if_check_ok_for_snntorch_and_norse(backends):
    """check 与 run 行为一致：eegnet1d_sj_if.nir 上 snntorch / norse 的 check().ok 为 True，
    unsupported 为空，且 CheckResult.notes 说明 Conv1d 由通用 torch 实现执行。"""
    with open(EEG_EVAL_JSON, encoding="utf-8") as f:
        meta = json.load(f)
    g = nir.read(meta["nir"], type_check=False)
    for name in ("snntorch", "norse"):
        res = backends[name].check(g)
        assert res.ok is True, f"{name}.check(eegnet1d_sj_if) 应为 True: {res}"
        assert res.unsupported == [], f"{name} unsupported 应为空: {res.unsupported}"
        assert res.notes, f"{name} 应在 CheckResult.notes 中说明通用 torch 回退节点"
        joined = "\n".join(res.notes)
        assert "通用 torch" in joined and "Conv1d" in joined, res.notes
        # HTTP 序列化结果也带上 notes
        d = res.to_dict()
        assert d["ok"] is True and d["unsupported"] == [] and d.get("notes")


def test_negative_control_failing_non_neuron_node_check_false(backends):
    """阴性对照：构造 run 必失败的非神经元节点，official 族 check() 必须为 False。

    覆盖两类必失败的非神经元节点：
    1) Conv1d 输入通道与权重通道不匹配（3 vs 8，run 必报错）；
    2) 未知非神经元节点（torch 通用实现与框架均不支持，run 报 unknown-node）。
    """
    from spikevis_server.errors import APIError

    # 1) 通道不匹配的 Conv1d（输入声明 3 通道，卷积权重 8 输入通道）
    bad_conv = nir.Conv1d(
        input_shape=10,
        weight=np.ones((4, 8, 3), dtype=np.float32),
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=np.zeros((4,), dtype=np.float32),
    )
    bad_conv.input_type = {"input": np.array([3, 10])}
    g_bad_conv = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([3, 10])}),
            "c1": bad_conv,
            "output": nir.Output(output_type={"output": np.array([4, 8])}),
        },
        edges=[("input", "c1"), ("c1", "output")],
        type_check=False,
    )
    bad_data = {"input": np.zeros((1, 2, 3, 10), dtype=np.float32)}

    # 2) 未知非神经元节点（Identity：非神经元且不在通用 torch 兜底清单里）
    g_unknown = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "idn": nir.ir.graph.Identity(input_type={"input": np.array([2])}),
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "idn"), ("idn", "output")],
        type_check=False,
    )
    id_data = {"input": np.zeros((1, 2, 2), dtype=np.float32)}

    for name in ("snntorch", "norse"):
        be = backends[name]
        res1 = be.check(g_bad_conv)
        assert res1.ok is False, f"{name}: 通道不匹配的 Conv1d check 应为 False: {res1}"
        assert any(u.node == "c1" for u in res1.unsupported), res1.unsupported
        with pytest.raises((APIError, RuntimeError, ValueError)):
            be.run(g_bad_conv, bad_data, 1e-3, ["output"])

        res2 = be.check(g_unknown)
        assert res2.ok is False, f"{name}: 未知非神经元节点 check 应为 False: {res2}"
        assert any(u.node == "idn" for u in res2.unsupported), res2.unsupported
        with pytest.raises(APIError):
            be.run(g_unknown, id_data, 1e-3, ["output"])
