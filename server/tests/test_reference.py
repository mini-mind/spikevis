"""reference 后端数值用例（手算判据，跑前写死）+ 阴性对照。

每条断言配一个阴性对照：把"假想的 bug"造进去（改阈值语义、去掉回边、
去掉复位……）断言必须翻红，证明断言真的在卡那条语义。
"""

from __future__ import annotations

import numpy as np
import pytest

import nir

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from conftest import f32_b64  # noqa: E402

from spikevis_server.backends.reference import ReferenceBackend


DT = 0.1  # dt 与 tau 同量级，好手算


def run_reference(graph: nir.NIRGraph, inputs: dict, steps: int, dt: float = DT,
                  probes=None):
    backend = ReferenceBackend()
    if probes is None:
        probes = list(graph.outputs.keys())
    data = {k: v.reshape(1, steps, -1).astype(np.float32) for k, v in inputs.items()}
    return backend.run(graph, data, dt=dt, probes=probes)


def seq_graph(*nodes) -> nir.NIRGraph:
    """把节点串成 input→n1→n2→…→output 的线性图。"""
    return nir.NIRGraph.from_list(*nodes)


# ---------------------------------------------------------------- LIF 单步手算

def _lif_case(threshold: float, xs: list) -> nir.NIRGraph:
    """LIF: tau=dt（decay=e^-1）、r=1、v_leak=0、v_reset=0。"""
    lif = nir.LIF(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([threshold], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    return seq_graph(lif)


def test_lif_hand_computed_steps():
    """手算 4 步（精确解，输入项乘 1-a）：v = v*e^-1 + x*(1-e^-1)。

    a = e^-1 = 0.36787945，inc = 1-a = 0.63212055；thr=1，输入 x=[2,0,0.5,0.6]：
      t0: v = 0 + 0 + 2*inc = 1.2642 → 发放, v→0
      t1: v = 0 → 不发放, v=0
      t2: v = 0.5*inc = 0.31606 → 不发放, v=0.31606
      t3: v = 0.31606*a + 0.6*inc → 不发放
    """
    graph = _lif_case(1.0, None)
    xs = np.array([2.0, 0.0, 0.5, 0.6], dtype=np.float32)
    rec = run_reference(graph, {"input": xs}, steps=4, probes=["lif", "output"])
    spikes = rec["output"]["output"].reshape(-1)
    v = rec["lif"]["v"].reshape(-1) if "lif" in rec else None
    np.testing.assert_array_equal(spikes, [1.0, 0.0, 0.0, 0.0])
    decay32 = np.float32(np.exp(-1.0))
    inc32 = np.float32(-np.expm1(np.float64(-1.0)))
    t2 = np.float32(np.float32(0.5) * inc32)
    t3 = np.float32(t2 * decay32 + np.float32(0.6) * inc32)
    expect_v = [np.float32(0.0), np.float32(0.0), t2, t3]
    assert v is not None
    np.testing.assert_array_equal(v, np.array(expect_v, dtype=np.float32))


def test_input_unscaled_negative_control():
    """阴性对照（input-unscaled）：NIR 方程 tau*v' = (v_leak-v) + R*I，
    精确解输入项必须乘 (1-a)。

    tau=dt=0.1、x=2、v_leak=0：正确 v = 2*(1-e^-1) = 1.2642；
    若实现漏乘 (1-a)（旧 bug），v = 2.0——本断言必须翻红。
    """
    li = nir.LI(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
    )
    xs = np.array([2.0], dtype=np.float32)
    rec = run_reference(seq_graph(li), {"input": xs}, steps=1, probes=["li", "output"])
    v = rec["li"]["v"].reshape(-1)[0]
    inc32 = np.float32(-np.expm1(np.float64(-1.0)))
    expect = np.float32(np.float32(2.0) * inc32)
    assert v == expect, f"v 应为精确解 2*(1-a)={expect}，得到 {v}"
    assert v != np.float32(2.0), "漏乘 (1-a) 的旧实现会把 v 跑成 2.0"


def test_lif_strict_threshold_negative_control():
    """阴性对照：v 恰好等于阈值不发放（严格大于）。

    构造 v_leak = v_threshold = 1、x=0：膜电位恒等于 1.0。
    若实现误用 >=，t0 就会发放，断言翻红。
    """
    lif = nir.LIF(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([1.0], dtype=np.float32),
        v_threshold=np.array([1.0], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    rec = run_reference(seq_graph(lif), {"input": np.zeros(1, np.float32)},
                        steps=1, probes=["lif", "output"])
    spikes = rec["output"]["output"].reshape(-1)
    assert spikes[0] == 0.0, "v==threshold 不应发放（严格大于语义）"


def test_lif_hard_reset_pinned_negative_control():
    """硬复位对照：持续大输入时 v 恒等于 v_reset（0.5），不累积。

    若实现漏了复位（bug），v 会累积 2,2+2,…，断言翻红。
    阴性对照本体：同参数的 LI（无阈值不复位）必须累积——证明
    "复位"这个差异是断言真正卡住的量。
    """
    xs = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    lif = nir.LIF(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([1.0], dtype=np.float32),
        v_reset=np.array([0.5], dtype=np.float32),
    )
    rec = run_reference(seq_graph(lif), {"input": xs}, steps=4, probes=["lif", "output"])
    v = rec["lif"]["v"].reshape(-1)
    np.testing.assert_array_equal(v, np.full(4, 0.5, dtype=np.float32))
    assert np.array_equal(rec["output"]["output"].reshape(-1),
                          np.ones(4, dtype=np.float32))

    # 阴性对照：LI 同输入必须累积（v 全等 0.5 会翻红）
    li = nir.LI(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
    )
    rec_li = run_reference(
        seq_graph(li), {"input": xs}, steps=4, probes=["li", "output"]
    )
    v_li = rec_li["li"]["v"].reshape(-1)
    decay32 = np.float32(np.exp(-1.0))
    inc32 = np.float32(-np.expm1(np.float64(-1.0)))
    e0 = np.float32(np.float32(2.0) * inc32)
    e1 = np.float32(e0 * decay32 + np.float32(2.0) * inc32)
    e2 = np.float32(e1 * decay32 + np.float32(2.0) * inc32)
    e3 = np.float32(e2 * decay32 + np.float32(2.0) * inc32)
    np.testing.assert_array_equal(v_li, np.array([e0, e1, e2, e3], dtype=np.float32))
    assert not np.array_equal(v_li, np.full(4, 0.5, dtype=np.float32))


def test_li_leak_hand_computed():
    """LI 带漏电手算（初始 v = v_leak = 1）：v = 1 + (v-1)*a + x*inc。

    a = e^-1，inc = 1-a；输入 x=[2.0, 0.0]：
      t0: v = 1 + 0*a + 2*inc = 2.2642
      t1: v = 1 + (t0-1)*a + 0 = 1.4652
    （初始 v 取 v_leak 是冻结约定；x=0 的第二步专门考漏电项。）
    """
    li = nir.LI(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([1.0], dtype=np.float32),
    )
    graph = seq_graph(li)
    xs = np.array([2.0, 0.0], dtype=np.float32)
    rec = run_reference(graph, {"input": xs}, steps=2)
    v = rec["li"]["v"].reshape(-1) if "li" in rec else rec["output"]["output"].reshape(-1)
    d = np.float32(np.exp(-1.0))
    inc = np.float32(-np.expm1(np.float64(-1.0)))
    t0 = np.float32(np.float32(1.0) + np.float32(2.0) * inc)
    t1 = np.float32(np.float32(1.0) + (t0 - np.float32(1.0)) * d)
    np.testing.assert_array_equal(v, np.array([t0, t1], dtype=np.float32))


# ---------------------------------------------------------------- 回边一步延迟

def _lif_params(threshold: float):
    return nir.LIF(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([threshold], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )


def _recurrent_lif(threshold: float):
    """input→lif→output，外加 lif→lif 回边（自环）。

    回边语义：lif 本步输入 = input_t + spike_{t-1}（第 0 步回边读 0）。
    """
    graph = seq_graph(_lif_params(threshold))
    lif_key = [k for k, n in graph.nodes.items() if isinstance(n, nir.LIF)][0]
    graph.edges.append((lif_key, lif_key))
    return graph


def test_back_edge_one_step_delay():
    """回边读上一步输出（手算，阈值 1.2，恒定输入 x=1.6）。

    a = e^-1，inc = 1-a；回边把"上一步的发放"加进本步输入：
      t0: v = 1.6*inc = 1.0114          < 1.2 → 不发放, v=1.0114；回边 0
      t1: v = 1.0114*a + 1.6*inc = 1.3835 > 1.2 → 发放, v→0；回边 1
      t2: v = 0*a + (1.6+1)*inc = 1.6435 > 1.2 → 发放, v→0
      t3: v = 2.6*inc → 发放, v→0
    阴性对照：去掉自环后 t2 不发放（v = 1.6*inc = 1.0114 < 1.2）——
    若两条曲线相同，说明回边没生效，本测试没有区分度。
    """
    xs = np.full(4, 1.6, dtype=np.float32)
    inc = np.float32(-np.expm1(np.float64(-1.0)))
    a = np.float32(np.exp(-1.0))
    v_t0 = np.float32(np.float32(1.6) * inc)
    v_t1_pre = np.float32(v_t0 * a + np.float32(1.6) * inc)  # 1.3835 > 1.2
    assert v_t0 < np.float32(1.2) and v_t1_pre > np.float32(1.2)  # 手算自检
    rec = run_reference(
        _recurrent_lif(1.2), {"input": xs}, steps=4, probes=["lif", "output"]
    )
    spikes = rec["output"]["output"].reshape(-1)
    v = rec["lif"]["v"].reshape(-1)
    np.testing.assert_array_equal(spikes, [0.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(
        v, np.array([v_t0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    # 阴性对照：同参数、无自环 → t2 不发放、v 回到 1.6*inc
    rec_noback = run_reference(
        seq_graph(_lif_params(1.2)), {"input": xs}, steps=4, probes=["lif", "output"]
    )
    spikes_noback = rec_noback["output"]["output"].reshape(-1)
    v_noback = rec_noback["lif"]["v"].reshape(-1)
    np.testing.assert_array_equal(spikes_noback, [0.0, 1.0, 0.0, 1.0])
    np.testing.assert_array_equal(
        v_noback,
        np.array([v_t0, 0.0, v_t0, 0.0], dtype=np.float32),
    )
    assert not np.array_equal(spikes, spikes_noback)  # 回边确实改变结果


# ---------------------------------------------------------------- Delay 环形缓冲

def test_delay_ring_buffer():
    """delay=dt → 延迟 1 步：y[t] = x[t-1]，y[0]=0。

    阴性对照：delay=2*dt 时 y[1] 必须是 0（而不是 x[0]），证明步数真的
    来自 round(delay/dt) 而不是固定 1。
    """
    for steps_expected, expect in ((1, [0.0, 1.0, 0.0, 1.0]), (2, [0.0, 0.0, 1.0, 0.0])):
        delay = nir.Delay(delay=np.array([steps_expected * DT], dtype=np.float32))
        graph = seq_graph(delay)
        xs = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        rec = run_reference(graph, {"input": xs}, steps=4, dt=DT)
        got = rec["output"]["output"].reshape(-1)
        np.testing.assert_array_equal(got, np.array(expect, dtype=np.float32),
                                      err_msg=f"delay={steps_expected} 步")


def test_delay_elementwise_and_rounding():
    """逐元素延迟 + 舍入：delay=[0.4*dt, 1.6*dt] → 步数 [0, 2]。

    注意不用 0.5/1.5 这种临界值：float32 存储的 0.5*dt 与 dt 相除会得到
    0.500000007，rint 直接进位成 1——选离半步远的值，考的是"逐元素各延迟
    各的"这个语义本身。
    """
    delay = nir.Delay(delay=np.array([0.4, 1.6], dtype=np.float32) * DT)
    graph = seq_graph(delay)
    # 输入神经元 0：脉冲序列 [1,1,0,0]；神经元 1：[1,0,0,0]
    xs = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    rec = run_reference(graph, {"input": xs}, steps=4, dt=DT)
    got = rec["output"]["output"].reshape(4, 2)
    # 元素 0（0 步延迟）直通；元素 1 延迟 2 步
    np.testing.assert_array_equal(
        got, np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    )


# ---------------------------------------------------------------- 多输入求和

def test_multi_input_sum():
    """两个 Input 汇到同一 LIF：x = a+b（手算单步）。"""
    lif = nir.LIF(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([1.5], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    a = nir.Input(input_type={"input": np.array([1])})
    b = nir.Input(input_type={"input": np.array([1])})
    out = nir.Output(output_type={"output": np.array([1])})
    graph = nir.NIRGraph(
        nodes={"a": a, "b": b, "lif": lif, "output": out},
        edges=[("a", "lif"), ("b", "lif"), ("lif", "output")],
    )
    rec = run_reference(
        graph, {"a": np.array([0.7], dtype=np.float32),
                "b": np.array([0.6], dtype=np.float32)},
        steps=1,
    )
    # 精确解输入乘 (1-a)：求和 v = 1.3*inc = 0.8218；阈值 1.5 下不发放。
    # 阴性对照：若实现漏求和（只取一条边），单边 v = 0.7*inc/0.6*inc 更小，
    # 也 < 1.5，区分不开；改阈值 0.7：求和 0.8218 > 0.7 发放，
    # 单边 0.4425/0.3793 都不发放 → 能区分。
    assert rec["output"]["output"].reshape(-1)[0] == 0.0

    lif2 = nir.LIF(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([0.7], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    graph.nodes["lif"] = lif2
    rec2 = run_reference(
        graph, {"a": np.array([0.7], dtype=np.float32),
                "b": np.array([0.6], dtype=np.float32)},
        steps=1,
    )
    assert rec2["output"]["output"].reshape(-1)[0] == 1.0  # 只有求和才过线


# ---------------------------------------------------------------- Conv / Pool 手算

def test_conv_same_padding_shape_and_value():
    """Conv1d 'same'：n=5, k=3, stride=2, dilation=1（torch/JS 语义）。

    总填充 = 1*(3-1) = 2，左 1 右 1；输出 = ceil(5/2) = 3。
    padded = [0, x0, x1, x2, x3, x4, 0]；y[i] = Σ_k W[k]·padded[i*2 + k]。
    核 [1,0,0]：y = [padded[0], padded[2], padded[4]] = [0, x1, x3] = [0,2,4]。
    注意：nir 自己的 'same'+stride>1 推断把输出长度记成 n（5），与冻结约定
    （ceil(n/stride)=3）不一致——这里按冻结约定手写形状、type_check=False
    构造，避免 nir 的推断把图卡掉。
    阴性对照：padding 当 0 处理时 y=[x0,x2,x4]=[1,3,5]，逐项不同。
    """
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    conv = nir.Conv1d(
        input_shape=5,
        weight=np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32),  # (1,1,3)
        stride=2, padding="same", dilation=1, groups=1,
        bias=np.array([0.0], dtype=np.float32),
    )
    conv.output_type = {"output": np.array([1, 3])}  # 冻结约定：ceil(5/2)=3
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1, 5])}),
            "conv": conv,
            "output": nir.Output(output_type={"output": np.array([1, 3])}),
        },
        edges=[("input", "conv"), ("conv", "output")],
        type_check=False,
    )
    rec = run_reference(graph, {"input": x.reshape(1, 5)}, steps=1)
    y = rec["output"]["output"].reshape(-1)
    np.testing.assert_array_equal(y, np.array([0.0, 2.0, 4.0], dtype=np.float32))


def test_avgpool_zero_padding_counted():
    """AvgPool2d 填充按零计入（torch 语义）：2x2 图、kernel 2x2、stride 2、padding 1。

    padded = [[0,0,0,0],[0,2,2,0],[0,2,2,0],[0,0,0,0]]；输出 (2,2)，每个窗口
    恰含一个 2 和三个 0 → avg = 2/4 = 0.5（零计入平均）。
    阴性对照：若除数只算有效元素，会是 2.0，断言翻红。
    注意：nir 自己的池化形状推断与我们的一致（(1,2,2)），但 Output 节点的
    形状要手写对，图用 type_check=False 构造以免构造期拦截。
    """
    x = np.array([[2.0, 2.0], [2.0, 2.0]], dtype=np.float32)
    pool = nir.AvgPool2d(
        kernel_size=np.array([2, 2]), stride=np.array([2, 2]),
        padding=np.array([1, 1]),
    )
    inp = nir.Input(input_type={"input": np.array([1, 2, 2])})
    out = nir.Output(output_type={"output": np.array([1, 2, 2])})
    graph = nir.NIRGraph(
        nodes={"input": inp, "pool": pool, "output": out},
        edges=[("input", "pool"), ("pool", "output")],
        type_check=False,
    )
    rec = run_reference(graph, {"input": x.reshape(-1)}, steps=1)
    y = rec["output"]["output"].reshape(1, 2, 2)
    np.testing.assert_allclose(y, np.full((1, 2, 2), 0.5, dtype=np.float32),
                               rtol=0, atol=1e-6)
    assert not np.allclose(y, np.full((1, 2, 2), 2.0, dtype=np.float32))


# ---------------------------------------------------------------- float32 约定

def test_float32_decay_convention_bitwise():
    """衰减/输入权重 float64 算完转 float32，再全程 float32——逐位对齐。

    用 tau=1.0、dt=1e-3 的 LI 对照同样约定的手算：
    a = float32(exp(-0.001))，inc = float32(-expm1(-0.001))；
    v0 = float32(x*inc)；v1 = float32(v0*a + x*inc)。
    若实现用 float64 全程或 float32 全程算 exp/expm1，此处会差 1 ulp 以上。
    """
    tau = 1.0
    dt = 1e-3
    li = nir.LI(
        tau=np.array([tau], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
    )
    xs = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    rec = run_reference(seq_graph(li), {"input": xs}, steps=3, dt=dt, probes=["li", "output"])
    v = rec["li"]["v"].reshape(-1)
    a64 = np.exp(np.float64(-dt) / np.float64(tau))
    decay32 = np.float32(a64)
    inc32 = np.float32(-np.expm1(np.float64(-dt) / np.float64(tau)))
    v0 = np.float32(np.float32(1.0) * inc32)
    v1 = np.float32(v0 * decay32 + np.float32(1.0) * inc32)
    v2 = np.float32(v1 * decay32 + np.float32(1.0) * inc32)
    np.testing.assert_array_equal(v, np.array([v0, v1, v2], dtype=np.float32))
    # 区分力自检：漏乘 (1-a) 的旧实现第一步是 1.0，与新公式第一步 inc 差 3 个量级
    assert abs(float(v0) - 1.0) > 1e-3


# ---------------------------------------------------------------- check 静态校验

def test_check_reports_unimplemented_type():
    """reference 实现了全部可序列化 NIR 类型——阴性对照必须用"未知类型"。

    造一个不在 reference 类型表里的假节点（模拟未来 NIR 新增类型），
    check 必须报 unsupported 且 ok=False。
    阴性对照：同一张图换成支持的 Linear 类型必须全过。
    """
    fake = object.__new__(nir.NIRNode)
    fake.input_type = {"input": np.array([2])}
    fake.output_type = {"output": np.array([2])}
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "fake": fake,
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "fake"), ("fake", "output")],
        type_check=False,
    )
    result = ReferenceBackend().check(graph)
    assert result.ok is False
    assert result.unsupported[0].type == "NIRNode"
    # 阴性对照：换成支持类型必须全过
    ok_graph = seq_graph(
        nir.Linear(weight=np.ones((2, 2), dtype=np.float32))
    )
    assert ReferenceBackend().check(ok_graph).ok is True


def test_check_reports_shape_mismatch():
    """参数形状与输入不一致 → 形状不匹配。

    构造合法 LIF 后把 r 改成错误形状（nir 构造期的断言会先拦一道，
    这里考的是 reference 自己的 check 也要能拦住绕过构造期的坏数据）。
    阴性对照：形状合法的同图必须全过。
    """
    lif = nir.LIF(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([1.0], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    lif.r = np.array([1.0, 1.0], dtype=np.float32)  # 事后造坏
    graph = seq_graph(lif)
    result = ReferenceBackend().check(graph)
    assert result.ok is False
    assert any("形状不匹配" in u.reason for u in result.unsupported)
    # 阴性对照：合法形状的同图全过
    good = nir.LIF(
        tau=np.array([DT], dtype=np.float32),
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([1.0], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    assert ReferenceBackend().check(seq_graph(good)).ok is True
