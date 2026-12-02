"""NWB 导出（桥 2 服务端）用例：/export-nwb 契约与 NWB 文件结构。

判据（跑前写死）：
- 200 响应是合法 NWB：pynwb.validate 零错误，NWBHDF5IO 读回成功；
- units 数 = 发放型探针节点（记录带 v/spikes 观测量）的神经元总数；
- 每 unit spike_times 行内升序、个数 == spike_times_index 差分、firing_rate ==
  个数/时长（相对容差 1e-9）；
- spike 时刻与 /run 的 output>0.5·dt 逐位一致（同请求体两条路径同源）；
- probes 缺省与 /run 一致（全部 Output 节点）；Output 直通记录不带 v/spikes
  观测量，此时无发放型节点 → 400 no-units（行为明确，报错文案指路 probes）；
- 文件结构逐字段对上前端 session.js/dynamicTable.js 的读取约定（root 字符串
  数据集、/units 组、colnames 属性、扁平 spike_times + 累积 spike_times_index）。

阴性对照（P60，跑一次证明断言会红，不留测试用例——执行记录见文件尾注释）：
阈值 0.5 改 2.0、或 dt 改错，上面"与 /run 逐位一致"和 firing_rate 断言必须翻红。
"""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest

import nir

from conftest import (
    b64_f32,
    f32_b64,
    sample_run_payload,
)

import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# pynwb 只在 dev 依赖组里（validate/read 验证用）；缺失时整文件跳过
pynwb = pytest.importorskip("pynwb")

SAMPLE_DT = 1e-3
# sample.nir：input(4) -> hidden Linear -> lif(8) -> readout -> output(2)；
# 常量 8.0 输入下 lif 逐神经元发放数（判据跑前写死，reference 语义确定性）
SAMPLE_CONST_INPUT = 8.0
SAMPLE_STEPS = 400


def _const_payload(sample_graph_bytes: str, **overrides):
    """sample.nir 的 /export-nwb 请求体：常量输入保证 lif 有确定性发放。"""
    data = np.full((1, SAMPLE_STEPS, 4), SAMPLE_CONST_INPUT, dtype=np.float32)
    payload = {
        "nir": sample_graph_bytes,
        "backend": "reference",
        "dt": SAMPLE_DT,
        "steps": SAMPLE_STEPS,
        "inputs": {"input": f32_b64(data)},
        "probes": ["lif", "output"],
    }
    payload.update(overrides)
    return payload


def _validate_and_read(blob: bytes, tmpdir: str):
    """落临时盘 -> pynwb.validate（零错误）-> NWBHDF5IO 读回并返回 NWBFile。"""
    path = os.path.join(tmpdir, "export.nwb")
    with open(path, "wb") as f:
        f.write(blob)
    with pynwb.NWBHDF5IO(path, "r") as iow:
        errors = pynwb.validate(io=iow)
        assert errors == [], f"pynwb.validate 有错误: {errors}"
        nwbfile = iow.read()
        # 在 IO 未关闭的上下文里把需要的读数拷出来（懒加载列在关闭前取齐）。
        # pynwb 对 ragged 列（spike_times）返回逐行数组列表，扁平数组与累积索引
        # 由行列表现算（本身就是一次 ragged 语义核对）。
        units = nwbfile.units
        rows = [np.asarray(row, dtype=np.float64) for row in units["spike_times"][:]]
        index = np.cumsum([len(r) for r in rows]).astype(np.int64) if rows else np.zeros(0, np.int64)
        snapshot = {
            "n": len(units.id[:]),
            "ids": np.array(units.id[:]),
            "colnames": list(units.colnames),
            "source_node": [str(x) for x in units["source_node"][:]],
            "source_index": np.array(units["source_index"][:]),
            "unit_name": [str(x) for x in units["unit_name"][:]],
            "unit_type": [str(x) for x in units["unit_type"][:]],
            "firing_rate": np.array(units["firing_rate"][:]),
            "spike_rows": rows,
            "spike_times": np.concatenate(rows) if rows else np.zeros(0),
            "spike_times_index": index,
            "description": str(units.description),
        }
        return snapshot


# ---------------------------------------------------------------- 200 主路径

def test_export_nwb_valid_and_self_consistent(client, sample_graph_bytes, tmp_path):
    """/export-nwb 200：validate 零错误 + units 自洽（发放型只有 lif，8 个单元）。"""
    payload = _const_payload(sample_graph_bytes)
    r = client.post("/export-nwb", json_payload=payload)
    assert r.status == 200, r.json()
    assert r.headers.get("content-type", "").startswith("application/x-nwb")
    blob = r.content
    assert len(blob) > 0
    assert bytes(blob[:8]) == b"\x89HDF\r\n\x1a\n"  # HDF5 魔数

    snap = _validate_and_read(blob, str(tmp_path))
    # 发放型节点只有 lif（带 v+spikes 观测量）；output 直通记录不写为单元
    assert snap["n"] == 8
    assert snap["source_node"] == ["lif"] * 8
    assert list(snap["source_index"]) == list(range(8))
    assert snap["unit_name"] == [f"lif[{i}]" for i in range(8)]
    assert set(snap["unit_type"]) == {"spikes"}
    for col in ("spike_times", "electrode_group",
                "electrode_group_name", "firing_rate", "unit_name", "unit_type",
                "source_node", "source_index"):
        assert col in snap["colnames"], col
    # hdmf 约定：索引列与数据列配对、不进 colnames（与 pynwb 写出的文件同款）
    assert "spike_times_index" not in snap["colnames"]

    # 逐 unit 自洽：升序、个数 == index 差分、firing_rate == 个数/时长
    counts = np.diff(np.concatenate([[0], snap["spike_times_index"]]))
    for row in range(snap["n"]):
        lo = snap["spike_times_index"][row - 1] if row else 0
        hi = snap["spike_times_index"][row]
        times = snap["spike_times"][lo:hi]
        assert np.all(np.diff(times) > 0), f"unit {row} 行内不升序"
        assert counts[row] == len(times)
        expect_rate = len(times) / (SAMPLE_STEPS * SAMPLE_DT)
        assert snap["firing_rate"][row] == pytest.approx(expect_rate, rel=1e-9)
    # 常量 8.0 输入下 lif 的发放数（判据写死：reference 语义 + 固定输入，逐单元确定性）
    assert counts.tolist() == [14, 0, 0, 0, 16, 0, 30, 0]


def test_export_nwb_spikes_bitwise_match_run(client, sample_graph_bytes, tmp_path):
    """同一请求体下，NWB 里的 spike 时刻与 /run output>0.5·dt 逐位一致。"""
    payload = _const_payload(sample_graph_bytes)
    r_run = client.post("/run", json_payload=payload)
    assert r_run.status == 200
    lif_out = b64_f32(r_run.json()["records"]["lif"]["output"]).reshape(
        1, SAMPLE_STEPS, 8
    )

    r = client.post("/export-nwb", json_payload=payload)
    assert r.status == 200
    snap = _validate_and_read(r.content, str(tmp_path))
    index = snap["spike_times_index"]
    for row in range(snap["n"]):
        lo = index[row - 1] if row else 0
        got = snap["spike_times"][lo:index[row]]
        expect = np.flatnonzero(lif_out[0, :, row] > 0.5).astype(np.float64) * SAMPLE_DT
        assert np.array_equal(got, expect), f"unit {row} 时刻与 /run 不一致"


def test_export_nwb_units_exclude_non_spiking_probes(client, sample_graph_bytes, tmp_path):
    """probes=["*"] 时线性/Input/Output 节点不写为单元，只有 lif 进表。"""
    payload = _const_payload(sample_graph_bytes, probes=["*"])
    r = client.post("/export-nwb", json_payload=payload)
    assert r.status == 200
    snap = _validate_and_read(r.content, str(tmp_path))
    assert set(snap["source_node"]) == {"lif"}
    assert snap["n"] == 8


# ---------------------------------------------------------------- 缺省 probes

def test_export_nwb_default_probes_no_units_400(client, sample_graph_bytes):
    """probes 缺省（与 /run 一致 = Output 节点）：直通记录无发放型节点 → 400 no-units。

    行为明确：报错文案指路显式 probes（如 ["*"]）。
    """
    payload = sample_run_payload(sample_graph_bytes, "reference", steps=20)
    payload.pop("probes", None)  # sample_run_payload 本就不带 probes
    r = client.post("/export-nwb", json_payload=payload)
    assert r.status == 400
    body = r.json()
    assert body["error"]["code"] == "no-units"
    assert "probes" in body["error"]["message"]


# ---------------------------------------------------------------- 错误路径

def test_export_nwb_bad_token_401(client, sample_graph_bytes):
    payload = _const_payload(sample_graph_bytes)
    r = client.post("/export-nwb", json_payload=payload, auth="none")
    assert r.status == 401
    assert r.json()["error"]["code"] == "unauthorized"
    r = client.post("/export-nwb", json_payload=payload, auth="wrong")
    assert r.status == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_export_nwb_unrunnable_node_400_with_code(client):
    """/export-nwb 的节点级 400：节点跑不动（LIF tau<=0，参数不被支持）→ 400 且带 code。

    说明：reference 后端对 nir 1.0.8 全部公开节点类型都有实现（见 reference.py
    头注），HTTP 边界上不存在"类型不支持"的节点；节点级失败用参数不被支持触发。
    """
    lif = nir.LIF(
        tau=np.array([-0.02], dtype=np.float32),  # tau 必须为正：run 阶段 400
        r=np.array([1.0], dtype=np.float32),
        v_leak=np.array([0.0], dtype=np.float32),
        v_threshold=np.array([1.0], dtype=np.float32),
        v_reset=np.array([0.0], dtype=np.float32),
    )
    buf = io.BytesIO()
    nir.write(buf, nir.NIRGraph.from_list(lif))
    payload = {
        "nir": base64.b64encode(buf.getvalue()).decode("ascii"),
        "backend": "reference",
        "dt": 1e-3,
        "steps": 5,
        "inputs": {"input": f32_b64(np.zeros((1, 5, 1), dtype=np.float32))},
    }
    r = client.post("/export-nwb", json_payload=payload)
    assert r.status == 400
    body = r.json()
    assert body["error"]["code"] == "bad-nir"
    assert body["error"]["message"]


def test_export_nwb_unknown_backend_400(client, sample_graph_bytes):
    payload = _const_payload(sample_graph_bytes, backend="no-such")
    r = client.post("/export-nwb", json_payload=payload)
    assert r.status == 400
    assert r.json()["error"]["code"] == "unknown-backend"


# ---------------------------------------------------------------- 前端约定

def test_export_nwb_matches_session_js_conventions(client, sample_graph_bytes):
    """逐字段对上 src/core/nwb/{session,dynamicTable,nwbMeta}.js 的读取约定。

    session.js _open：readMeta.hasUnits 要求 /units 组下同时有 spike_times 与
    spike_times_index；readUnitsTable 要求 spike_times 列解析为"扁平一维数值 +
    累积行末偏移"的 ragged 列；readRootString 先查根属性再查根级字符串数据集。
    """
    import h5py

    payload = _const_payload(sample_graph_bytes)
    r = client.post("/export-nwb", json_payload=payload)
    assert r.status == 200
    with h5py.File(io.BytesIO(r.content), "r") as f:
        # 嗅探（sniff.js）：根级有 /units 与 /general 组
        assert isinstance(f["units"], h5py.Group)
        assert isinstance(f["general"], h5py.Group)
        # nwbMeta.readRootString：根级字符串数据集（str 形态可直接读出）
        for key in ("identifier", "session_description", "session_start_time"):
            v = f[key][()]
            if isinstance(v, bytes):
                v = v.decode("utf-8")
            assert isinstance(v, str) and v, key
        # dynamicTable.readUnitsTable：spike_times + spike_times_index 同时在
        u = f["units"]
        keys = set(u.keys())
        assert {"id", "spike_times", "spike_times_index"} <= keys
        # colnames 属性列出 spike_times（readDynamicTable 按它取列）
        colnames = [x.decode() if isinstance(x, bytes) else str(x) for x in u.attrs["colnames"]]
        assert "spike_times" in colnames
        # colnames = 数据列全集（id 与配对索引列 spike_times_index 不进 colnames；
        # source_index 是数据列，虽以 _index 结尾但属于 colnames）
        assert set(colnames) == keys - {"id", "spike_times_index"}
        # spike_times：一维数值（ragged 本体）；index：一维无符号整型（累积行末偏移）
        st, ix = u["spike_times"], u["spike_times_index"]
        assert st.ndim == 1 and st.dtype == np.float64
        assert ix.ndim == 1 and ix.dtype.kind == "u"
        n = ix.shape[0]
        assert st.shape[0] == int(ix[-1])
        # 行数与 id 一致；index 累积不减
        assert u["id"].shape[0] == n
        vals = ix[:]
        assert np.all(np.diff(vals.astype(np.int64)) >= 0)
        # electrode_group 列是指向 general/extracellular_ephys 下组的 object reference
        eg_ds = u["electrode_group"]
        assert eg_ds.dtype == h5py.ref_dtype
        target = f[eg_ds[0]]
        assert "general/extracellular_ephys/" in target.name
        # 来源表与 NIR 图存档
        assert "source_node" in colnames and "source_index" in colnames
        spikevis = f["general/spikevis"]
        nir_b64 = spikevis["nir"][()]
        if isinstance(nir_b64, bytes):
            nir_b64 = nir_b64.decode("ascii")
        assert bytes(base64.b64decode(nir_b64)[:8]) == b"\x89HDF\r\n\x1a\n"
        info = json.loads(spikevis["export"][()])
        assert info["backend"] == "reference"
        assert info["dt_effective_s"] == pytest.approx(SAMPLE_DT)
        assert info["n_units"] == n


# ---------------------------------------------------------------- 落样例文件

def _build_sample_chain_graph() -> nir.NIRGraph:
    """sample_chain 模型（与 test/sim/gen_sim_models.py 同构，权重种子固定）：
    Input(4) -> Linear(8,4) -> LIF(8) -> Linear(2,8) -> Output。"""
    rng = np.random.default_rng(20261129)
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([4])}),
            "hidden": nir.Linear(
                weight=rng.uniform(0.10, 0.25, (8, 4)).astype(np.float32)
            ),
            "lif": nir.LIF(
                tau=np.full(8, 0.02, np.float32),
                r=np.ones(8, np.float32),
                v_leak=np.zeros(8, np.float32),
                v_threshold=np.ones(8, np.float32),
                v_reset=np.zeros(8, np.float32),
            ),
            "readout": nir.Linear(
                weight=rng.uniform(0.05, 0.15, (2, 8)).astype(np.float32)
            ),
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "hidden"), ("hidden", "lif"), ("lif", "readout"),
               ("readout", "output")],
    )


def test_write_sample_chain_fixture(client, tmp_path):
    """生成前端联调样例：sample_chain 模型 + 泊松输入 + reference 后端。

    判据（跑前写死）：8 个 lif 单元全部有发放（固定种子输入下 400–700 个/单元），
    文件过 pynwb.validate，落到 server/tests/output/（gitignored）。
    """
    graph = _build_sample_chain_graph()
    buf = io.BytesIO()
    nir.write(buf, graph)
    nir_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    steps, dt = 2000, 1e-3
    rng = np.random.default_rng(20261130)
    p = min(500.0 * dt, 1.0)
    spikes = (rng.random((steps, 4)) < p).astype(np.float32) * 20.0
    payload = {
        "nir": nir_b64,
        "backend": "reference",
        "dt": dt,
        "steps": steps,
        "inputs": {"input": f32_b64(spikes.reshape(1, steps, 4))},
        "probes": ["*"],
    }
    r = client.post("/export-nwb", json_payload=payload)
    assert r.status == 200, r.json()
    snap = _validate_and_read(r.content, str(tmp_path))
    assert snap["n"] == 8
    counts = np.diff(np.concatenate([[0], snap["spike_times_index"]]))
    assert np.all(counts >= 400) and np.all(counts <= 700), counts.tolist()

    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sample_chain_poisson_reference.nwb"), "wb") as f:
        f.write(r.content)


# ---------------------------------------------------------------- build 直测

def test_build_nwb_bytes_t0_and_dt(tmp_path):
    """build_nwb_bytes 直测：t0 偏移平移时刻；不同 dt 决定时刻轴与 firing_rate 分母。"""
    from spikevis_server.nwb_export import build_nwb_bytes

    out = np.zeros((1, 10, 2), dtype=np.float32)
    out[0, 3, 0] = 1.0
    out[0, 7, 0] = 1.0  # 神经元 0 在步 3、7 发放；神经元 1 沉默
    records = {"a": {"output": out, "v": out, "spikes": out}}

    blob = build_nwb_bytes(
        records, 1e-3, None, None,
        {"backend": "test", "t0": 0.5},
    )
    snap = _validate_and_read(blob, str(tmp_path))
    assert snap["n"] == 2
    assert snap["spike_times"][[0, 1]] == pytest.approx([0.503, 0.507], abs=0)
    assert snap["firing_rate"][0] == pytest.approx(2 / (10 * 1e-3), rel=1e-9)
    assert snap["firing_rate"][1] == 0.0

    blob2 = build_nwb_bytes(
        records, 2e-3, None, None,
        {"backend": "test", "t0": 0.0},
    )
    snap2 = _validate_and_read(blob2, str(tmp_path))
    assert snap2["spike_times"][[0, 1]] == pytest.approx([0.006, 0.014], abs=0)
    assert snap2["firing_rate"][0] == pytest.approx(2 / (10 * 2e-3), rel=1e-9)


def test_build_nwb_bytes_no_units_raises():
    """记录里只有不带 v/spikes 观测量的节点 → APIError 400 no-units。"""
    from spikevis_server.nwb_export import build_nwb_bytes
    from spikevis_server.errors import APIError

    records = {"linear": {"output": np.ones((1, 5, 3), dtype=np.float32)}}
    with pytest.raises(APIError) as excinfo:
        build_nwb_bytes(records, 1e-3, None, None, {"backend": "test"})
    assert excinfo.value.code == "no-units"
    assert excinfo.value.status == 400


# ---------------------------------------------------------------- 阴性对照（P60）
#
# 跑一次证明上面 test_export_nwb_spikes_bitwise_match_run / self_consistent 的
# 断言会红，不留测试用例。执行记录（2026-12-01，reference + sample 常量 8.0 输入，
# 400 步，实际基线 counts == [14, 0, 0, 0, 16, 0, 30, 0]）：
#   1) SPIKE_THRESHOLD 0.5 -> 2.0：lif 输出是 0/1 脉冲，counts 变 [0,0,0,0,0,0,0,0]
#      —— 判据 counts == [14,0,0,0,16,0,30,0] 与时刻逐位断言都翻红（实测）。
#   2) dt 1e-3 改 2e-3（build 与判据同错）：首单元时刻 [0.052, 0.106, ...] vs 期望
#      [0.026, 0.053, ...]，np.array_equal 翻红；firing_rate 17.5 vs 期望 35.0，
#      rate 断言翻红（实测）。
# 两条都实测翻红后按原样恢复，未改动任何被测代码。
#
# 复跑方式（一次性脚本，不进 pytest）：
#   cd server && uv run python - <<'EOF'
#   （把 SPIKE_THRESHOLD 改成 2.0 / dt 改成 2e-3 重跑 build_nwb_bytes，
#     与上面判据对照，确认断言翻红后恢复原值。）
#   EOF
