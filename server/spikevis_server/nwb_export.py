"""NWB 导出：把一次仿真的脉冲记录写成合法 NWB 2.x 文件的 /units 表（内存 bytes）。

结构是 h5py 手写（BytesIO 进 BytesIO 出，不落盘），逐字段对照过 pynwb 4.2 +
hdmf 6.2 写出的最小 units 文件（探针实测）：
- 根属性 neurodata_type=NWBFile / namespace=core / nwb_version / object_id；
- 根级字符串数据集 identifier / session_description / session_start_time /
  timestamps_reference_time / file_create_date（浏览器端 h5wasm 对属性与数据集
  两种存法都读，这里按 pynwb 的数据集存法写）；
- 空的 acquisition / analysis / processing / stimulus{presentation,templates}
  四个结构组（NWBFile 规范要求的组，validate 对缺失直接报错）；
- /general/devices/<name>（Device）与 /general/extracellular_ephys/<组>
  （ElectrodeGroup，description/location 必填，device 必须是 SoftLink）；
- /units DynamicTable：id（int64，ElementIdentifiers）、ragged 列 spike_times
  （float64 扁平）+ spike_times_index（最小无符号整型，累积行末偏移，带 target
  引用属性）、electrode_group（object reference 指向上面共用的组）。

与任务书字面要求的两处偏离（pynwb.validate 是唯一裁判，缺什么补什么）：
- id 写 int64 而不是字符串数组：NWB DynamicTable 的 id 是 ElementIdentifiers，
  字符串过不了 validate；可读标签放 unit_name 列。
- spike_times_index 写最小无符号整型（uint8/16/32/64 按最大值选）而不是 int32：
  hdmf-common schema 对 VectorIndex 的 dtype 判定按值域取无符号族，int32 被
  validate 拒绝（探针实测）。浏览器端 h5wasm 两种都读。

脉冲判定（冻结约定）：探针记录 output 的值 > 0.5 记一次放电，时刻 = 步号 * dt
(+ meta 里可选的 t0 偏移)。只有"发放型"节点（记录里
带 v 或 spikes 可观测量的）才进 /units；线性/池化/Input/Output 等节点不写为单元。

每个 unit 的来源（来自哪个节点、节点内第几个神经元）写在 /units 的自定义列
source_node / source_index / unit_name；NIR 图本身（.nir 字节的 base64）存一份在
/general/spikevis/nir，导出参数与说明在 /general/spikevis/export（JSON）。
"""

from __future__ import annotations

import datetime
import io
import json
import uuid
from typing import Any, Dict, List, Optional

import h5py
import nir
import numpy as np

from .errors import APIError

# 发放判定阈值（冻结值）：output 严格大于该值记一次放电（0/1 脉冲约定）
SPIKE_THRESHOLD = 0.5

# 所有 unit 共用的 electrode group 名（给每个 unit 一个组或共用一组，这里共用）
ELECTRODE_GROUP_NAME = "spikevis-units"

# UTF-8 变长字符串 dtype（与 pynwb 写出的根级数据集同款，h5wasm 直接读出 str）
_STR = h5py.string_dtype(encoding="utf-8")

# /units 的 colnames 属性清单（数据列，不含 spike_times_index——hdmf 约定索引列
# 与数据列配对、不进 colnames；组内数据集仍含 spike_times_index，前端靠组 keys 判定）
_UNIT_COLNAMES = [
    "electrode_group_name",
    "source_node",
    "source_index",
    "unit_name",
    "unit_type",
    "firing_rate",
    "waveform_mean",
    "waveform_sd",
    "waveform_rate",
    "spike_times",
    "electrode_group",
]


def _uint_dtype(max_value: int):
    """VectorIndex 的 dtype 按值域取最小无符号整型（hdmf 的写法；int32 被 validate 拒）。"""
    if max_value < np.iinfo(np.uint8).max:
        return np.uint8
    if max_value < np.iinfo(np.uint16).max:
        return np.uint16
    if max_value < np.iinfo(np.uint32).max:
        return np.uint32
    return np.uint64


def _node_type(graph: Optional[nir.NIRGraph], name: str) -> str:
    """图里查节点类型名；子图展平后的点号路径或缺失时回退 '?'。"""
    if graph is not None and name in graph.nodes:
        return type(graph.nodes[name]).__name__
    return "?"


def _effective_dt(dt: float, meta: Dict[str, Any]) -> float:
    """时刻轴用的步长：按请求 dt（所有后端均已按请求步长对齐）。"""
    _ = meta
    return float(dt)


def _collect_units(
    records: Dict[str, Dict[str, np.ndarray]], dt_eff: float, t0: float
) -> List[Dict[str, Any]]:
    """发放型探针记录 -> 每神经元一行 unit 记录。

    发放型 = 记录里带 v 或 spikes 可观测量的节点（后端只对神经元节点给这两类
    可观测量；线性/池化/Input/Output 等自然排除）。脉冲判定：output > 0.5，
    时刻 = 步号 * dt_eff + t0（flatnonzero 升序，行内天然单调）。
    """
    units: List[Dict[str, Any]] = []
    for name, entry in records.items():
        has_v = "v" in entry and entry["v"] is not None
        has_spikes = "spikes" in entry and entry["spikes"] is not None
        if not (has_v or has_spikes):
            continue
        out = np.asarray(entry["output"], dtype=np.float32)
        if out.ndim != 3 or out.shape[0] != 1:
            raise APIError(
                500, "internal",
                f"节点 {name} 的 output 形状不是 (1,T,N)：{tuple(out.shape)}",
            )
        steps_t = int(out.shape[1])
        duration_s = steps_t * dt_eff
        n_neurons = int(out.shape[2])
        for i in range(n_neurons):
            hit = np.flatnonzero(out[0, :, i] > np.float32(SPIKE_THRESHOLD))
            times = hit.astype(np.float64) * dt_eff + t0
            rate = float(len(times)) / duration_s if duration_s > 0 else 0.0
            units.append(
                {
                    "node": str(name),
                    "index": i,
                    "times": times,
                    "rate": float(round(rate, 6)),
                }
            )
    return units


def _write_root(f: h5py.File, meta: Dict[str, Any], backend: str) -> None:
    """根属性 + 根级字符串数据集（identifier/描述/时间，与 pynwb 存法一致）。"""
    f.attrs["neurodata_type"] = "NWBFile"
    f.attrs["namespace"] = "core"
    f.attrs["nwb_version"] = "2.11.0"
    f.attrs["object_id"] = str(uuid.uuid4())
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    identifier = str(meta.get("identifier") or f"spikevis-{uuid.uuid4()}")
    description = str(
        meta.get("session_description")
        or f"Spike network simulation export from spikevis-server (backend: {backend})"
    )
    session_start = str(meta.get("session_start_time") or now)
    f.create_dataset("identifier", data=np.array(identifier, dtype=_STR))
    f.create_dataset("session_description", data=np.array(description, dtype=_STR))
    f.create_dataset("session_start_time", data=np.array(session_start, dtype=_STR))
    f.create_dataset("timestamps_reference_time", data=np.array(session_start, dtype=_STR))
    f.create_dataset("file_create_date", data=np.array([now], dtype=_STR))


def build_nwb_bytes(
    records: Dict[str, Dict[str, np.ndarray]],
    dt: float,
    graph: Optional[nir.NIRGraph],
    inputs: Optional[Dict[str, np.ndarray]],
    meta: Dict[str, Any],
) -> bytes:
    """仿真探针记录 -> 合法 NWB 2.x 文件字节（内存内完成，不落盘）。

    参数：
        records: {节点名: {"output": (1,T,N) float32, "v"/"spikes": 可选}}（/run 原始记录）；
        dt: 请求步长（秒）；
        graph: nir.NIRGraph（节点类型说明用，可为 None）；
        inputs: {Input 节点名: (1,T,N) float32}（写进导出说明，可为 None）；
        meta: 可选键 backend / t0 / notes / nir_b64 / identifier /
            session_description / session_start_time / unit_type。

    返回 NWB 文件字节；记录里没有发放型节点时抛 APIError(400, "no-units")。
    """
    backend = str(meta.get("backend") or "unknown")
    dt_eff = _effective_dt(dt, meta)
    t0 = float(meta.get("t0") or 0.0)
    unit_type = str(meta.get("unit_type") or "spikes")

    units = _collect_units(records, dt_eff, t0)
    if not units:
        raise APIError(
            400,
            "no-units",
            "探针记录里没有发放型节点（只有带 v 或 spikes 观测量的节点写为 unit），"
            "请显式传 probes 包含神经元节点（如 [\"*\"]）",
        )

    n_units = len(units)
    flat = np.ascontiguousarray(
        np.concatenate([u["times"] for u in units]), dtype=np.float64
    )
    index = np.cumsum(np.array([int(u["times"].size) for u in units], dtype=np.int64))
    steps_t = int(next(iter(records.values()))["output"].shape[1]) if records else 0
    duration_s = steps_t * dt_eff

    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        # ---- 根属性与根级字符串数据集 ----
        _write_root(f, meta, backend)

        # ---- NWBFile 规范要求的四个结构组（空）----
        f.create_group("acquisition")
        f.create_group("analysis")
        f.create_group("processing")
        stim = f.create_group("stimulus")
        stim.create_group("presentation")
        stim.create_group("templates")

        # ---- /general：设备 + 共用 electrode group + spikevis 导出说明 ----
        gen = f.create_group("general")
        device = gen.create_group("devices").create_group("spikevis-simulation")
        device.attrs["neurodata_type"] = "Device"
        device.attrs["namespace"] = "core"
        device.attrs["object_id"] = str(uuid.uuid4())
        ece = gen.create_group("extracellular_ephys")
        egroup = ece.create_group(ELECTRODE_GROUP_NAME)
        egroup.attrs["neurodata_type"] = "ElectrodeGroup"
        egroup.attrs["namespace"] = "core"
        egroup.attrs["object_id"] = str(uuid.uuid4())
        egroup.attrs["description"] = "shared group for all simulated spike units"
        egroup.attrs["location"] = "simulated NIR network (virtual probe)"
        egroup["device"] = h5py.SoftLink("/general/devices/spikevis-simulation")

        spikevis = gen.create_group("spikevis")
        nir_b64 = meta.get("nir_b64")
        if isinstance(nir_b64, str) and nir_b64:
            ds = spikevis.create_dataset("nir", data=np.array(nir_b64, dtype=_STR))
            ds.attrs["description"] = (
                "base64 of the .nir file bytes (official NIRGraph HDF5) as submitted to "
                "/export-nwb; decode with base64 then read via the official nir library"
            )
        export_info: Dict[str, Any] = {
            "generator": "spikevis-server nwb_export",
            "backend": backend,
            "dt_requested_s": float(dt),
            "dt_effective_s": dt_eff,
            "t0_s": t0,
            "spike_threshold": SPIKE_THRESHOLD,
            "steps": steps_t,
            "duration_s": float(duration_s),
            "n_units": n_units,
            "n_spikes": int(flat.size),
            "unit_type": unit_type,
            "source_convention": (
                "each unit row is one neuron of one probed spiking node; "
                "source_node = NIR node name, source_index = flattened neuron index "
                "within that node, unit_name = '<source_node>[<source_index>]'; "
                "spike times are steps with output > spike_threshold, at "
                "step_index * dt_effective_s + t0_s"
            ),
            "inputs": {
                str(name): [int(s) for s in np.asarray(arr).shape]
                for name, arr in (inputs or {}).items()
            },
            "node_types": {
                str(name): _node_type(graph, str(name)) for name in records.keys()
            },
            "notes": meta.get("notes"),
        }
        ds = spikevis.create_dataset(
            "export", data=np.array(json.dumps(export_info), dtype=_STR)
        )
        ds.attrs["description"] = "export parameters and provenance as a JSON string"

        # ---- /units：DynamicTable（列清单见 _UNIT_COLNAMES）----
        u = f.create_group("units")
        u.attrs["neurodata_type"] = "Units"
        u.attrs["namespace"] = "core"
        u.attrs["object_id"] = str(uuid.uuid4())
        u.attrs["description"] = (
            "units from a spikevis simulation: one row per neuron of each probed "
            "spiking node (see general/spikevis/export for provenance)"
        )
        u.attrs["colnames"] = np.array(_UNIT_COLNAMES, dtype=_STR)

        def _typed(name: str, desc: str) -> None:
            """给刚建的列数据集补 VectorData 三件套属性（写完数据后调用）。"""
            ds = u[name]
            ds.attrs["neurodata_type"] = "VectorData"
            ds.attrs["namespace"] = "hdmf-common"
            ds.attrs["object_id"] = str(uuid.uuid4())
            ds.attrs["description"] = desc

        # id（ElementIdentifiers：int64；字符串数组过不了 validate，标签在 unit_name）
        ds_id = u.create_dataset("id", data=np.arange(n_units, dtype=np.int64))
        ds_id.attrs["neurodata_type"] = "ElementIdentifiers"
        ds_id.attrs["namespace"] = "hdmf-common"
        ds_id.attrs["object_id"] = str(uuid.uuid4())

        u.create_dataset(
            "electrode_group_name",
            data=np.array([ELECTRODE_GROUP_NAME] * n_units, dtype=_STR),
        )
        _typed(
            "electrode_group_name",
            f"name of the shared electrode group ({ELECTRODE_GROUP_NAME})",
        )
        u.create_dataset(
            "source_node",
            data=np.array([u_["node"] for u_ in units], dtype=_STR),
        )
        _typed("source_node", "NIR node name this unit came from")
        u.create_dataset(
            "source_index",
            data=np.array([u_["index"] for u_ in units], dtype=np.int32),
        )
        _typed("source_index", "flattened neuron index within the source node")
        u.create_dataset(
            "unit_name",
            data=np.array(
                [f"{u_['node']}[{u_['index']}]" for u_ in units], dtype=_STR
            ),
        )
        _typed("unit_name", "readable unit label '<source_node>[<source_index>]'")
        u.create_dataset(
            "unit_type", data=np.array([unit_type] * n_units, dtype=_STR)
        )
        _typed(
            "unit_type", "'spikes' by default; overridable via export meta unit_type"
        )
        u.create_dataset(
            "firing_rate",
            data=np.array([u_["rate"] for u_ in units], dtype=np.float64),
        )
        _typed(
            "firing_rate",
            "mean firing rate in Hz over the simulated window (spike count / duration)",
        )
        # 波形三列：仿真导出没有波形数据，写固定形状零占位
        # （waveform_mean/sd 按 spec 用 float32 二维 (num_units, 1)；waveform_rate
        # 在当前 schema 已移除，这里按自定义列写一维 float32，validate 容忍）
        u.create_dataset(
            "waveform_mean", data=np.zeros((n_units, 1), dtype=np.float32)
        )
        _typed(
            "waveform_mean",
            "placeholder zeros: simulation export carries no waveform data",
        )
        u.create_dataset(
            "waveform_sd", data=np.zeros((n_units, 1), dtype=np.float32)
        )
        _typed(
            "waveform_sd",
            "placeholder zeros: simulation export carries no waveform data",
        )
        u.create_dataset(
            "waveform_rate", data=np.zeros(n_units, dtype=np.float32)
        )
        _typed(
            "waveform_rate",
            "placeholder zeros: simulation export carries no waveform data",
        )

        # ragged 列：spike_times（float64 扁平）+ spike_times_index（累积行末偏移，
        # dtype 按值域取最小无符号整型，hdmf 同款）
        u.create_dataset("spike_times", data=flat, dtype=np.float64)
        _typed(
            "spike_times",
            "spike times for each unit in seconds (flat array, indexed by "
            "spike_times_index; ascending within each unit)",
        )
        ds_ix = u.create_dataset(
            "spike_times_index",
            data=index.astype(_uint_dtype(int(index.max()) if n_units else 0)),
        )
        ds_ix.attrs["neurodata_type"] = "VectorIndex"
        ds_ix.attrs["namespace"] = "hdmf-common"
        ds_ix.attrs["object_id"] = str(uuid.uuid4())
        ds_ix.attrs["description"] = "Index for VectorData 'spike_times'"
        ds_ix.attrs["target"] = u["spike_times"].ref

        # electrode_group：object reference 指向 /general/extracellular_ephys 下共用组
        u.create_dataset(
            "electrode_group",
            data=np.array([egroup.ref for _ in range(n_units)], dtype=h5py.ref_dtype),
            dtype=h5py.ref_dtype,
        )
        _typed(
            "electrode_group",
            "Electrode group that each spike unit came from",
        )

    return buf.getvalue()
