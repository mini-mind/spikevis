"""协议编解码：HTTP JSON 里的二进制载荷 ↔ numpy / NIRGraph。

- float32 小端 base64 ↔ ndarray（.nir 图的字节同理进出）；
- .nir 字节 ↔ nir.NIRGraph：复用官方 nir 的 HDF5 读写，字节走内存缓冲，
  不落盘。
"""

from __future__ import annotations

import base64
import binascii
import io
from typing import Any, Dict

import h5py
import nir
import numpy as np

from .errors import APIError, bad_input, bad_nir, bad_request

# 统一的数据 dtype：float32 小端
F32_DTYPE = np.dtype("<f4")


def ndarray_to_f32_bytes(arr: np.ndarray) -> bytes:
    """ndarray → float32 小端字节。"""
    return np.ascontiguousarray(arr, dtype=F32_DTYPE).tobytes()


def f32_bytes_to_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def decode_b64_f32(payload: Any, where: str) -> np.ndarray:
    """base64(float32 小端字节) → 一维 float32 ndarray。

    payload 必须是 base64 字符串；解码失败或长度不是 4 的倍数都算 bad-input。
    """
    if not isinstance(payload, str):
        raise bad_input(f"{where}: 应为 base64 字符串")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise bad_input(f"{where}: base64 解码失败: {exc}") from exc
    if len(raw) % 4 != 0:
        raise bad_input(
            f"{where}: 字节长度 {len(raw)} 不是 float32 尺寸(4 字节)的整数倍"
        )
    return np.frombuffer(raw, dtype=F32_DTYPE).astype(np.float32, copy=True)


def encode_f32_b64(arr: np.ndarray) -> str:
    """float32 ndarray → base64 字符串（统一小端）。"""
    return f32_bytes_to_b64(ndarray_to_f32_bytes(arr))


def graph_from_bytes(data: bytes) -> nir.NIRGraph:
    """.nir 文件字节 → nir.NIRGraph（内存中完成，不写临时文件）。

    官方 nir.read 只吃路径，这里按它的实现用 h5py 直接读内存缓冲，
    语义与 nir.read(…, type_check=True) 完全一致。
    """
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise bad_nir("nir 字段应为非空的 .nir 文件字节")
    try:
        with h5py.File(io.BytesIO(bytes(data)), "r") as f:
            data_dict = nir.serialization.hdf2dict(f["node"])
            data_dict["type_check"] = True
            graph = nir.dict2NIRNode(data_dict)  # dict2NIRNode 在 nir 顶层（ir 里）
    except APIError:
        raise
    except Exception as exc:  # h5py / nir 的各种解析错误统一归 bad-nir
        raise bad_nir(f".nir 解析失败: {type(exc).__name__}: {exc}") from exc
    if not isinstance(graph, nir.NIRGraph):
        raise bad_nir(f"期望顶层是 NIRGraph，得到 {type(graph).__name__}")
    return graph


def graph_to_bytes(graph: nir.NIRGraph) -> bytes:
    """nir.NIRGraph → .nir 文件字节（官方 nir.write 写入内存缓冲）。"""
    buf = io.BytesIO()
    nir.write(buf, graph)
    return buf.getvalue()


def parse_int_field(payload: Dict[str, Any], key: str, minimum: int) -> int:
    """从请求里取整数型字段；bool 不是合法整数，浮点必须严格是整数值。"""
    value = payload.get(key)
    if isinstance(value, bool) or value is None:
        raise bad_input(f"{key} 必须是整数（>= {minimum}）")
    if isinstance(value, float):
        if not value.is_integer():
            raise bad_input(f"{key} 必须是整数（>= {minimum}），得到 {value}")
        value = int(value)
    if not isinstance(value, int):
        raise bad_input(f"{key} 必须是整数（>= {minimum}）")
    if value < minimum:
        raise bad_input(f"{key} 必须 >= {minimum}，得到 {value}")
    return value


def parse_float_field(payload: Dict[str, Any], key: str, minimum: float) -> float:
    """从请求里取数值型字段（int/float 都行，bool 不行），须有限。"""
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise bad_input(f"{key} 必须是数字（>= {minimum}）")
    value = float(value)
    if not np.isfinite(value) or value < minimum:
        raise bad_input(f"{key} 必须是有限数且 >= {minimum}，得到 {value}")
    return value


def parse_str_field(payload: Dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise bad_input(f"{key} 必须是非空字符串")
    return value
