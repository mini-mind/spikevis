"""独立环境后端机制：主服务以子进程调用另一个虚拟环境里的后端。

为什么需要：某些框架（如 BrainPy）依赖的 jax 版本与主环境互斥
（spyx 把主环境 jax 锁在 0.5.3，BrainPy 要 0.12+），装不进同一个进程，
只能各建一个 .venv（server/envs/<name>/.venv），由主服务起子进程调用。

对外仍是标准 Backend 契约（available/check/run/version），capabilities
照常出列表；check/run 在子进程里真执行，结果与主进程后端同构。

进程形态（懒启动、常驻复用）：
    <env python> -m spikevis_server.external_worker --backend <name>
    环境变量：JAX_PLATFORMS=cpu、PYTHONUNBUFFERED=1、PYTHONPATH=<server 目录>

协议（stdin/stdout 每行一个 JSON）：
    请求  {"id": n, "method": "handshake"|"check"|"run", "module": ..., ...}
    响应  {"id": n, "ok": true, "result": ...}
        或 {"id": n, "ok": false, "error": {"code", "message", "status"}}
- handshake：子进程加载后端模块，回 {"ready": true, "backend", "version", "notes"}；
- check：{"nir": base64(.nir)} → CheckResult.to_dict()；
- run：{"nir", "data": {名: {"shape", "b64"}}, "dt", "probes", "device", "deadline"}
  → {"records": {探针: {字段: {"shape", "b64"}}}, "notes"}。

生命周期：
- 懒启动：第一次 available()/check/run 才起子进程；之后常驻复用；
- 每请求超时：握手 120s、run 120s（与请求 deadline 取小）；超时按 PID
  terminate 该子进程并报 503；
- 子进程死亡（非零退出/EOF）：本次请求报 backend-error（message 带上一段
  stderr 尾部），下一次请求自动重启一个新子进程；
- 主服务退出：atexit 只 terminate 自己记录的 PID（P63：不用 pkill/killall）。

stderr：子进程 stderr 由读线程逐行转发到主进程日志（前缀 "[<name>] "），
并保留尾部若干行用于错误信息；协议通道（stdout）里混入的非 JSON 行
（框架偶尔直接写 fd 1）按日志丢弃，不让它堵管道、也不破坏协议。

同机假设：deadline 用 time.monotonic 绝对值跨进程传递（Linux 上
CLOCK_MONOTONIC 全机一致），子进程按它做步进级软截止。
"""

from __future__ import annotations

import atexit
import base64
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nir
import numpy as np

from .contracts import (
    INTEGRATION_EXTERNAL,
    DISCRET_NONE,
    KIND_FRAMEWORK,
    Backend,
    BackendMeta,
    CheckResult,
    UnsupportedNode,
)
from .errors import APIError
from .protocol import encode_f32_b64, graph_to_bytes

# server/ 目录（worker 也用同一条路径把包加进 sys.path）
SERVER_DIR = Path(__file__).resolve().parents[1]
# 独立环境的默认根目录（CLI --envs-dir 可覆盖）
DEFAULT_ENVS_DIR = SERVER_DIR / "envs"

# 每请求默认超时（秒）
DEFAULT_HANDSHAKE_TIMEOUT = 120.0
DEFAULT_RUN_TIMEOUT = 120.0

# 错误信息里带的 stderr 尾部行数与单行截断
_STDERR_TAIL_LINES = 40
_STDERR_LINE_MAX = 400


def _decode_b64_f32(b64: str, shape: List[int]) -> np.ndarray:
    raw = base64.b64decode(b64, validate=True)
    arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    return arr.reshape(tuple(int(s) for s in shape))


def _encode_ndarray(arr: np.ndarray) -> Dict[str, Any]:
    return {"shape": [int(s) for s in np.asarray(arr).shape], "b64": encode_f32_b64(arr)}


# ---------------------------------------------------------------- 运行时

class _WorkerRuntime:
    """一个（解释器, 后端模块）对应的子进程运行时（跨后端实例共享）。"""

    def __init__(
        self,
        interpreter: Path,
        name: str,
        module: str,
        env_extra: Optional[Dict[str, str]] = None,
    ):
        self.interpreter = interpreter
        self.name = name
        self.module = module
        self.env_extra = dict(env_extra or {})
        self.lock = threading.RLock()
        self.proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self._stderr: Optional[threading.Thread] = None
        self._responses: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._stderr_tail: deque = deque(maxlen=_STDERR_TAIL_LINES)
        self._ids = itertools.count(1)
        # 握手结论缓存（capabilities 反复调用不再重复握手）
        self._avail: Optional[Tuple[bool, Optional[str]]] = None
        self._version: Optional[str] = None
        self._notes: Optional[str] = None
        self._meta_dict: Optional[Dict[str, Any]] = None  # worker 回传的 META 字段

    # ------------------------------------------------------------ 子进程管理

    def _env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env["JAX_PLATFORMS"] = "cpu"          # 独立环境一律 CPU
        env["PYTHONUNBUFFERED"] = "1"         # 协议与日志都不缓冲（P59）
        env.update(self.env_extra)
        # PYTHONPATH：server 目录永远排最前（-m spikevis_server.external_worker
        # 靠它找包）；env_extra 里的条目跟在后面（测试放假模块用）。
        prev = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{SERVER_DIR}{os.pathsep}{prev}" if prev else str(SERVER_DIR)
        )
        return env

    def _start_locked(self) -> None:
        """启动 worker 子进程（调用方持锁）。启动即记 PID（P63）。"""
        cmd = [
            str(self.interpreter),
            "-m",
            "spikevis_server.external_worker",
            "--backend",
            self.name,
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(SERVER_DIR),
            env=self._env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # 每次启动一个新队列；读线程持有自己的 (proc, queue) 局部引用，
        # 旧 worker 的 EOF 哨兵不会混进新 worker 的响应队列。
        responses: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._responses = responses
        self._stderr_tail.clear()
        self._reader = threading.Thread(
            target=self._read_stdout,
            args=(self.proc, responses),
            daemon=True,
            name=f"{self.name}-stdout",
        )
        self._stderr = threading.Thread(
            target=self._read_stderr,
            args=(self.proc,),
            daemon=True,
            name=f"{self.name}-stderr",
        )
        self._reader.start()
        self._stderr.start()

    def _read_stdout(self, proc: subprocess.Popen,
                     responses: "queue.Queue[Optional[Dict[str, Any]]]") -> None:
        """逐行读协议；非 JSON 行（框架偶尔直写 fd 1）按日志丢弃。"""
        assert proc.stdout is not None
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict) or "id" not in obj:
                    raise ValueError("不是协议响应")
            except Exception:
                print(f"[{self.name}] (stdout 非 JSON 行，丢弃) {line[:200]}",
                      file=sys.stderr, flush=True)
                continue
            responses.put(obj)
        responses.put(None)  # EOF 哨兵

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        assert proc.stderr is not None
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            if not line:
                continue
            self._stderr_tail.append(line[:_STDERR_LINE_MAX])
            print(f"[{self.name}] {line}", file=sys.stderr, flush=True)

    def _stderr_tail_text(self) -> str:
        lines = list(self._stderr_tail)
        if not lines:
            return "（无 stderr 输出）"
        return " | ".join(lines[-8:])[-800:]

    def pid(self) -> Optional[int]:
        return self.proc.pid if self.proc is not None else None

    def terminate(self) -> None:
        """按记录的 PID 停掉子进程（P63：只 terminate 自己记录的 PID）。"""
        with self.lock:
            proc = self.proc
            if proc is None or proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

    def _ensure_locked(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self._start_locked()

    # ------------------------------------------------------------ 请求收发

    def _request(self, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        """发一条请求并等响应；超时/子进程死亡按错误处理（调用方持锁）。"""
        self._ensure_locked()
        proc = self.proc
        assert proc is not None and proc.stdin is not None
        req_id = next(self._ids)
        payload = dict(payload)
        payload["id"] = req_id
        line = json.dumps(payload, ensure_ascii=True) + "\n"
        try:
            proc.stdin.write(line.encode("utf-8"))
            proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError) as exc:
            exit_code = proc.poll()
            self.terminate()  # 清理尸体，下次请求自动重启
            raise APIError(
                500,
                "backend-error",
                f"后端 {self.name} 的子进程无法接收请求"
                f"（exit={exit_code}）：{self._stderr_tail_text()}；{exc}",
            ) from exc

        deadline = time.monotonic() + max(timeout, 0.1)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # 超时：子进程多半还在算，按 PID 停掉（下次请求自动重启）
                self.terminate()
                raise APIError(
                    503,
                    "busy",
                    f"后端 {self.name} 的子进程 {timeout:.1f}s 内未响应"
                    f"（已超时，按 PID 停止，下次请求自动重启）",
                )
            try:
                obj = self._responses.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if obj is None:  # 读线程 EOF：子进程死了
                exit_code = proc.poll()
                with self.lock:
                    self.proc = None  # 下次请求 _ensure 重启
                raise APIError(
                    500,
                    "backend-error",
                    f"后端 {self.name} 的子进程异常退出（exit={exit_code}），"
                    f"stderr 尾部: {self._stderr_tail_text()}",
                )
            if obj.get("id") != req_id:
                # 上一条超时请求的迟到响应（理论上超时已杀进程，兜底丢弃）
                continue
            return obj

    # ------------------------------------------------------------ 握手

    def handshake_locked(self, timeout: float) -> Dict[str, Any]:
        obj = self._request(
            {
                "method": "handshake",
                "module": self.module,
            },
            timeout,
        )
        if not obj.get("ok"):
            err = obj.get("error") or {}
            raise APIError(
                int(err.get("status") or 500),
                str(err.get("code") or "backend-error"),
                str(err.get("message") or "握手失败"),
            )
        result = obj.get("result") or {}
        if not result.get("ready"):
            raise APIError(500, "backend-error", f"握手响应缺 ready: {result}")
        return result

    def availability(self, module_file: Optional[Path],
                     timeout: float) -> Tuple[bool, Optional[str]]:
        """（带缓存）解释器存在 + 模块文件存在 + 握手成功。

        module_file 为 None 表示模块路径不可知（非生产布局），跳过文件快查。
        """
        with self.lock:
            if self._avail is not None:
                return self._avail
            if not self.interpreter.exists():
                result = (False, f"独立环境解释器不存在: {self.interpreter}")
                self._avail = result
                return result
            if module_file is not None and not module_file.exists():
                result = (False, "后端模块尚未安装")
                self._avail = result
                return result
            try:
                info = self.handshake_locked(timeout)
            except APIError as exc:
                result = (False, exc.message)
                self._avail = result
                return result
            self._version = info.get("version")
            self._notes = info.get("notes")
            meta_dict = info.get("meta")
            self._meta_dict = meta_dict if isinstance(meta_dict, dict) else None
            result = (True, None)
            self._avail = result
            return result

    def cached_version(self) -> Optional[str]:
        return self._version

    def cached_notes(self) -> Optional[str]:
        return self._notes

    def cached_meta_dict(self) -> Optional[Dict[str, Any]]:
        return self._meta_dict


# 所有活跃运行时（atexit 按 PID 清理）
_RUNTIMES: List[_WorkerRuntime] = []


def _terminate_all_runtimes() -> None:
    for rt in _RUNTIMES:
        try:
            rt.terminate()
        except Exception:
            pass


atexit.register(_terminate_all_runtimes)


# ---------------------------------------------------------------- 后端

class ExternalProcessBackend(Backend):
    """在独立虚拟环境的子进程里执行 check/run 的后端（任意 spec 的通用包装器）。

    注册表（backends/registry.py）对 env 非空的 BackendSpec 统一用它包装：
    不对具体后端名做任何特判。worker 侧是同一套契约（import 模块、取
    模块级 BACKEND），握手时回传该后端的 META（能力元数据），capabilities
    展示的 integration/discretization 等以子进程后端自己的 META 为准。

    参数：
    - name：对外后端名（worker 的 --backend，也用于 stderr 前缀）；
    - env_dir：环境目录名，解释器 = <envs_dir>/<env_dir>/.venv/bin/python；
    - module：后端模块全名（如 "spikevis_server.backends.brainpy"），模块里
      约定有模块级 BACKEND 实例（BACKEND.name == name）；
    - envs_dir：环境根目录，缺省 server/envs；
    - handshake_timeout / run_timeout：每请求超时（秒）；
    - env_extra：传给子进程的额外环境变量（测试用假模块时加 PYTHONPATH）。
    """

    def __init__(
        self,
        name: str,
        env_dir: str,
        module: str,
        envs_dir: Optional[os.PathLike] = None,
        handshake_timeout: float = DEFAULT_HANDSHAKE_TIMEOUT,
        run_timeout: float = DEFAULT_RUN_TIMEOUT,
        env_extra: Optional[Dict[str, str]] = None,
    ):
        self.name = name
        self.env_dir = env_dir
        self.module = module
        root = Path(envs_dir) if envs_dir is not None else DEFAULT_ENVS_DIR
        self.envs_dir = root
        self._interpreter = root / env_dir / ".venv" / "bin" / "python"
        self._handshake_timeout = float(handshake_timeout)
        self._run_timeout = float(run_timeout)
        self._env_extra = dict(env_extra or {})
        # 模块文件存在性快查只适用于生产布局（spikevis_server.backends.*，
        # 固定在 server/ 包树里）；其他模块（测试假模块等，经 PYTHONPATH
        # 注入子进程）路径不可知，交给 worker 自己 import 试着算。
        if module.startswith("spikevis_server.backends.") and module.count(".") >= 2:
            self._module_file: Optional[Path] = (
                SERVER_DIR / Path(*module.split(".")).with_suffix(".py")
            )
        else:
            self._module_file = None
        # 同一（解释器, 模块）共享一个子进程运行时，避免反复建进程
        key = (str(self._interpreter), module)
        self._rt = next(
            (rt for rt in _RUNTIMES
             if (str(rt.interpreter), rt.module) == key and rt.env_extra == self._env_extra),
            None,
        )
        if self._rt is None:
            self._rt = _WorkerRuntime(
                self._interpreter, name, module, self._env_extra
            )
            _RUNTIMES.append(self._rt)
        # notes：握手成功后换成子进程后端自己的 notes；此前不对外展示
        self.notes: Optional[str] = None
        # 握手前的临时 META（integration 固定 external；kind/discretization
        # 以握手后 worker 回传的子进程后端 META 为准）
        self._provisional_meta = BackendMeta(
            name=name,
            kind=KIND_FRAMEWORK,
            integration=INTEGRATION_EXTERNAL,
            discretization=DISCRET_NONE,
            supports_custom=False,
            optional_env=env_dir,
        )

    @property
    def meta(self) -> BackendMeta:
        """子进程后端的能力元数据（握手后以 worker 回传的 META 为准）。"""
        meta_dict = self._rt.cached_meta_dict()
        if meta_dict:
            try:
                return BackendMeta(
                    name=str(meta_dict.get("name") or self.name),
                    kind=str(meta_dict.get("kind") or KIND_FRAMEWORK),
                    integration=str(
                        meta_dict.get("integration") or INTEGRATION_EXTERNAL
                    ),
                    discretization=str(
                        meta_dict.get("discretization") or DISCRET_NONE
                    ),
                    supports_custom=bool(meta_dict.get("supports_custom", False)),
                    notes=str(meta_dict.get("notes") or ""),
                    note_code=str(meta_dict.get("note_code") or ""),
                    note_params=dict(meta_dict.get("note_params") or {}),
                    optional_env=str(meta_dict.get("optional_env") or self.env_dir),
                )
            except (TypeError, ValueError):
                return self._provisional_meta  # worker 的 META 字段非法：给临时占位
        return self._provisional_meta

    # ------------------------------------------------------------ 契约

    def available(self) -> Tuple[bool, Optional[str]]:
        ok, err = self._rt.availability(self._module_file, self._handshake_timeout)
        if ok:
            notes = self._rt.cached_notes()
            if notes:
                self.notes = notes  # 握手后换成子进程后端自己的说明
        return ok, err

    def version(self) -> Optional[str]:
        return self._rt.cached_version()

    def worker_pid(self) -> Optional[int]:
        """当前子进程 PID（进程纪律：外部只按这个 PID 管理）。"""
        return self._rt.pid()

    def shutdown(self) -> None:
        """按记录的 PID terminate 子进程（测试与退出清理用）。"""
        self._rt.terminate()

    def _graph_b64(self, graph: nir.NIRGraph) -> str:
        """图 → base64(.nir)；不可序列化的节点（如未导出的 Identity）归 400。"""
        try:
            return base64.b64encode(graph_to_bytes(graph)).decode("ascii")
        except APIError:
            raise
        except Exception as exc:
            raise APIError(400, "bad-nir", f".nir 序列化失败: {exc}") from exc

    def check(self, graph: nir.NIRGraph) -> CheckResult:
        ok, err = self.available()
        if not ok:
            raise APIError(400, "backend-unavailable", f"后端 {self.name} 不可用: {err}")
        obj = self._request(
            {
                "method": "check",
                "module": self.module,
                "nir": self._graph_b64(graph),
            },
            self._run_timeout,
        )
        result = obj.get("result") or {}
        unsupported = [
            UnsupportedNode(
                node=u.get("node", "?"),
                type=u.get("type", "?"),
                reason=u.get("reason", ""),
                reason_code=u.get("reason_code"),
                reason_params=u.get("reason_params"),
            )
            for u in result.get("unsupported", [])
        ]
        return CheckResult(
            ok=bool(result.get("ok")),
            supported=list(result.get("supported", [])),
            unsupported=unsupported,
            error=result.get("error"),
            error_code=result.get("error_code"),
            error_params=result.get("error_params"),
            notes=list(result.get("notes", [])),
            note_codes=list(result.get("note_codes", [])),
        )

    def run(
        self,
        graph: nir.NIRGraph,
        data: Dict[str, np.ndarray],
        dt: float,
        probes: List[str],
        device: str = "cpu",
        deadline: Optional[float] = None,
        custom_sources: Optional[Dict[str, str]] = None,
        info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        assert device == "cpu", "独立环境后端只跑 CPU（JAX_PLATFORMS=cpu）"
        if custom_sources:
            raise APIError(
                400, "custom-unsupported",
                f"后端 {self.name} 不支持 custom 模块（只支持 torch 系后端）",
            )
        ok, err = self.available()
        if not ok:
            raise APIError(400, "backend-unavailable", f"后端 {self.name} 不可用: {err}")
        payload_data = {
            name: _encode_ndarray(np.asarray(arr, dtype=np.float32))
            for name, arr in data.items()
        }
        transport_timeout = self._run_timeout
        if deadline is not None:
            transport_timeout = min(transport_timeout, max(deadline - time.monotonic(), 0.5))
        obj = self._request(
            {
                "method": "run",
                "module": self.module,
                "nir": self._graph_b64(graph),
                "data": payload_data,
                "dt": float(dt),
                "probes": list(probes),
                "device": device,
                "deadline": float(deadline) if deadline is not None else None,
            },
            transport_timeout,
        )
        result = obj.get("result") or {}
        records: Dict[str, Dict[str, np.ndarray]] = {}
        for probe, fields in (result.get("records") or {}).items():
            entry: Dict[str, np.ndarray] = {}
            for key, spec in fields.items():
                if isinstance(spec, dict) and "b64" in spec:
                    entry[key] = _decode_b64_f32(spec["b64"], spec["shape"])
            records[probe] = entry
        if info is not None:
            if result.get("notes"):
                info["notes"] = result["notes"]
            else:
                info.setdefault("notes", None)
            if result.get("note_code"):
                info["note_code"] = result["note_code"]
                info["note_params"] = dict(result.get("note_params") or {})
        return records

    # ------------------------------------------------------------ 内部

    def _request(self, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        rt = self._rt
        with rt.lock:
            obj = rt._request(payload, timeout)
        if not obj.get("ok"):
            err = obj.get("error") or {}
            raise APIError(
                int(err.get("status") or 500),
                str(err.get("code") or "backend-error"),
                str(err.get("message") or "子进程返回错误"),
            )
        return obj
