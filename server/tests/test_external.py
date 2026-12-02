"""独立环境后端机制（external.py + external_worker.py）用例。

用主环境 python + tests/ 下的假后端模块起真子进程，验证协议与生命周期：
- 协议往返：check/run 序列化与 base64 f32 往返逐位一致（含 NaN / -0.0 /
  非规格化数，直接比字节）；
- 握手超时：import 即睡的假模块，短超时下 available 返回 (False, 中文原因)，
  超时子进程已按 PID 停止；
- 子进程死亡：非零退出（带 stderr 标记）与被 SIGKILL 两种，本次请求报
  backend-error（前者错误信息带 stderr 尾部），下一次请求自动重启并成功；
- 解释器不存在 → available False 且 capabilities 不崩；
- 后端模块不存在 → (False, "后端模块尚未安装")，不起子进程；
- worker 对未知 method 回 ok:false（直接裸协议对答）；
- 孤儿清理：shutdown 后 ps 查不到该 PID。

判据（跑前写死）：无阈值类判据，全部是行为断言；唯一的"量"是超时预算
（握手 2s 档），以墙钟 < 30s 断言兜底防误等默认 120s。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

import nir

from conftest import SERVER_PKG_DIR  # noqa: F401  (确保包路径已插入)

from spikevis_server.errors import APIError

TESTS_DIR = Path(__file__).resolve().parent
SERVER_DIR = TESTS_DIR.parent
MAIN_PYTHON = SERVER_DIR / ".venv" / "bin" / "python"


# ---------------------------------------------------------------- 夹具工具

def _fake_envs(tmp_path: Path) -> Path:
    """临时 envs 目录：fake/.venv 整目录符号链接到主环境 .venv。

    整目录链接（而不是只链 bin/python）才能让解释器找到 pyvenv.cfg——
    单链解释器时 python 找不到 venv 标记会退回裸解释器（没有 numpy）。
    这样 ExternalProcessBackend 的"解释器存在"检查通过，子进程实际
    跑的是主环境 python（假后端模块只依赖 numpy）。
    """
    envs = tmp_path / "envs"
    (envs / "fake").mkdir(parents=True)
    (envs / "fake" / ".venv").symlink_to(SERVER_DIR / ".venv",
                                         target_is_directory=True)
    return envs


def _make_backend(tmp_path, name, module, **kw):
    from spikevis_server.external import ExternalProcessBackend

    return ExternalProcessBackend(
        name=name,
        env_dir="fake",
        module=module,
        envs_dir=_fake_envs(tmp_path),
        handshake_timeout=kw.pop("handshake_timeout", 30.0),
        run_timeout=kw.pop("run_timeout", 30.0),
        env_extra={"PYTHONPATH": str(TESTS_DIR)},
    )


def _tiny_graph() -> nir.NIRGraph:
    return nir.NIRGraph.from_list(nir.I(r=np.array([1.0], dtype=np.float32)))


def _pid_alive(pid: int) -> bool:
    r = subprocess.run(["ps", "-p", str(pid)], capture_output=True)
    return r.returncode == 0


# ---------------------------------------------------------------- 协议往返

def test_protocol_roundtrip_bit_exact(tmp_path):
    b = _make_backend(tmp_path, "echo", "external_echo_backend")
    assert b.available() == (True, None), "握手应成功"
    assert b.version() == "echo-1.2.3"
    assert b.notes and "echo" in b.notes, "握手后 notes 换成子进程后端的"

    graph = _tiny_graph()
    res = b.check(graph)
    assert res.ok is True
    assert set(res.supported) == {"input", "i", "output"}
    assert res.unsupported == []

    # run 往返：怪值逐位一致（比字节，覆盖 NaN / -0.0 / 非规格化数）
    rng = np.random.default_rng(7)
    data = rng.standard_normal((1, 16, 3)).astype(np.float32)
    data[0, 0, 0] = np.nan
    data[0, 1, 0] = np.float32(-0.0)
    data[0, 2, 0] = np.float32(1e-45)
    rec = b.run(graph, {"input": data}, dt=1e-3, probes=["i", "output"])
    assert set(rec) == {"i", "output"}
    for p in ("i", "output"):
        arr = rec[p]["output"]
        assert arr.shape == (1, 16, 3)
        assert arr.dtype == np.float32
        assert arr.tobytes() == data.tobytes(), f"{p} 不是逐位往返"
    b.shutdown()


# ---------------------------------------------------------------- 握手超时

def test_handshake_timeout_reports_and_stops_child(tmp_path):
    b = _make_backend(
        tmp_path, "slow", "external_slowimport_backend", handshake_timeout=2.0
    )
    t0 = time.time()
    ok, err = b.available()
    elapsed = time.time() - t0
    assert ok is False
    assert err and ("未响应" in err or "超时" in err), err
    assert elapsed < 30, f"握手超时花了 {elapsed:.1f}s（应按 2s 档，不该等默认 120s）"
    # 超时的子进程已按 PID 停止（不留悬挂 worker）
    pid = b.worker_pid()
    if pid is not None:
        assert not _pid_alive(pid), f"超时子进程 {pid} 仍存活"
    b.shutdown()


# ---------------------------------------------------------------- 子进程死亡

def test_crash_error_carries_stderr_tail_then_recovers(tmp_path):
    b = _make_backend(tmp_path, "crash", "external_crash_backend")
    assert b.available() == (True, None)
    graph = _tiny_graph()
    bad = {"input": np.full((1, 4, 1), 666.0, dtype=np.float32)}
    with pytest.raises(APIError) as ei:
        b.run(graph, bad, dt=1e-3, probes=["i"])
    assert ei.value.code == "backend-error"
    assert "crash-marker-xyz" in ei.value.message, (
        f"错误信息应带上一段 stderr 尾部: {ei.value.message}"
    )
    # 下一次请求自动重启并成功
    good = {"input": np.ones((1, 4, 1), dtype=np.float32)}
    rec = b.run(graph, good, dt=1e-3, probes=["i"])
    assert rec["i"]["output"].shape == (1, 4, 1)
    assert b.worker_pid() is not None and _pid_alive(b.worker_pid())
    b.shutdown()


def test_sigkilled_worker_is_replaced_on_next_request(tmp_path):
    """被外部 SIGKILL 的子进程：下一个请求自动起新 worker 并成功。

    （请求进行中死亡的报错路径由 crash 后端用例覆盖；这里验证的是
    "死亡已被察觉"之后的自动重启。）
    """
    b = _make_backend(tmp_path, "echo", "external_echo_backend")
    assert b.available() == (True, None)
    pid = b.worker_pid()
    assert pid is not None
    graph = _tiny_graph()
    data = {"input": np.ones((1, 4, 1), dtype=np.float32)}
    os.kill(pid, signal.SIGKILL)
    time.sleep(0.3)
    rec = b.run(graph, data, dt=1e-3, probes=["i"])  # 自动重启并成功
    assert rec["i"]["output"].shape == (1, 4, 1)
    new_pid = b.worker_pid()
    assert new_pid is not None and new_pid != pid, "应换了一个新子进程"
    assert _pid_alive(new_pid)
    b.shutdown()
    assert not _pid_alive(new_pid)


# ---------------------------------------------------------------- 不可用情形

def test_missing_interpreter_reports_and_capabilities_ok(tmp_path):
    from spikevis_server.backends import backend_capabilities

    envs = tmp_path / "envs"  # 存在但空：没有 <env>/.venv/bin/python
    envs.mkdir()
    from spikevis_server.external import ExternalProcessBackend

    b = ExternalProcessBackend(
        name="echo", env_dir="no-such-env", module="external_echo_backend",
        envs_dir=envs, env_extra={"PYTHONPATH": str(TESTS_DIR)},
    )
    ok, err = b.available()
    assert ok is False
    assert err and "解释器不存在" in err
    assert b.worker_pid() is None, "解释器缺失不该起子进程"
    caps = backend_capabilities()  # 不崩
    assert isinstance(caps, list) and caps


def test_module_not_installed_reason(tmp_path):
    b = _make_backend(
        tmp_path, "spinnaker2", "spikevis_server.backends.nonexistent_xyz"
    )
    ok, err = b.available()
    assert ok is False
    assert err == "后端模块尚未安装"
    assert b.worker_pid() is None, "模块缺失不该起子进程"


def test_run_when_unavailable_is_400_backend_unavailable(tmp_path):
    from spikevis_server.external import ExternalProcessBackend

    envs = tmp_path / "envs"
    envs.mkdir()
    b = ExternalProcessBackend(
        name="echo", env_dir="no-such-env", module="external_echo_backend",
        envs_dir=envs, env_extra={"PYTHONPATH": str(TESTS_DIR)},
    )
    graph = _tiny_graph()
    with pytest.raises(APIError) as ei:
        b.run(graph, {"input": np.ones((1, 4, 1), np.float32)},
              dt=1e-3, probes=["i"])
    assert ei.value.status == 400
    assert ei.value.code == "backend-unavailable"


# ---------------------------------------------------------------- 裸协议

def test_worker_unknown_method_returns_ok_false(tmp_path):
    """直接对 worker 起子进程走裸协议：未知 method 回 ok:false，不崩。"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = f"{SERVER_DIR}{os.pathsep}{TESTS_DIR}"
    proc = subprocess.Popen(
        [str(MAIN_PYTHON), "-m", "spikevis_server.external_worker",
         "--backend", "echo"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env, cwd=str(SERVER_DIR),
    )
    pid = proc.pid  # 启动即记 PID（P63）
    try:
        req = json.dumps(
            {"id": 41, "method": "bogus", "module": "external_echo_backend"}
        ).encode() + b"\n"
        proc.stdin.write(req)
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, "worker 没回响应"
        resp = json.loads(line)
        assert resp["id"] == 41
        assert resp["ok"] is False
        assert resp["error"]["code"] == "bad-request"
        assert "bogus" in resp["error"]["message"]
        # worker 还活着，能继续服务（回一个合法握手）
        req2 = json.dumps(
            {"id": 42, "method": "handshake", "module": "external_echo_backend"}
        ).encode() + b"\n"
        proc.stdin.write(req2)
        proc.stdin.flush()
        resp2 = json.loads(proc.stdout.readline())
        assert resp2["id"] == 42 and resp2["ok"] is True
        assert resp2["result"]["ready"] is True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    assert not _pid_alive(pid)


# ---------------------------------------------------------------- 孤儿清理

def test_shutdown_leaves_no_orphan(tmp_path):
    b = _make_backend(tmp_path, "echo", "external_echo_backend")
    assert b.available() == (True, None)
    pid = b.worker_pid()
    assert pid is not None and _pid_alive(pid)
    b.shutdown()
    time.sleep(0.2)
    assert not _pid_alive(pid), f"shutdown 后 PID {pid} 仍存活（孤儿）"
