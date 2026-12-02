"""真实服务进程测试：CLI 启动 → 随机空闲端口（绑 127.0.0.1）→ 探测 →
一次授权调用 → 按记录的 PID 关闭。

进程纪律（P63）：只按自己启动记录的 PID 发信号，不用 pkill/killall。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request

import pytest

from conftest import SAMPLE_NIR, TOKEN, free_port, nir_file_bytes, sample_run_payload

PYTHON = "/home/ravin/projects/spikevis/server/.venv/bin/python"


def _http(method: str, url: str, payload=None, token: str = None, timeout: float = 5.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _wait_health(port: int, deadline_s: float = 60.0):
    url = f"http://127.0.0.1:{port}/health"
    end = time.time() + deadline_s
    while time.time() < end:
        try:
            status, body = _http("GET", url, timeout=2.0)
            if status == 200:
                return json.loads(body)
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError(f"服务在 {deadline_s}s 内没有就绪: {url}")


def test_real_server_lifecycle(tmp_path):
    port = free_port()
    assert port != 0
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""  # 全 CPU
    log_path = tmp_path / "server.log"
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            [
                PYTHON, "-m", "spikevis_server",
                "--port", str(port),
                "--token", TOKEN,
            ],
            cwd="/home/ravin/projects/spikevis/server",
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # 独立进程组，方便只杀这一棵
        )
    pid = proc.pid  # 启动即记 PID
    try:
        health = _wait_health(port)
        assert health["ok"] is True

        # 无令牌 401
        status, _ = _http("GET", f"http://127.0.0.1:{port}/capabilities")
        assert status == 401
        # 带令牌 200，capabilities 里有 reference
        status, body = _http(
            "GET", f"http://127.0.0.1:{port}/capabilities", token=TOKEN
        )
        assert status == 200
        caps = json.loads(body)
        names = [b["name"] for b in caps["backends"]]
        # 与注册表 SPECS 的冻结顺序对账（新内置后端往 SPECS 插一条即自动过）
        from spikevis_server.backends.registry import SPECS

        assert names == [spec.display_name() for spec in SPECS]
        by_name = {b["name"]: b for b in caps["backends"]}
        assert by_name["reference"]["installed"] is True

        # 一次真实的 /run（reference 后端）
        payload = sample_run_payload(nir_file_bytes(SAMPLE_NIR), "reference", steps=10)
        status, body = _http(
            "POST", f"http://127.0.0.1:{port}/run", payload=payload, token=TOKEN,
            timeout=30.0,
        )
        assert status == 200
        run_body = json.loads(body)
        assert run_body["records"]["output"]["shape"] == [1, 10, 2]
    finally:
        # 只按自己记录的 PID 停（先 TERM，等不到再 KILL 这棵子树）
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)
    # 日志里应有 PID 与 token 打印
    log_text = log_path.read_text(errors="replace")
    assert f"PID {pid}" in log_text
    assert "token:" in log_text
