"""子进程死亡测试用的假后端：输入首元素为 666.0 时打一行 stderr 再退出。

"crash-marker-xyz" 字样用来断言：子进程非零退出时，主进程报错信息里
带上一段 stderr 尾部。
"""

from __future__ import annotations

import os
import time

import numpy as np

from spikevis_server.backends import Backend, CheckResult

_MARKER = "crash-marker-xyz"


class CrashBackend(Backend):
    name = "crash"
    supports_custom = False
    notes = "crash 假后端（子进程死亡与 stderr 尾部测试用）"

    def available(self):
        return True, None

    def version(self):
        return "crash-0.1"

    def check(self, graph):
        return CheckResult(ok=True, supported=list(graph.nodes), unsupported=[], error=None)

    def run(self, graph, data, dt, probes, device="cpu", deadline=None,
            custom_sources=None, info=None):
        _ = (graph, dt, deadline, custom_sources, info)
        src = next(iter(data.values()))
        if float(np.asarray(src).reshape(-1)[0]) == 666.0:
            print(f"{_MARKER}: 按测试要求非零退出", flush=True)
            time.sleep(0.5)  # 给主进程的 stderr 读线程留出读取时间
            os._exit(1)
        return {
            p: {"output": np.array(src, dtype=np.float32, copy=True)}
            for p in probes
        }


BACKEND = CrashBackend()
