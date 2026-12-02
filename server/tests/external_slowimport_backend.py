"""握手超时测试用的假后端：import 本模块即睡 60 秒。

模拟"首次 import 框架特别慢"（如 brainpy/jax 冷启动）超出主进程握手
超时的情形——主进程应在超时后按 PID 停掉子进程并报可读的错误。
"""

from __future__ import annotations

import time

time.sleep(60)  # import 即阻塞：worker 的握手响应在超时内到不了

from spikevis_server.backends import Backend, CheckResult  # noqa: E402


class SlowBackend(Backend):
    name = "slow"
    supports_custom = False
    notes = "slow 假后端（握手超时测试用）"

    def available(self):
        return True, None

    def version(self):
        return "slow-0.1"

    def check(self, graph):
        return CheckResult(ok=True, supported=list(graph.nodes), unsupported=[], error=None)

    def run(self, *args, **kwargs):  # pragma: no cover - 不会被等到
        raise NotImplementedError


BACKEND = SlowBackend()
