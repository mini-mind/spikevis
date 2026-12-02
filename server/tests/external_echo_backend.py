"""协议往返测试用的假后端：check 全支持，run 把输入逐位原样返回。

只在测试里经 ExternalProcessBackend 子进程跑（主环境 python 就能 import），
模块级 BACKEND 实例是 worker 的查找约定。
"""

from __future__ import annotations

import numpy as np

from spikevis_server.backends import Backend, CheckResult


class EchoBackend(Backend):
    name = "echo"
    supports_custom = False
    notes = "echo 假后端（external 协议测试用，version=echo-1.2.3）"

    def available(self):
        return True, None

    def version(self):
        return "echo-1.2.3"

    def check(self, graph):
        return CheckResult(ok=True, supported=list(graph.nodes), unsupported=[], error=None)

    def run(self, graph, data, dt, probes, device="cpu", deadline=None,
            custom_sources=None, info=None):
        _ = (graph, dt, deadline, custom_sources)
        if info is not None:
            info.setdefault("notes", self.notes)
        src = next(iter(data.values()))
        return {
            p: {"output": np.array(src, dtype=np.float32, copy=True)}
            for p in probes
        }


BACKEND = EchoBackend()
