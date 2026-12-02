"""CLI 入口：spikevis-server。

用法：
    uv run spikevis-server [--port 8765] [--token <hex>] [--allow-custom]
                           [--static ../dist]   # 同时托管网页构建产物
                           [--backends reference,norse,snntorch,sinabs,lava-dl]
                           [--envs-dir server/envs]  # 独立环境后端的环境根目录

- 只绑 127.0.0.1（本机服务，不给外网）；
- 令牌：--token 指定，缺省随机生成并打印；
- 进程纪律：启动即打印自身 PID，停服务只按这个 PID 发信号；
- torch 强制 CPU（服务端把 CUDA_VISIBLE_DEVICES 置空）。
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spikevis-server",
        description="Spike Vis 本机仿真服务（NIR → 各脉冲网络框架）",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="监听地址（契约固定 127.0.0.1，仅供测试覆盖，勿改）",
    )
    parser.add_argument("--port", type=int, default=8765, help="监听端口（与界面默认连接地址一致）")
    parser.add_argument(
        "--token",
        default=None,
        help="Bearer 令牌；缺省随机生成并打印到 stdout",
    )
    parser.add_argument(
        "--allow-custom",
        action="store_true",
        help="允许 /run 请求携带 custom 节点模块（默认拒绝，403）",
    )
    parser.add_argument(
        "--backends",
        default=None,
        help="逗号分隔的启用后端（默认全部尝试加载）",
    )
    parser.add_argument(
        "--static",
        default=None,
        help="网页构建产物目录（vite build 的 dist/）；给定时本服务同时托管网页，"
             "浏览器直接开本服务即为同源访问",
    )
    parser.add_argument(
        "--envs-dir",
        default=None,
        help="独立环境后端的环境根目录（缺省 server/envs；每个后端占一个子目录，"
             "如 envs/brainpy/.venv 由子进程使用）",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="执行设备（默认 cpu；本服务纪律是 CPU，不动显卡）",
    )
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)

    # 纪律：本服务不用显卡。在导入 torch 前就藏起 CUDA。
    if args.device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    if args.host != "127.0.0.1":
        print(
            "[spikevis-server] 警告：契约要求只绑 127.0.0.1，"
            f"当前请求了 {args.host}（继续执行，但属契约偏离）",
            file=sys.stderr,
        )

    token = args.token if args.token else secrets.token_hex(32)

    enabled = (
        [s.strip() for s in args.backends.split(",") if s.strip()]
        if args.backends
        else None
    )

    # 先打印 PID 再装框架，方便外部按 PID 管理（P63：只按记录的 PID 停）
    pid = os.getpid()
    print(f"[spikevis-server] PID {pid}", flush=True)

    from .backends import load_default_backends

    loaded = load_default_backends(enabled, envs_dir=args.envs_dir)
    print(
        f"[spikevis-server] 已加载后端: {', '.join(loaded) or '（无）'}",
        flush=True,
    )

    from .http import ServerState, create_app
    from .auth import BearerAuth

    static_dir = None
    if args.static:
        static_dir = os.path.abspath(args.static)
        if not os.path.isdir(static_dir):
            print(f"[spikevis-server] --static 目录不存在: {static_dir}", file=sys.stderr)
            raise SystemExit(2)

    state = ServerState(auth=BearerAuth(token), allow_custom=args.allow_custom)
    app = create_app(state, static_dir=static_dir)

    print(f"[spikevis-server] token: {token}", flush=True)
    print(
        f"[spikevis-server] listening on http://{args.host}:{args.port} "
        f"(allow_custom={'on' if args.allow_custom else 'off'}, device={args.device})",
        flush=True,
    )
    if static_dir:
        # 令牌放进 URL 片段：片段不会发给服务器、不进服务器日志；界面启动时自动读取并连接
        print(
            f"[spikevis-server] 打开网页: http://{args.host}:{args.port}/spikevis/#token={token}",
            flush=True,
        )

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
