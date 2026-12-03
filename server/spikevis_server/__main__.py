"""CLI 入口：spikevis-server。

用法：
    uv run spikevis-server [--port 8765] [--allow-custom]
                           [--static ../dist]   # 同时托管网页构建产物
                           [--host 0.0.0.0]     # 容器里用（Dockerfile 已写好）
                           [--backends reference,norse,snntorch,sinabs,lava-dl]
                           [--envs-dir server/envs]  # 独立环境后端的环境根目录

- 鉴权：没有，和 ComfyUI 一样启动即用——缺省只绑 127.0.0.1，只有本机能访问；
  要给别的机器用就自己加 --host，并在防火墙/反向代理层做访问控制；
- 网页由本服务同源托管：托管的 index.html 会被注入一个 meta 标记，界面据此知道
  “后端可用”并自动连上；静态托管（如 GitHub Pages）没有这个标记，后端功能显示不可用；
- torch 强制 CPU（服务端把 CUDA_VISIBLE_DEVICES 置空）。
"""

from __future__ import annotations

import argparse
import os
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spikevis-server",
        description="Spike Vis 本机仿真服务（NIR → 各脉冲网络框架）",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="监听地址（缺省 127.0.0.1 仅本机；容器或远程部署用 0.0.0.0）",
    )
    parser.add_argument("--port", type=int, default=8765, help="监听端口（与界面默认连接地址一致）")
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

    static_dir = None
    if args.static:
        static_dir = os.path.abspath(args.static)
        if not os.path.isdir(static_dir):
            print(f"[spikevis-server] --static 目录不存在: {static_dir}", file=sys.stderr)
            raise SystemExit(2)

    state = ServerState(allow_custom=args.allow_custom)
    app = create_app(state, static_dir=static_dir)

    print(
        f"[spikevis-server] listening on http://{args.host}:{args.port} "
        f"(allow_custom={'on' if args.allow_custom else 'off'}, device={args.device})",
        flush=True,
    )
    if static_dir:
        print(f"[spikevis-server] 打开网页: http://127.0.0.1:{args.port}/spikevis/", flush=True)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
