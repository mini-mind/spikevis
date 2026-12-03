# Spike Vis 一体化镜像：网页 + 仿真服务 + 常用后端，一个容器自成一体。
# 构建：docker build -t spikevis .        运行：docker run --rm -p 8765:8765 spikevis
# 启动后浏览器打开 http://127.0.0.1:8765/spikevis/ 即可，没有令牌，不用配置。
#
# 体积：缺省只带基于 torch 与纯 Python 的后端（norse、snntorch、sinabs、spikingjelly、
# rockpool、nengo、brian2）。四个体积大、用的人少的后端是可选项，要的话加 --build-arg FULL=1：
# spyx 与 jaxsnn（JAX 约 400MB）、brainpy 与 SpiNNaker2（各自的独立环境，见 server/envs/）。
#
# 装依赖的几步挂了持久下载缓存：同一台机器上重复构建只下没下过的包。

# ---------------------------------------------------------------- 网页
FROM node:22-bookworm-slim AS web
WORKDIR /web
RUN corepack enable && corepack prepare pnpm@10.23.0 --activate
COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY index.html vite.config.js ./
COPY src ./src
COPY public ./public
# 主页与文档引用的截图（src/components/home/HomeView.vue 从 docs/ 导入）
COPY docs ./docs
RUN pnpm build

# ---------------------------------------------------------------- 服务与后端
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy
# 可选后端的独立环境走官方 PyPI（国内镜像缺新版本），海外源慢，下载超时放宽
ENV UV_HTTP_TIMEOUT=300
WORKDIR /app/server

COPY server/pyproject.toml server/uv.lock ./
# FULL=1 才带上可选的四个后端（见文件头）；缺省 0
ARG FULL=0

COPY server/pyproject.toml server/uv.lock ./
# 容器只要 CPU 版 torch：把 torch 的索引从 CUDA 轮子换成 CPU 轮子（镜像源同一家的 cpu 目录），
# 版本钉回锁文件里的那个（只换轮子、不升级），只对 torch 重新解析。
# 不装解码脚本组（decoding）与测试组（dev）；JAX 系后端组（jax-backends）只在 FULL=1 时装。
RUN --mount=type=cache,target=/root/.cache/uv TORCH_VER=$(grep -A1 '^name = "torch"$' uv.lock | grep version | cut -d'"' -f2) && TORCH_VER=${TORCH_VER%%+*} \
    && sed -i 's#pytorch-wheels/cu128/#pytorch-wheels/cpu/#; s#"torch>=2.7"#"torch=='"$TORCH_VER"'"#' pyproject.toml \
    && uv lock --upgrade-package torch \
    && uv sync --frozen --no-group decoding --no-dev $( [ "$FULL" = "1" ] || echo --no-group jax-backends ) --no-install-project

# 依赖层在前、源码层在后：改代码不触发重装依赖
COPY server/spikevis_server ./spikevis_server
RUN uv sync --frozen --no-group decoding --no-dev $( [ "$FULL" = "1" ] || echo --no-group jax-backends )

# 与主环境依赖互斥的两个后端：各自的独立环境（服务以子进程调用）。FULL=1 时才装；
# 不装时目录里只有清单，服务的能力表把这两个后端报成“未安装”
COPY server/envs/brainpy/pyproject.toml server/envs/brainpy/uv.lock ./envs/brainpy/
COPY server/envs/spinnaker2/pyproject.toml server/envs/spinnaker2/uv.lock ./envs/spinnaker2/
RUN --mount=type=cache,target=/root/.cache/uv if [ "$FULL" = "1" ]; then \
      ( cd envs/brainpy && UV_PROJECT_ENVIRONMENT=/app/server/envs/brainpy/.venv uv sync --frozen ) \
      && ( cd envs/spinnaker2 && UV_PROJECT_ENVIRONMENT=/app/server/envs/spinnaker2/.venv uv sync --frozen ); \
    fi

COPY --from=web /web/dist /app/dist

EXPOSE 8765
CMD ["spikevis-server", "--host", "0.0.0.0", "--static", "/app/dist", "--envs-dir", "/app/server/envs"]
