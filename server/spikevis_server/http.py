"""starlette 路由层：/health、/capabilities、/check、/run、/export-data、
/export-nwb（路由清单与响应格式冻结，与重构前一字不改）。

分层：路由、鉴权、请求体解析、错误信封在这里；check/run/export 的纯逻辑
在 service.py（SimulationService，不碰 Request/Response）。冻结契约要点：
- 只绑 127.0.0.1；除 /health 外都要 Bearer 令牌；
- 错误统一 {error:{code, message, detail?}}；
- 同一时刻只跑一个仿真任务（全局锁），其余排队；请求可带 timeout_s
  （排队等待 + 执行到步进级别的软截止，超时返回 503 busy）；
- /run 规模守卫：steps*总神经元数 超 2e7 → 413 too-large；
- /export-data 响应体直接是官方 NIRData 的 HDF5 字节；
- /export-nwb 同 /run 请求体，响应体直接是 NWB 2.x 文件字节（/units 表，
  只写发放型节点，见 nwb_export.py）。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import __version__
from .auth import BearerAuth
from .errors import APIError, bad_request, internal
from .service import SimulationService

# 请求体上限（.nir + 输入数据的合理余量）
MAX_BODY_BYTES = 512 * 1024 * 1024


class ServerState:
    """启动时注入的全局状态。"""

    def __init__(self, auth: BearerAuth, allow_custom: bool):
        self.auth = auth
        self.allow_custom = allow_custom


async def _parse_body(request: Request) -> Dict[str, Any]:
    """读 JSON 请求体，失败归 400。"""
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise APIError(413, "too-large", f"请求体超过 {MAX_BODY_BYTES} 字节")
    try:
        payload = json.loads(body.decode("utf-8"))
    except Exception as exc:
        raise bad_request(f"请求体不是合法 JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise bad_request("请求体应是 JSON 对象")
    return payload


def _json_error(exc: APIError) -> JSONResponse:
    return JSONResponse(exc.to_payload(), status_code=exc.status)


async def health(request: Request) -> JSONResponse:
    """GET /health：无鉴权，仅存活探测。"""
    return JSONResponse({"ok": True, "version": __version__})


def _make_capabilities_endpoint(service: SimulationService):
    """GET /capabilities：鉴权 → 能力表（无请求体；与原实现一致，在事件循环
    里同步执行——首次会触发独立环境握手）。"""

    async def endpoint(request: Request) -> JSONResponse:
        state: ServerState = request.app.state.server_state
        state.auth.check_request(request)
        try:
            return JSONResponse(service.capabilities())
        except APIError as exc:
            return _json_error(exc)
        except Exception as exc:  # 兜底，不让 starlette 裸 500
            return _json_error(internal(f"服务内部错误: {type(exc).__name__}: {exc}"))

    return endpoint


def _make_endpoint(service: SimulationService, method_name: str):
    """生成一个路由 handler：鉴权 → 解析请求体 → 工作线程里调 service 方法。

    method_name 对应 SimulationService 的方法（check / run）；返回 JSON 响应
    （export 类由专用 handler 包装成文件字节响应，不走这里）。
    """

    async def endpoint(request: Request) -> JSONResponse:
        state: ServerState = request.app.state.server_state
        state.auth.check_request(request)
        try:
            try:
                payload = await _parse_body(request)
            except APIError as exc:
                return _json_error(exc)
            method = getattr(service, method_name)
            result = await run_in_threadpool(method, payload)
            return JSONResponse(result)
        except APIError as exc:
            return _json_error(exc)
        except Exception as exc:  # 兜底，不让 starlette 裸 500
            return _json_error(internal(f"服务内部错误: {type(exc).__name__}: {exc}"))

    return endpoint


def _make_export_endpoint(service: SimulationService, method_name: str,
                          media_type: str, filename: str):
    async def endpoint(request: Request) -> Response:
        state: ServerState = request.app.state.server_state
        state.auth.check_request(request)
        try:
            try:
                payload = await _parse_body(request)
            except APIError as exc:
                return _json_error(exc)
            method = getattr(service, method_name)
            blob = await run_in_threadpool(method, payload)
            return Response(
                content=blob,
                media_type=media_type,
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        except APIError as exc:
            return _json_error(exc)
        except Exception as exc:
            return _json_error(internal(f"服务内部错误: {type(exc).__name__}: {exc}"))

    return endpoint


async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
    """所有 APIError（鉴权、协议、后端……）统一走错误信封。"""
    return _json_error(exc)


async def not_found(request: Request, exc: Exception) -> JSONResponse:
    return _json_error(APIError(404, "not-found", f"未知路由: {request.url.path}"))


async def method_not_allowed(request: Request, exc: Exception) -> JSONResponse:
    return _json_error(
        APIError(405, "method-not-allowed", "该路由不接受此 HTTP 方法")
    )


class PrivateNetworkHeadersMiddleware:
    """给每个响应补浏览器"公网页面访问本机地址"所需的放行头。

    网页（如线上版 https 页面或 dev server 的源）请求 127.0.0.1 属于跨源 + 访问
    私有网络：除了普通的 CORS 头，Chrome 的 Private Network Access 还要求预检与
    实际响应都带 `Access-Control-Allow-Private-Network: true`。鉴权靠 Bearer 令牌
    （不用 cookie），所以放行任意 Origin 不会扩大权限面。
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                headers.append((b"access-control-allow-private-network", b"true"))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_wrapper)


def create_app(state: ServerState, static_dir: Optional[str] = None) -> Starlette:
    """static_dir 给定时，同时托管网页构建产物（vite base 固定 /spikevis/）：
    浏览器直接打开本服务就是同源访问，没有跨源与 https 页面请求本机 http 的问题。"""
    service = SimulationService(allow_custom=state.allow_custom)
    routes: List[Route] = []
    if static_dir:
        routes.append(Route("/", lambda req: RedirectResponse(url="/spikevis/", status_code=302)))
    routes += [
        Route("/health", health, methods=["GET"]),
        Route(
            "/capabilities",
            _make_capabilities_endpoint(service),
            methods=["GET"],
        ),
        Route("/check", _make_endpoint(service, "check"), methods=["POST"]),
        Route("/run", _make_endpoint(service, "run"), methods=["POST"]),
        Route(
            "/export-data",
            _make_export_endpoint(service, "export_data", "application/x-hdf5", "run-data.hdf5"),
            methods=["POST"],
        ),
        Route(
            "/export-nwb",
            _make_export_endpoint(service, "export_nwb", "application/x-nwb", "run-spikes.nwb"),
            methods=["POST"],
        ),
    ]
    if static_dir:
        routes.append(Mount("/spikevis", app=StaticFiles(directory=static_dir, html=True)))
    app = Starlette(
        routes=routes,
        middleware=[
            # 顺序：列表里靠前的是外层。私有网络放行头必须连 CORS 预检响应也带上，
            # 所以它包在 CORS 外面；CORS 负责放行浏览器跨源访问本机服务（线上版页面 /
            # dev server）。令牌鉴权走请求头、不用 cookie，放行任意 Origin 不扩大权限面
            Middleware(PrivateNetworkHeadersMiddleware),
            Middleware(
                CORSMiddleware,
                allow_origins=["*"],
                allow_methods=["GET", "POST", "OPTIONS"],
                allow_headers=["*"],
                expose_headers=["*"],
                # 浏览器"公网页面访问本机地址"（Private Network Access）：预检里带
                # Access-Control-Request-Private-Network 时必须显式放行，否则预检 400
                allow_private_network=True,
                max_age=3600,
            ),
        ],
        exception_handlers={
            APIError: api_error_handler,
            404: not_found,
            405: method_not_allowed,
        },
    )
    app.state.server_state = state
    return app
