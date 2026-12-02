"""统一错误封装：所有接口错误都返回 {error: {code, message, detail?}}。

状态码约定（冻结契约）：
- 400 bad-request / bad-input / bad-nir / unknown-backend / unknown-node / custom-unsupported
- 401 unauthorized（无令牌或令牌错）
- 403 custom-disabled（未开 --allow-custom 却带 custom）
- 404 not-found（未知路由）
- 413 too-large（规模守卫）
- 503 busy（并发排队超过 timeout_s）
- 500 backend-error / internal
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class APIError(Exception):
    """携带 HTTP 状态码与机器可读 code 的异常。"""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        detail: Optional[Any] = None,
        message_code: Optional[str] = None,
        message_params: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.detail = detail
        self.message_code = message_code
        self.message_params = dict(message_params) if message_params else None

    def to_payload(self) -> Dict[str, Any]:
        err: Dict[str, Any] = {"code": self.code, "message": self.message}
        if self.message_code is not None:
            err["message_code"] = self.message_code
        if self.message_params:
            err["message_params"] = dict(self.message_params)
        if self.detail is not None:
            err["detail"] = self.detail
        return {"error": err}


def bad_request(message: str, code: str = "bad-request", detail: Any = None) -> APIError:
    return APIError(400, code, message, detail)


def bad_input(message: str, detail: Any = None) -> APIError:
    return APIError(400, "bad-input", message, detail)


def bad_nir(message: str, detail: Any = None) -> APIError:
    return APIError(400, "bad-nir", message, detail)


def unauthorized(message: str = "缺少或无效的访问令牌") -> APIError:
    return APIError(401, "unauthorized", message, message_code="error.unauthorized")


def custom_disabled() -> APIError:
    return APIError(
        403,
        "custom-disabled",
        "本服务未开启 --allow-custom，不接受 custom 模块",
        message_code="error.customDisabled",
    )


def too_large(message: str, detail: Any = None) -> APIError:
    return APIError(413, "too-large", message, detail)


def unknown_backend(name: str) -> APIError:
    return APIError(
        400,
        "unknown-backend",
        f"未知后端: {name!r}",
        message_code="error.unknownBackend",
        message_params={"name": name},
    )


def backend_error(message: str, detail: Any = None) -> APIError:
    return APIError(500, "backend-error", message, detail)


def busy(message: str) -> APIError:
    return APIError(503, "busy", message)


def internal(message: str, detail: Any = None) -> APIError:
    return APIError(500, "internal", message, detail)
