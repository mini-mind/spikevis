"""鉴权：除 /health 外所有接口都要 Authorization: Bearer <token>。

- 令牌在启动时生成（secrets.token_hex）并打印，或由 --token 指定；
- 比较用 hmac.compare_digest，避免时序侧信道；
- 未带 Authorization、格式不对、令牌不匹配都返回 401。
"""

from __future__ import annotations

import hmac
import secrets
from typing import Optional

from starlette.requests import Request

from .errors import unauthorized


def generate_token() -> str:
    """生成随机令牌（64 位十六进制字符）。"""
    return secrets.token_hex(32)


class BearerAuth:
    """按启动时设定的令牌校验请求。"""

    def __init__(self, token: str):
        self.token = token.encode("utf-8")

    def check_request(self, request: Request) -> None:
        """校验失败抛 APIError(401)，通过则返回 None。"""
        header: Optional[str] = request.headers.get("authorization")
        if header is None:
            raise unauthorized("缺少 Authorization 头")
        parts = header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise unauthorized("Authorization 头格式应为: Bearer <token>")
        supplied = parts[1].strip().encode("utf-8")
        if not hmac.compare_digest(supplied, self.token):
            raise unauthorized("访问令牌不正确")
