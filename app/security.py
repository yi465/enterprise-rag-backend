"""简单的 API Key 鉴权（演示用）：除 /healthz 外，接口都要带请求头 X-API-Key。

- 普通 key（API_KEY）：可以上传、查询、检索、问答
- 管理员 key（ADMIN_API_KEY）：额外可以删除文档
- 缺/错 key → 401；普通 key 做管理员操作 → 403
"""
from fastapi import Header, HTTPException

from app.config import settings


def _check_key(x_api_key: str | None) -> str:
    if not x_api_key or x_api_key not in (settings.api_key, settings.admin_api_key):
        raise HTTPException(status_code=401, detail="缺少或无效的 API Key（请求头 X-API-Key）")
    return x_api_key


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    return _check_key(x_api_key)


def require_admin_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    key = _check_key(x_api_key)
    if key != settings.admin_api_key:
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return key
