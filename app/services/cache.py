"""Redis 缓存封装：检索结果 / 答案缓存 + 文档版本号（用于缓存失效）。

设计：
- 缓存不可用（Redis 挂了/超时）时全部静默降级成“未命中”，不影响主流程；
- key 里带“文档版本号”（上传/删除文档时 INCR 它），旧缓存自然不再被命中，等 TTL 过期；
- 只缓存成功结果，degraded 的降级回答不缓存。
"""
import hashlib
import json
import time

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from app.config import settings

_client: Redis | None = None
DOCS_VERSION_KEY = "rag:docs:version"
# 简易熔断：Redis 第一次失败后，接下来 5 秒内不再尝试（直接当未命中/放行）
_down_until: float = 0.0
_DOWN_SECONDS = 5.0


def redis_available() -> bool:
    """熔断器：还在“宕机冷却期”内就返回 False，避免每个请求都付 DNS 超时。"""
    return time.time() >= _down_until


def mark_redis_down(seconds: float = _DOWN_SECONDS) -> None:
    global _down_until
    _down_until = max(_down_until, time.time() + seconds)


def get_client() -> Redis:
    """懒加载 Redis 客户端；连接/读写超时设短一点，避免 Redis 故障拖慢接口。"""
    global _client
    if _client is None:
        _client = Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1,
            # redis-py 8.x 默认重试 + 退避，Redis 挂时一次请求会累积十几秒；
            # 缓存/限流是“有则更好、没有也不影响正确性”的组件 → 关闭重试，失败立刻降级
            retry=Retry(NoBackoff(), 0),
            retry_on_timeout=False,
        )
    return _client


def make_cache_key(scope: str, payload: dict) -> str:
    """把参数（问题/参数/engine/文档版本等）哈希成一个稳定的缓存 key。"""
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"rag:cache:{scope}:{digest}"


def get_json(key: str):
    """读缓存；未命中/Redis 异常/JSON 损坏/熔断中都返回 None。"""
    if not settings.cache_enabled or not redis_available():
        return None
    try:
        raw = get_client().get(key)
        return json.loads(raw) if raw else None
    except (RedisError, ValueError, TypeError):
        mark_redis_down()
        return None


def set_json(key: str, value, ttl: int | None = None) -> None:
    """写缓存（带 TTL）；任何异常都吞掉，缓存失败不影响接口返回。"""
    if not settings.cache_enabled or not redis_available():
        return
    try:
        ttl = ttl if ttl is not None else settings.cache_ttl_seconds
        get_client().set(key, json.dumps(value, ensure_ascii=False, default=str), ex=ttl)
    except (RedisError, TypeError, ValueError):
        mark_redis_down()


def get_docs_version() -> int:
    """当前文档版本号；Redis 不可用/熔断时返回 0（缓存也读不到，不影响正确性）。"""
    if not redis_available():
        return 0
    try:
        raw = get_client().get(DOCS_VERSION_KEY)
        return int(raw) if raw else 0
    except (RedisError, ValueError, TypeError):
        mark_redis_down()
        return 0


def bump_docs_version() -> None:
    """文档上传/删除后调用：版本号 +1，让所有旧缓存 key 失效。"""
    if not redis_available():
        return
    try:
        get_client().incr(DOCS_VERSION_KEY)
    except RedisError:
        mark_redis_down()
