"""轻量压测骨架（asyncio + httpx，无需新依赖）。

用法（在项目容器里跑，或者在装了 httpx 的机器上跑）：
    python scripts/load_test.py --endpoint /api/v1/retrieve --users 20 --duration 60 --ramp 15
    python scripts/load_test.py --endpoint /api/v1/qa/ask --users 5 --duration 60
    # 用本地 /eval 里的问句文件（每行 {"question": "...", "weight": 1}）；不传就用内置样例

输出：总请求数、QPS、P50/P95/P99、状态码分布、错误类型分布。
"""
import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx

BASE = Path(__file__).resolve().parent.parent
DEFAULT_QUERIES = [
    "一线城市出差住宿标准是多少？",
    "二线城市出差住宿标准是多少？",
    "密码多久需要更换一次？",
    "笔记本电脑每几年更换一次？",
    "火星基地的年假怎么计算？",
]


def load_queries(path: str | None) -> list[dict]:
    if path:
        p = Path(path)
        if p.exists():
            rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
            if rows:
                return rows
    return [{"question": q, "weight": 1} for q in DEFAULT_QUERIES]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = min(len(values) - 1, max(0, int(round((p / 100) * (len(values) - 1)))))
    return values[k]


async def worker(name: int, client: httpx.AsyncClient, url: str, headers: dict,
                 queries: list[dict], weights: list[float], end_at: float,
                 stats: dict) -> None:
    while time.perf_counter() < end_at:
        q = random.choices(queries, weights=weights, k=1)[0]["question"]
        t0 = time.perf_counter()
        try:
            r = await client.post(url, json={"question": q}, headers=headers)
            dt = (time.perf_counter() - t0) * 1000
            stats["latencies"].append(dt)
            stats["codes"][str(r.status_code)] = stats["codes"].get(str(r.status_code), 0) + 1
            if r.status_code >= 500:
                stats["errors"]["5xx"] = stats["errors"].get("5xx", 0) + 1
            if r.status_code == 200:
                # 缓存命中统计：接口返回体里有 "cached": true/false
                try:
                    payload = r.json()
                    if isinstance(payload, dict) and payload.get("cached") is True:
                        stats["cached_hits"] += 1
                    else:
                        stats["uncached"] += 1
                except Exception:
                    pass
        except Exception as e:  # 超时/连接错误
            stats["errors"][type(e).__name__] = stats["errors"].get(type(e).__name__, 0) + 1
        await asyncio.sleep(0)  # 让出事件循环


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--api-key", default="local-dev-key")
    ap.add_argument("--endpoint", default="/api/v1/retrieve")
    ap.add_argument("--queries", default=None, help="jsonl 文件，每行 {'question':..., 'weight':...}")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--ramp", type=int, default=10, help="多少秒内逐步加满并发")
    ap.add_argument("--duration", type=int, default=30, help="总时长（秒）")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--no-cache", action="store_true", help="发 X-No-Cache: 1，强制走冷路径（不读/不写缓存）")
    args = ap.parse_args()

    url = args.base_url.rstrip("/") + args.endpoint
    queries = load_queries(args.queries)
    weights = [float(q.get("weight", 1)) for q in queries]
    headers = {"X-API-Key": args.api_key}
    if args.no_cache:
        headers["X-No-Cache"] = "1"
    stats = {"latencies": [], "codes": {}, "errors": {}, "cached_hits": 0, "uncached": 0}

    limits = httpx.Limits(max_connections=args.users + 5, max_keepalive_connections=args.users + 5)
    start = time.perf_counter()
    end_at = start + args.duration
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        tasks = []
        for i in range(args.users):
            if args.ramp > 0 and i > 0:
                await asyncio.sleep(args.ramp / max(1, args.users))
            tasks.append(asyncio.create_task(
                worker(i, client, url, headers, queries, weights, end_at, stats)
            ))
        await asyncio.gather(*tasks)

    elapsed = time.perf_counter() - start
    lat = stats["latencies"]
    total = len(lat) + sum(stats["errors"].values())
    summary = {
        "endpoint": args.endpoint,
        "users": args.users,
        "duration_s": round(elapsed, 1),
        "requests": total,
        "qps": round(total / elapsed, 2) if elapsed else 0,
        "ok_codes": stats["codes"],
        "errors": stats["errors"],
        "cached_hits": stats["cached_hits"],
        "uncached": stats["uncached"],
        "cache_hit_rate": round(
            stats["cached_hits"] / (stats["cached_hits"] + stats["uncached"]), 3
        ) if (stats["cached_hits"] + stats["uncached"]) else 0,
        "p50_ms": round(percentile(lat, 50), 1),
        "p95_ms": round(percentile(lat, 95), 1),
        "p99_ms": round(percentile(lat, 99), 1),
        "avg_ms": round(statistics.mean(lat), 1) if lat else 0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (BASE / "eval" / f"load_report_{int(time.time())}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    asyncio.run(main())
