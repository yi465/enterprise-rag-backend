"""批量上传合成文档（带 X-API-Key，可选先清空旧文档）。

用法（在项目目录下，容器里跑）：
    docker compose exec -T api python scripts/upload_docs.py --docs-dir eval/docs_medium --wipe
    docker compose exec -T api python scripts/upload_docs.py --docs-dir eval/docs_medium --concurrency 4

说明：
- 每个文件调 POST /api/v1/documents（解析→切块→embedding→入库）；
- 会先等 /healthz 通了再开始（避免刚重建容器就发请求报 Empty reply）；
- --wipe 会先用管理员 key 删除现有全部文档（DELETE /documents/{id}）。
"""
import argparse
import asyncio
import time
from pathlib import Path

import httpx

BASE = Path(__file__).resolve().parent.parent


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-dir", default=str(BASE / "eval" / "docs_medium"))
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--api-key", default="local-dev-key")
    ap.add_argument("--admin-key", default="local-admin-key")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--wipe", action="store_true", help="先删除全部已有文档")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    user_headers = {"X-API-Key": args.api_key}
    admin_headers = {"X-API-Key": args.admin_key}
    limits = httpx.Limits(max_connections=args.concurrency + 5, max_keepalive_connections=args.concurrency + 5)

    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        # 1) 等 API 就绪
        for _ in range(30):
            try:
                r = await client.get(base + "/healthz")
                if r.status_code == 200:
                    break
            except Exception:
                pass
            await asyncio.sleep(1)
        else:
            raise SystemExit("API 没就绪（/healthz 不通），先 docker compose up -d --build")

        # 2) 可选：清空旧文档（普通 key 列表 + 管理员 key 删除）
        if args.wipe:
            r = await client.get(base + "/api/v1/documents", headers=user_headers)
            r.raise_for_status()
            ids = [d["id"] for d in r.json()]
            print(f"清空旧文档: {len(ids)} 份", flush=True)
            sem_del = asyncio.Semaphore(10)

            async def delete_one(doc_id: str) -> None:
                async with sem_del:
                    try:
                        await client.delete(base + f"/api/v1/documents/{doc_id}", headers=admin_headers)
                    except Exception as e:
                        print("delete error", doc_id, type(e).__name__)

            await asyncio.gather(*(delete_one(i) for i in ids))

        # 3) 并发上传
        files = sorted(Path(args.docs_dir).glob("*.md"))
        print(f"待上传: {len(files)} 份", flush=True)
        if not files:
            raise SystemExit("没有 md 文件")
        sem = asyncio.Semaphore(args.concurrency)
        ok = fail = 0
        errors: list[tuple] = []
        t0 = time.perf_counter()

        async def upload_one(p: Path) -> None:
            nonlocal ok, fail
            async with sem:
                try:
                    r = await client.post(
                        base + "/api/v1/documents",
                        headers=user_headers,
                        files={"file": (p.name, p.read_bytes(), "text/markdown")},
                    )
                    if r.status_code == 200:
                        ok += 1
                    else:
                        fail += 1
                        if len(errors) < 10:
                            errors.append((p.name, r.status_code, r.text[:120]))
                except Exception as e:
                    fail += 1
                    if len(errors) < 10:
                        errors.append((p.name, type(e).__name__))
                done = ok + fail
                if done % 20 == 0:
                    print(f"progress {done}/{len(files)} ok={ok} fail={fail} t={time.perf_counter() - t0:.1f}s", flush=True)

        await asyncio.gather(*(upload_one(p) for p in files))
        print(f"DONE ok={ok} fail={fail} elapsed={time.perf_counter() - t0:.1f}s", flush=True)
        for e in errors:
            print("ERR", e)


if __name__ == "__main__":
    asyncio.run(main())
