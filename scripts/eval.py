"""离线评测：跑 20 条问答集，统计检索命中率 / 关键词命中率 / 拒答率 / 延迟 + Bad Case。

用法（在项目目录下）：
    docker compose exec api python scripts/eval.py --tag v1 --prompt-version v1
    docker compose exec api python scripts/eval.py --tag v2 --prompt-version v2
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from app.db import SessionLocal
from app.services.langchain_agent import answer_question_agent
from app.services.langchain_rag import answer_question_langchain
from app.services.rag import answer_question

BASE = Path(__file__).resolve().parent.parent
DATASET = BASE / "eval" / "qa_dataset.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1", help="报告文件名后缀，例如 v1 / v2")
    parser.add_argument("--prompt-version", default=None, help="v1 或 v2；不传则用 .env 的 PROMPT_VERSION")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dataset", default=str(DATASET), help="评测集 jsonl，默认 eval/qa_dataset.jsonl")
    parser.add_argument("--engine", default="native", choices=["native", "langchain", "agent"])
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟用）")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]

    db = SessionLocal()
    hit = kw_hit = answerable = unanswerable = refused = 0
    latencies: list[float] = []
    bad_cases: list[dict] = []
    answers: list[dict] = []

    try:
        for row in rows:
            t0 = time.perf_counter()
            try:
                if args.engine == "langchain":
                    res = answer_question_langchain(
                        db, row["question"], top_k=args.top_k, prompt_version=args.prompt_version
                    )
                elif args.engine == "agent":
                    res = answer_question_agent(db, row["question"], top_k=args.top_k)
                else:
                    res = answer_question(
                        db,
                        row["question"],
                        top_k=args.top_k,
                        prompt_version=args.prompt_version,
                    )
            except Exception as e:  # 单条出错不影响整份评测
                res = {
                    "answer": "",
                    "citations": [],
                    "degraded": True,
                    "reason": f"error:{type(e).__name__}",
                }
            latency_ms = (time.perf_counter() - t0) * 1000
            latencies.append(latency_ms)
            answers.append({"id": row["id"], "question": row["question"], "answer": res["answer"][:400]})
            cited_docs = sorted({c["filename"] for c in res["citations"]})

            if row["answerable"]:
                answerable += 1
                is_hit = row["expected_doc"] in cited_docs
                kw_ok = all(k in res["answer"] for k in row.get("required_keywords", []))
                hit += int(is_hit)
                kw_hit += int(kw_ok)
                if not is_hit or not kw_ok or res["degraded"]:
                    bad_cases.append(
                        {
                            "id": row["id"],
                            "question": row["question"],
                            "type": "answer_miss",
                            "hit": is_hit,
                            "keywords_ok": kw_ok,
                            "degraded": res["degraded"],
                            "reason": res["reason"],
                            "cited_docs": cited_docs,
                            "answer": res["answer"][:300],
                        }
                    )
            else:
                unanswerable += 1
                # 只要答案里明确说“无法回答”就算正确拒答（检索片段作为参考可以保留）
                is_refused = "无法回答" in res["answer"]
                refused += int(is_refused)
                if not is_refused:
                    bad_cases.append(
                        {
                            "id": row["id"],
                            "question": row["question"],
                            "type": "should_refuse",
                            "cited_docs": cited_docs,
                            "answer": res["answer"][:300],
                        }
                    )

        report = {
            "tag": args.tag,
            "engine": args.engine,
            "dataset": str(dataset_path),
            "prompt_version": args.prompt_version or "default",
            "n": len(rows),
            "answerable": answerable,
            "unanswerable": unanswerable,
            "hit_rate": round(hit / answerable, 3) if answerable else 0,
            "keyword_hit_rate": round(kw_hit / answerable, 3) if answerable else 0,
            "refusal_rate": round(refused / unanswerable, 3) if unanswerable else 0,
            "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0,
            "bad_case_count": len(bad_cases),
            "bad_cases": bad_cases,
            "answers": answers,
        }
        out = BASE / "eval" / f"report_{args.tag}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k not in ("bad_cases", "answers")}, ensure_ascii=False))
        print("report saved:", out)
        if bad_cases:
            print("bad cases:")
            for b in bad_cases:
                print(" -", json.dumps(b, ensure_ascii=False)[:300])
    finally:
        db.close()


if __name__ == "__main__":
    main()
