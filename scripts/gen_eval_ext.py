"""从合成文档的 _meta.jsonl 生成评测集（模板法、零 LLM 成本、带 ground truth 校验）。

默认是中规模 300 条：simple 150 + complex 60 + multihop 30 + no_answer 40 + long_context 20。
用法：
    python scripts/gen_eval_ext.py --docs eval/docs_medium --out eval/qa_dataset_medium.jsonl
    python scripts/gen_eval_ext.py --docs eval/docs_small --out eval/qa_dataset_small.jsonl \
        --simple 30 --complex 12 --multihop 6 --no-answer 8 --long-context 4
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from synth_spec import NO_ANSWER_TOPICS

BASE = Path(__file__).resolve().parent.parent

LONG_CONTEXT_PREFIXES = [
    "我们部门下个月要安排一批同事出差并处理报销，作为新入职的行政助理，我想先确认一下规定：",
    "我下周要入职新公司，想提前了解清楚公司制度，免得报到时手忙脚乱：",
    "最近在整理部门的制度学习材料，有几条不太确定，想对照公司最新制度确认：",
    "领导让我帮忙核对一下新员工的入职和考勤要求，有几个细节我怕记错：",
]


def load_data(docs_dir: Path):
    docs = {p.name: p.read_text(encoding="utf-8") for p in docs_dir.glob("*.md")}
    metas = [
        json.loads(line)
        for line in (docs_dir / "_meta.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return docs, metas


def validate_item(item: dict, docs: dict[str, str]) -> bool:
    """校验 ground truth：关键词是否真在文档里、无答案题的关键词是否真不在任何文档里。"""
    if item["answerable"]:
        doc = docs.get(item.get("expected_doc", ""))
        if doc is None:
            return False
        kws = item.get("required_keywords", [])
        if item["type"] == "multihop":
            # 多跳：关键词来自两篇文档，要求在语料里都能找到
            return all(any(k in text for text in docs.values()) for k in kws)
        # 其余题：关键词必须逐字出现在 expected_doc 里
        return all(k in doc for k in kws)
    # 无答案题：expected_doc 必须为 None，且 forbidden_keywords 不能出现在任何文档里
    forb = item.get("forbidden_keywords", [])
    return item.get("expected_doc") is None and all(k not in text for text in docs.values() for k in forb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=str(BASE / "eval" / "docs_medium"))
    ap.add_argument("--out", default=str(BASE / "eval" / "qa_dataset_medium.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--simple", type=int, default=150)
    ap.add_argument("--complex", type=int, default=60)
    ap.add_argument("--multihop", type=int, default=30)
    ap.add_argument("--no-answer", dest="no_answer", type=int, default=40)
    ap.add_argument("--long-context", dest="long_context", type=int, default=20)
    args = ap.parse_args()

    docs_dir = Path(args.docs)
    docs, metas = load_data(docs_dir)
    rng = random.Random(args.seed)

    entities = [m["entity"] for m in metas if m.get("entity")]
    entities = list(dict.fromkeys(entities))

    # 收集所有金标事实（实体, 文档, 问题, 关键词）
    facts = []
    for m in metas:
        for f in m.get("facts", []):
            facts.append({"doc": m["doc"], "base": m["base_doc"], "entity": m["entity"], **f})

    items: list[dict] = []
    seen_questions: set[str] = set()

    def add(qtype, question, answerable, expected_doc, keywords, forbidden=None):
        if question in seen_questions:
            return False
        seen_questions.add(question)
        item = {
            "id": f"{qtype[:2]}{len(items) + 1:03d}",
            "question": question,
            "type": qtype,
            "answerable": answerable,
            "expected_doc": expected_doc,
            "required_keywords": keywords,
            "gold_answer": "",
            "source": "template",
        }
        if forbidden is not None:
            item["forbidden_keywords"] = forbidden
        items.append(item)
        return True

    # ---- 1) simple：一个事实一问，带上实体名（区分同名的 50 份制度） ----
    shuffled = facts[:]
    rng.shuffle(shuffled)
    for f in shuffled:
        if sum(1 for x in items if x["type"] == "simple") >= args.simple:
            break
        add("simple", f"在{f['entity']}，{f['question']}", True, f["doc"], f["keywords"])

    # ---- 2) complex：同一份文档里两个事实合成一问 ----
    by_doc: dict[str, list[dict]] = {}
    for f in facts:
        by_doc.setdefault(f["doc"], []).append(f)
    doc_names = list(by_doc)
    rng.shuffle(doc_names)
    for doc_name in doc_names:
        if sum(1 for x in items if x["type"] == "complex") >= args.complex:
            break
        fs = by_doc[doc_name]
        pairs = [(fs[i], fs[j]) for i in range(len(fs)) for j in range(i + 1, len(fs))]
        rng.shuffle(pairs)
        for a, b in pairs:
            if sum(1 for x in items if x["type"] == "complex") >= args.complex:
                break
            q = f"在{a['entity']}，{a['question'].rstrip('？')}？另外，{b['question']}"
            add("complex", q, True, a["doc"], a["keywords"] + b["keywords"])

    # ---- 3) multihop：同一实体两份不同文档的事实拼一问 ----
    by_entity: dict[str, list[dict]] = {}
    for f in facts:
        by_entity.setdefault(f["entity"], []).append(f)
    ent_names = list(by_entity)
    rng.shuffle(ent_names)
    for ent in ent_names:
        if sum(1 for x in items if x["type"] == "multihop") >= args.multihop:
            break
        fs = by_entity[ent]
        combos = [
            (fs[i], fs[j])
            for i in range(len(fs))
            for j in range(i + 1, len(fs))
            if fs[i]["base"] != fs[j]["base"]
        ]
        rng.shuffle(combos)
        for a, b in combos:
            if sum(1 for x in items if x["type"] == "multihop") >= args.multihop:
                break
            q = f"在{ent}，{a['question']}另外，{b['question']}"
            add("multihop", q, True, a["doc"], a["keywords"] + b["keywords"])

    # ---- 4) long_context：事实题前面加一段长背景 ----
    shuffled = facts[:]
    rng.shuffle(shuffled)
    for f in shuffled:
        if sum(1 for x in items if x["type"] == "long_context") >= args.long_context:
            break
        prefix = rng.choice(LONG_CONTEXT_PREFIXES)
        q = f"{prefix}在{f['entity']}，{f['question']}"
        add("long_context", q, True, f["doc"], f["keywords"])

    # ---- 5) no_answer：文档里完全不存在的主题（校验 forbidden_keywords 不在语料里） ----
    combos = [(ent, topic, kw) for ent in entities for topic, kw in NO_ANSWER_TOPICS]
    rng.shuffle(combos)
    for ent, topic, kw in combos:
        if sum(1 for x in items if x["type"] == "no_answer") >= args.no_answer:
            break
        add("no_answer", f"在{ent}，{topic}是怎么规定的？", False, None, [], forbidden=[kw])

    # ---- 校验 ----
    bad = [it["id"] for it in items if not validate_item(it, docs)]
    if bad:
        raise SystemExit(f"生成的题目有 ground truth 校验失败: {bad[:10]}")

    out = Path(args.out)
    out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    summary = {
        "total": len(items),
        "by_type": dict(Counter(x["type"] for x in items)),
        "answerable": sum(1 for x in items if x["answerable"]),
        "docs": len(docs),
        "out": str(out),
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
