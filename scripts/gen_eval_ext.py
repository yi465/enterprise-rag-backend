"""扩充评测集骨架（在现有 20 条基础上增加，目标 60 / 300 条）。

两种生成方式：
  1) 模板法（零成本）：基于 facts 出 simple / complex / multihop 题；
  2) LLM 法：把 chunk 发给 DeepSeek，按 QA_PROMPT 输出 JSON，再用 validate_item 校验。

用法：
    python scripts/gen_eval_ext.py --validate eval/qa_dataset_ext.jsonl
"""
import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE / "eval" / "docs_synth"  # 没有合成文档时可改成 eval/docs
OUT = BASE / "eval" / "qa_dataset_ext.jsonl"

QA_PROMPT = """你是 RAG 评测集构建助手。给定文档片段（doc={doc_name}, chunk={chunk_index}）：
{chunk_text}

请生成 {n} 条中文评测问题，输出 JSON 数组，每条包含：
- question / type(simple|complex|multihop|long_context|no_answer) / answerable
- expected_doc / required_keywords（从原文逐字抄）/ gold_answer（不超过 40 字）

要求：
1. answerable=true 的题必须仅凭这个片段能回答，required_keywords 必须逐字出现在片段里；
2. answerable=false 的题问一个“公司制度里也没有”的问题，expected_doc=null、required_keywords=[]；
3. 不出“是/否”题；问题口语化、多样化；只输出 JSON 数组，不要解释。"""


def load_docs(folder: Path) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in folder.glob("*.md")}


def validate_item(item: dict, docs: dict[str, str]) -> bool:
    """答案题：expected_doc 存在且 required_keywords 逐字出现在该文档里。
    无答案题：expected_doc 必须为 None。"""
    if item.get("answerable"):
        doc = docs.get(item.get("expected_doc", ""))
        if doc is None:
            return False
        return all(k in doc for k in item.get("required_keywords", []))
    return item.get("expected_doc") is None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", help="校验已有 jsonl 的关键词/文档对应")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    docs = load_docs(DOCS_DIR)
    if not docs:
        docs = load_docs(BASE / "eval" / "docs")
    print(f"docs loaded: {len(docs)}")

    if args.validate:
        rows = [
            json.loads(line)
            for line in Path(args.validate).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        bad = [r.get("id") for r in rows if not validate_item(r, docs)]
        print(json.dumps({"checked": len(rows), "bad": len(bad), "bad_ids": bad[:10]}, ensure_ascii=False))
        return

    # TODO: 遍历 docs/chunks，按 QA_PROMPT 调 LLM 生成；validate_item 通过才写入 OUT。
    raise SystemExit("TODO: 先实现 LLM/模板出题；生成后用 --validate 校验")


if __name__ == "__main__":
    main()
