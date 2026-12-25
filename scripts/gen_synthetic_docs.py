"""生成“某部门/城市版本”的合成制度文档（零 LLM 成本，规则见 synth_spec.py）。

规模：
    --entities 5   → 6 份基础文档 × 5 实体 = 30 份（小规模冒烟）
    --entities 50  → 6 × 50 = 300 份（中规模）
    --entities 200 → 1200 份（更大，视需要）

用法：
    python scripts/gen_synthetic_docs.py --entities 50 --out eval/docs_medium
    python scripts/gen_synthetic_docs.py --entities 5  --out eval/docs_small

每份合成文档会把“改过的数字/事实”写进 <out>/_meta.jsonl，
gen_eval_ext.py 用它自动生成有 ground truth 的评测题。
"""
import argparse
import json
from pathlib import Path

from synth_spec import ENTITIES, build_doc

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "eval" / "docs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", type=int, default=50, help="用多少个实体（6 份基础文档 × 实体数）")
    ap.add_argument("--out", default=str(BASE / "eval" / "docs_medium"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # 清掉旧产物（只清这个输出目录里的 md / meta，避免混入上次生成的文件）
    for old in list(out.glob("*.md")) + list(out.glob("_meta.jsonl")):
        old.unlink()

    entities = ENTITIES[: args.entities]
    bases = sorted(SRC.glob("*.md"))
    metas = []
    for e_idx, entity in enumerate(entities):
        for base_path in bases:
            base_text = base_path.read_text(encoding="utf-8")
            text, facts = build_doc(base_path.name, base_text, entity, e_idx)
            name = f"{base_path.stem}_{e_idx:02d}.md"
            (out / name).write_text(text, encoding="utf-8")
            metas.append(
                {
                    "doc": name,
                    "base_doc": base_path.name,
                    "entity": entity,
                    "variant": e_idx,
                    "chunk_count": None,  # 入库后由上传接口填
                    "facts": [{**f, "doc": name, "entity": entity} for f in facts],
                }
            )

    with (out / "_meta.jsonl").open("w", encoding="utf-8") as fw:
        for m in metas:
            fw.write(json.dumps(m, ensure_ascii=False) + "\n")

    total_facts = sum(len(m["facts"]) for m in metas)
    print(
        json.dumps(
            {"entities": len(entities), "docs": len(metas), "facts": total_facts, "out": str(out)},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
