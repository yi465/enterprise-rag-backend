"""合成文档生成骨架：从 eval/docs 的 6 份基础文档派生更多“版本”。

现在是零成本模板法（只加版本头）；真正扩容时在 mutate_doc() 里改金额/天数/城市，
并把改动写进 facts，供 gen_eval_ext.py 生成 ground truth。

用法：
    python scripts/gen_synthetic_docs.py --copies 5        # 6*5 = 30 份
    python scripts/gen_synthetic_docs.py --copies 50 --out eval/docs_synth   # 300 份
"""
import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "eval" / "docs"
DEFAULT_OUT = BASE / "eval" / "docs_synth"


def mutate_doc(text: str, variant: int) -> tuple[str, dict]:
    """返回 (新文档正文, 本副本的元数据/金标事实)。"""
    # TODO：按 variant 修改具体数值（比如住宿上限 500 -> 500 + 50*variant），
    #       同时把新数值写进 meta["facts"]，QA 生成时用它出题。
    year = 2024 + variant % 3
    version = f"v{variant + 1}.0"
    header = f"> 版本：{version}｜生效日期：{year}-01-01（合成测试数据）\n\n"
    return header + text, {"variant": variant, "version": version, "year": year, "facts": []}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=5, help="每份基础文档派生几份")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metas = []
    for p in sorted(SRC.glob("*.md")):
        base = p.read_text(encoding="utf-8")
        for v in range(args.copies):
            text, meta = mutate_doc(base, v)
            name = f"{p.stem}_s{v + 1:03d}.md"
            (out / name).write_text(text, encoding="utf-8")
            meta.update({"doc": name, "base_doc": p.name})
            metas.append(meta)

    (out / "_meta.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in metas), encoding="utf-8"
    )
    print(f"generated {len(metas)} docs -> {out}")


if __name__ == "__main__":
    main()
