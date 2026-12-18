"""Score retrieval on data/eval/retrieval_check.yaml (Recall@1 and Recall@4 per language).

No LLM calls: the router rewrites (query_msa, query_en) are stored in the check set.

  uv run python scripts/eval_retrieval.py --queries original         # the patient's text only
  uv run python scripts/eval_retrieval.py --queries two              # query_en + query_msa
  uv run python scripts/eval_retrieval.py --queries three --show-misses
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.infrastructure.embeddings.bge_m3 import BgeM3Embeddings  # noqa: E402
from app.infrastructure.vectorstore.chroma_store import ChromaStore  # noqa: E402
from app.services.retrieval import Retriever  # noqa: E402

CHECK_SET = Path("data/eval/retrieval_check.yaml")
KB = Path("data/medical_kb/conditions.jsonl")
MODES = {
    "original": lambda q: [q["query"]],
    "msa": lambda q: [q["query_msa"]],
    "en": lambda q: [q["query_en"]],
    "two": lambda q: [q["query_en"], q["query_msa"]],
    "three": lambda q: [q["query"], q["query_en"], q["query_msa"]],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queries", choices=list(MODES), default="two")
    parser.add_argument("--show-misses", action="store_true")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    items = yaml.safe_load(CHECK_SET.read_text(encoding="utf-8"))["queries"]
    known = {json.loads(line)["id"] for line in KB.read_text(encoding="utf-8").splitlines() if line}
    unknown = sorted({q["expected"] for q in items if q["expected"]} - known)
    if unknown:
        print(f"check set names unknown entries: {unknown}")
        return 1

    s = get_settings()
    retriever = Retriever(
        BgeM3Embeddings(s.EMBEDDING_MODEL), ChromaStore(s.CHROMA_DIR), top_k=s.RETRIEVAL_TOP_K
    )
    stats: dict[str, list[int]] = {}
    misses = []
    hit_scores: list[float] = []  # score of the expected entry when it ranks first
    outside: list[tuple[str, str, float]] = []  # best score for queries with no KB entry
    for q in items:
        ranked = retriever.rank(MODES[args.queries](q))
        if q["expected"] is None:
            best = ranked[0] if ranked else None
            outside.append((q["id"], best.entry_id if best else "-", best.score if best else 0))
            continue
        ids = [r.entry_id for r in ranked]
        rank = ids.index(q["expected"]) + 1 if q["expected"] in ids else None
        hits = stats.setdefault(q["lang"], [0, 0, 0])
        hits[0] += 1
        hits[1] += rank == 1
        hits[2] += rank is not None and rank <= 4
        if rank == 1:
            hit_scores.append(ranked[0].score)
        if rank != 1:
            top = ", ".join(f"{r.entry_id} {r.score:.3f}" for r in ranked[:3])
            misses.append(f"  {q['id']} expected {q['expected']} at rank {rank}: {top}")

    print(f"queries={args.queries}")
    for lang, (n, r1, r4) in stats.items():
        print(f"  {lang}: n={n}  Recall@1={r1 / n:.2f}  Recall@4={r4 / n:.2f}")
    if hit_scores and outside:
        print(
            f"  correct top-1 scores: min={min(hit_scores):.3f} "
            f"p10={sorted(hit_scores)[len(hit_scores) // 10]:.3f} max={max(hit_scores):.3f}"
        )
        print("  not in KB, best score: " + ", ".join(f"{i} {e} {sc:.3f}" for i, e, sc in outside))
    if args.show_misses and misses:
        print("not at rank 1:\n" + "\n".join(misses))
    return 0


if __name__ == "__main__":
    sys.exit(main())
