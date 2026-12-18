"""Quick retrieval check against the Chroma index. No LLM calls.

uv run python scripts/query_kb.py "صداع وحرارة"
uv run python scripts/query_kb.py "my chest hurts when I climb stairs" --k 5 --lang en
uv run python scripts/query_kb.py "صداع وحرارة" --expect headache_fever --top 3  # exit 1 on miss
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.infrastructure.embeddings.bge_m3 import BgeM3Embeddings  # noqa: E402
from app.infrastructure.vectorstore.chroma_store import ChromaStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("queries", nargs="+")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--lang", choices=["en", "ar"])
    parser.add_argument("--expect", help="entry id that must appear in the top --top results")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    embedder = BgeM3Embeddings(settings.EMBEDDING_MODEL)
    store = ChromaStore(settings.CHROMA_DIR)
    where = {"lang": args.lang} if args.lang else None

    ok = True
    for q in args.queries:
        hits = store.query(embedder.embed_query(q), k=args.k, where=where)
        print(f"\nquery: {q}")
        for rank, h in enumerate(hits, 1):
            print(f"  {rank}. {h.score:.3f}  {h.id:<32} {h.metadata.get('title')}")
        if args.expect:
            top_ids = [h.metadata.get("entry_id") for h in hits[: args.top]]
            found = args.expect in top_ids
            ok &= found
            print(f"  expect {args.expect} in top {args.top}: {'PASS' if found else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
