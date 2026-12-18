"""Index approved KB entries into Chroma with BGE-M3 embeddings. No LLM calls.

Incremental: a chunk is embedded only when it is new or its content hash changed; chunks of
entries that were removed (or are no longer approved) are deleted.

  uv run python scripts/ingest_kb.py            # incremental
  uv run python scripts/ingest_kb.py --rebuild  # re-embed everything
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.domain.knowledge import KBEntry  # noqa: E402
from app.infrastructure.embeddings.base import EmbeddingProvider  # noqa: E402
from app.infrastructure.embeddings.bge_m3 import BgeM3Embeddings  # noqa: E402
from app.infrastructure.vectorstore.base import Chunk, VectorStore  # noqa: E402
from app.infrastructure.vectorstore.chroma_store import ChromaStore  # noqa: E402
from app.services.kb_chunks import entry_chunks  # noqa: E402

KB = Path("data/medical_kb/conditions.jsonl")


def load_approved(path: Path = KB) -> tuple[list[KBEntry], int]:
    entries = [
        KBEntry.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    approved = [e for e in entries if e.review_status == "approved"]
    return approved, len(entries) - len(approved)


def ingest(
    entries: list[KBEntry], embedder: EmbeddingProvider, store: VectorStore, rebuild: bool = False
) -> dict[str, int]:
    chunks: list[Chunk] = []
    for e in entries:
        chunks.extend(entry_chunks(e, embedder.count_tokens, embedder.model_name))

    stored = store.hashes()
    wanted = {c.id for c in chunks}
    stale = sorted(set(stored) - wanted)
    store.delete(stale)

    todo = [c for c in chunks if rebuild or stored.get(c.id) != c.metadata["content_hash"]]
    if todo:
        store.upsert(todo, embedder.embed_documents([c.text for c in todo]))
    return {
        "entries": len(entries),
        "chunks": len(chunks),
        "split_entries": len({c.metadata["entry_id"] for c in chunks if c.id.endswith(":1")}),
        "embedded": len(todo),
        "unchanged": len(chunks) - len(todo),
        "deleted": len(stale),
        "stored": store.count(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="re-embed every chunk")
    args = parser.parse_args()

    settings = get_settings()
    entries, skipped = load_approved()
    if skipped:
        print(f"skipping {skipped} entries that are not approved")
    if not entries:
        print("no approved entries; run scripts/review_kb.py --approve first")
        return 1

    print(f"embedding model: {settings.EMBEDDING_MODEL} (first run downloads ~2.3 GB)")
    started = time.perf_counter()
    stats = ingest(
        entries,
        BgeM3Embeddings(settings.EMBEDDING_MODEL),
        ChromaStore(settings.CHROMA_DIR),
        rebuild=args.rebuild,
    )
    took = time.perf_counter() - started
    print(" | ".join(f"{k}: {v}" for k, v in stats.items()) + f" | {took:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
