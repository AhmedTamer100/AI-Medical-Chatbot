"""KB chunking, incremental ingestion and the Chroma store (Phase 2.3)."""

import json
from pathlib import Path

import pytest

from app.domain.knowledge import KBEntry
from app.infrastructure.vectorstore.base import Chunk
from app.infrastructure.vectorstore.chroma_store import ChromaStore
from app.services.kb_chunks import entry_chunks
from scripts.ingest_kb import ingest
from tests.fixtures.fakes import FakeEmbedder, FakeVectorStore

KB = Path("data/medical_kb/conditions.jsonl")


def _entries(n: int = 3) -> list[KBEntry]:
    lines = KB.read_text(encoding="utf-8").splitlines()[:n]
    return [
        KBEntry.model_validate_json(line).model_copy(update={"review_status": "approved"})
        for line in lines
    ]


def words(text: str) -> int:
    return len(text.split())


def test_one_chunk_per_language_when_small() -> None:
    entry = _entries(1)[0]
    chunks = entry_chunks(entry, words, "m")
    assert [c.id for c in chunks] == [f"{entry.id}:en:0", f"{entry.id}:ar:0"]
    en, ar = chunks
    assert en.text.startswith(f"# {entry.en.title}") and ar.text.startswith(f"# {entry.ar.title}")
    assert "## Symptoms" in en.text and "## الأعراض" in ar.text
    assert en.metadata["section"] == "all"
    assert en.metadata["specialty_ids"] == ",".join(entry.specialty_ids)
    assert {"entry_id", "lang", "title", "urgency", "content_hash"} <= set(en.metadata)
    for item in entry.en.red_flags:
        assert item in en.text


def test_large_entry_is_split_by_section_with_title_and_overlap() -> None:
    entry = _entries(1)[0]
    chunks = [
        c
        for c in entry_chunks(entry, words, "m", max_tokens=120, overlap_tokens=10)
        if c.metadata["lang"] == "en"
    ]
    assert len(chunks) > 1
    assert all(c.text.startswith(f"# {entry.en.title}") for c in chunks)
    assert all(c.metadata["section"] != "all" for c in chunks)
    # every section lands in exactly one chunk, in order
    sections = [s for c in chunks for s in str(c.metadata["section"]).split(",")]
    assert sections == [
        "summary",
        "symptoms",
        "possible_causes",
        "self_care",
        "red_flags",
        "when_to_see_doctor",
    ]
    # later chunks start with the tail of the previous one
    assert "…" in chunks[1].text.split("\n\n")[1]


def test_hash_depends_on_text_and_model() -> None:
    entry = _entries(1)[0]
    a = entry_chunks(entry, words, "model-a")[0].metadata["content_hash"]
    b = entry_chunks(entry, words, "model-b")[0].metadata["content_hash"]
    assert a != b


def test_ingest_is_incremental() -> None:
    entries, emb, store = _entries(3), FakeEmbedder(), FakeVectorStore()
    first = ingest(entries, emb, store)
    assert first["embedded"] == first["chunks"] == 6 and store.count() == 6

    second = ingest(entries, emb, store)
    assert second["embedded"] == 0 and second["unchanged"] == 6

    changed = entries[0].model_copy(
        update={"en": entries[0].en.model_copy(update={"summary": "Changed summary."})}
    )
    third = ingest([changed, *entries[1:]], emb, store)
    assert third["embedded"] == 1  # only the English chunk of the changed entry

    fourth = ingest(entries[:2], emb, store)
    assert fourth["deleted"] == 2 and store.count() == 4


def test_ingest_rebuild_reembeds_everything() -> None:
    entries, emb, store = _entries(2), FakeEmbedder(), FakeVectorStore()
    ingest(entries, emb, store)
    assert ingest(entries, emb, store, rebuild=True)["embedded"] == 4


def test_retriever_ranks_entries_and_returns_full_chunk_in_user_language() -> None:
    from app.services.retrieval import Retriever

    entries, emb, store = _entries(5), FakeEmbedder(), FakeVectorStore()
    ingest(entries, emb, store)
    target = entries[2]
    retriever = Retriever(emb, store, top_k=10, final_k=2, min_score=0.0)
    found = retriever.retrieve([target.en.summary, target.ar.summary], lang="ar")
    assert found[0].entry_id == target.id and found[0].lang == "ar"
    assert found[0].text.startswith(f"# {target.ar.title}")
    assert "## " in found[0].text and target.ar.red_flags[0] in found[0].text  # full chunk
    assert len(found) == 2 and len({f.entry_id for f in found}) == 2  # one per entry


def test_retriever_min_score_and_empty_queries() -> None:
    from app.services.retrieval import Retriever

    entries, emb, store = _entries(3), FakeEmbedder(), FakeVectorStore()
    ingest(entries, emb, store)
    assert Retriever(emb, store, min_score=0.99).retrieve(["zzz qqq"], "en") == []
    assert Retriever(emb, store).retrieve(["", "  "], "en") == []


@pytest.fixture
def chroma(tmp_path: Path) -> ChromaStore:
    return ChromaStore(tmp_path / "chroma", collection="test")


def test_chroma_store_roundtrip(chroma: ChromaStore) -> None:
    chunks = [
        Chunk("a:en:0", "alpha", {"entry_id": "a", "lang": "en", "content_hash": "h1"}),
        Chunk("b:ar:0", "beta", {"entry_id": "b", "lang": "ar", "content_hash": "h2"}),
    ]
    chroma.upsert(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert chroma.count() == 2
    assert chroma.hashes() == {"a:en:0": "h1", "b:ar:0": "h2"}

    hits = chroma.query([0.9, 0.1, 0.0], k=2)
    assert hits[0].id == "a:en:0" and hits[0].score > hits[1].score
    assert hits[0].score == pytest.approx(0.9 / (0.82**0.5), abs=1e-3)  # cosine similarity

    only_ar = chroma.query([1.0, 0.0, 0.0], k=2, where={"lang": "ar"})
    assert [h.id for h in only_ar] == ["b:ar:0"]

    chroma.delete(["a:en:0"])
    assert chroma.count() == 1


def test_chroma_query_on_empty_collection(chroma: ChromaStore) -> None:
    assert chroma.query([1.0, 0.0], k=3) == []


def test_kb_file_has_only_approved_entries() -> None:
    statuses = {
        json.loads(line)["review_status"]
        for line in KB.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert statuses == {"approved"}
