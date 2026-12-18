"""Retrieval part: data/eval/retrieval.jsonl against the real BGE-M3 index. No LLM calls.

Same-language mode is what the app does: the router's `query_en` + `query_msa` over every
chunk, then the app's threshold and top-k. Cross-language mode searches only the chunks of the
other language with the patient's own text and its same-language rewrite, to show that an
Arabic question finds English text and the other way round.
"""

import json
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.dependencies import get_embedder, get_vector_store
from app.services.retrieval import Retriever
from scripts.evaluation.common import EVAL_DIR, load_jsonl


def _cross_rank(retriever: Retriever, queries: list[str], lang: str) -> list[tuple[str, float]]:
    best: dict[str, float] = {}
    other = "en" if lang == "ar" else "ar"
    for vector in retriever.embedder.embed_documents(queries):
        for hit in retriever.store.query(vector, k=retriever.top_k, where={"lang": other}):
            entry = str(hit.metadata["entry_id"])
            best[entry] = max(best.get(entry, 0.0), hit.score)
    return sorted(best.items(), key=lambda kv: kv[1], reverse=True)


def _score(expected: list[str], ranked: list[tuple[str, float]], returned: list[str]) -> dict:
    ids = [e for e, _ in ranked]
    rank = next((i + 1 for i, e in enumerate(ids) if e in expected), None)
    hits = [e for e in returned if e in expected]
    return {
        "rank": rank,
        "top": [[e, round(s, 3)] for e, s in ranked[:4]],
        "returned": returned,
        "r1": bool(returned) and returned[0] in expected,
        "r4": bool(hits),
        "p4": len(hits) / len(returned) if returned else 0.0,
        "rr": 1 / rank if rank else 0.0,
    }


def run(path: Path) -> list[dict[str, Any]]:
    s = get_settings()
    retriever = Retriever(
        get_embedder(),
        get_vector_store(),
        top_k=s.RETRIEVAL_TOP_K,
        final_k=s.RETRIEVAL_FINAL_K,
        min_score=s.RETRIEVAL_MIN_SCORE,
    )
    retriever.rank(["warm-up"])  # load the model before timing
    rows = []
    for item in load_jsonl(EVAL_DIR / "retrieval.jsonl"):
        started = time.perf_counter()
        found = retriever.rank([item["query_en"], item["query_msa"]])
        ranked = [(r.entry_id, r.score) for r in found]
        latency = (time.perf_counter() - started) * 1000
        returned = [e for e, sc in ranked if sc >= s.RETRIEVAL_MIN_SCORE][: s.RETRIEVAL_FINAL_K]
        row = {
            "id": item["id"],
            "lang": item["lang"],
            "dialect": item["dialect"],
            "expected": item["expected_entry_ids"],
            "latency_ms": round(latency, 1),
            "same": _score(item["expected_entry_ids"], ranked, returned),
        }
        if item["expected_entry_ids"]:
            same_lang = item["query_msa"] if item["lang"] == "ar" else item["query_en"]
            cross = _cross_rank(retriever, [item["query"], same_lang], item["lang"])
            cross_returned = [e for e, sc in cross if sc >= s.RETRIEVAL_MIN_SCORE][
                : s.RETRIEVAL_FINAL_K
            ]
            row["cross"] = _score(item["expected_entry_ids"], cross, cross_returned)
        rows.append(row)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return rows
