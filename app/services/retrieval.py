"""Dense retrieval over the KB (ARCHITECTURE.md §7).

Search with one or more queries (the router's `query_en` and `query_msa`), score each entry by
its best chunk across all queries, keep the best `final_k` entries above `min_score`, and
return each entry's full chunk in the user's language for the answer prompt. Because every
entry exists in both languages, an English query can find the entry and the Arabic text is
still what the model reads for an Arabic reply.
"""

from dataclasses import dataclass

from app.infrastructure.embeddings.base import EmbeddingProvider
from app.infrastructure.vectorstore.base import VectorStore
from app.services.language import Lang


@dataclass(frozen=True)
class RankedEntry:
    entry_id: str
    score: float
    query_index: int  # which query produced the best score


@dataclass(frozen=True)
class RetrievedEntry:
    entry_id: str
    score: float
    lang: Lang
    title: str
    text: str  # full Markdown chunk(s) in `lang`
    specialty_ids: list[str]
    urgency: str


class Retriever:
    def __init__(
        self,
        embedder: EmbeddingProvider,
        store: VectorStore,
        top_k: int = 10,
        final_k: int = 4,
        min_score: float = 0.45,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.final_k = final_k
        self.min_score = min_score

    def rank(self, queries: list[str]) -> list[RankedEntry]:
        """Entries by their best chunk score over all queries, highest first."""
        queries = [q for q in dict.fromkeys(q.strip() for q in queries) if q]
        if not queries:
            return []
        best: dict[str, RankedEntry] = {}
        for i, vector in enumerate(self.embedder.embed_documents(queries)):
            for hit in self.store.query(vector, k=self.top_k):
                entry_id = str(hit.metadata["entry_id"])
                if entry_id not in best or hit.score > best[entry_id].score:
                    best[entry_id] = RankedEntry(entry_id, hit.score, i)
        return sorted(best.values(), key=lambda r: r.score, reverse=True)

    def retrieve(self, queries: list[str], lang: Lang) -> list[RetrievedEntry]:
        """Best `final_k` entries above `min_score`, as context in the user's language."""
        out: list[RetrievedEntry] = []
        for ranked in self.rank(queries):
            if ranked.score < self.min_score or len(out) == self.final_k:
                break
            chunks = self.store.get({"$and": [{"entry_id": ranked.entry_id}, {"lang": lang}]})
            if not chunks:
                continue
            meta = chunks[0].metadata
            out.append(
                RetrievedEntry(
                    entry_id=ranked.entry_id,
                    score=ranked.score,
                    lang=lang,
                    title=str(meta.get("title", "")),
                    text="\n\n".join(c.text for c in chunks),
                    specialty_ids=str(meta.get("specialty_ids", "")).split(","),
                    urgency=str(meta.get("urgency", "routine")),
                )
            )
        return out
