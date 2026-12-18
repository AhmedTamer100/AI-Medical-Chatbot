"""Persistent Chroma collection with cosine distance and caller-supplied embeddings."""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.infrastructure.vectorstore.base import Chunk, Hit

DEFAULT_COLLECTION = "medical_kb"


class ChromaStore:
    """`VectorStore` backed by a local Chroma folder."""

    def __init__(self, path: str | Path, collection: str = DEFAULT_COLLECTION) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        # embedding_function=None: we always pass vectors, so Chroma's default embedder
        # (and its model download) is never used.
        self._col = self._client.get_or_create_collection(
            name=collection,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self._col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=embeddings,
        )

    def query(
        self, embedding: list[float], k: int, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        if self.count() == 0:
            return []
        res = self._col.query(
            query_embeddings=[embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = res["ids"][0]
        docs = (res["documents"] or [[]])[0]
        metas = (res["metadatas"] or [[]])[0]
        dists = (res["distances"] or [[]])[0]
        return [
            Hit(id=i, text=d or "", metadata=dict(m or {}), score=1.0 - dist)
            for i, d, m, dist in zip(ids, docs, metas, dists, strict=True)
        ]

    def get(self, where: dict[str, Any]) -> list[Chunk]:
        res = self._col.get(where=where, include=["documents", "metadatas"])
        docs = res["documents"] or []
        metas = res["metadatas"] or []
        chunks = [
            Chunk(id=i, text=d or "", metadata=dict(m or {}))
            for i, d, m in zip(res["ids"], docs, metas, strict=True)
        ]
        return sorted(chunks, key=lambda c: c.id)

    def delete(self, ids: list[str]) -> None:
        if ids:
            self._col.delete(ids=ids)

    def hashes(self) -> dict[str, str]:
        res = self._col.get(include=["metadatas"])
        metas = res["metadatas"] or []
        return {
            i: str((m or {}).get("content_hash", ""))
            for i, m in zip(res["ids"], metas, strict=True)
        }

    def count(self) -> int:
        return self._col.count()
