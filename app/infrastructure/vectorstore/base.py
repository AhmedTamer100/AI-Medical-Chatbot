"""Vector store interface. Callers pass their own embeddings; the store never embeds."""

from dataclasses import dataclass, field
from typing import Any, Protocol

Metadata = dict[str, str | int | float | bool]


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    metadata: Metadata
    score: float  # cosine similarity, higher is closer


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    def query(
        self, embedding: list[float], k: int, where: dict[str, Any] | None = None
    ) -> list[Hit]: ...

    def get(self, where: dict[str, Any]) -> list[Chunk]:
        """Stored chunks matching a metadata filter, sorted by id."""
        ...

    def delete(self, ids: list[str]) -> None: ...

    def hashes(self) -> dict[str, str]:
        """Stored chunk id → `content_hash` metadata, for incremental ingestion."""
        ...

    def count(self) -> int: ...
