"""Embedding interface. Services and scripts depend on this, never on sentence-transformers."""

from typing import Protocol


class EmbeddingProvider(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Normalized vectors, one per text."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Normalized vector for a search query."""
        ...

    def count_tokens(self, text: str) -> int:
        """Token count with the model's own tokenizer (used for chunk sizing)."""
        ...
