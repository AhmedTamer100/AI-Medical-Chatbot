"""BGE-M3 dense embeddings through sentence-transformers, run locally on CPU.

The model is loaded lazily, once per process. The first load downloads ~2.3 GB into the
Hugging Face cache; later loads read it from disk.
"""

from threading import Lock
from typing import TYPE_CHECKING

from app.core.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

log = get_logger(__name__)


class BgeM3Embeddings:
    """`EmbeddingProvider` for `BAAI/bge-m3` (1024 dims, multilingual, no query instruction)."""

    def __init__(self, model_name: str = "BAAI/bge-m3", batch_size: int = 8) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None
        self._lock = Lock()

    @property
    def model(self) -> "SentenceTransformer":
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    log.info(
                        "Loading embedding model %s (first run downloads ~2.3 GB)",
                        self.model_name,
                    )
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > self.batch_size,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer(text, add_special_tokens=False)["input_ids"])
