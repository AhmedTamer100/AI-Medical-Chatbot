"""In-memory fakes for tests: no model download, no network."""

import hashlib
import json
import math
import re
from collections.abc import Callable
from typing import Any

from app.infrastructure.vectorstore.base import Chunk, Hit


class FakeEmbedder:
    """Bag-of-words hashing vectors (normalized). Shared words → higher cosine."""

    model_name = "fake-embedder"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def count_tokens(self, text: str) -> int:
        return len(text.split())


class FakeVectorStore:
    def __init__(self) -> None:
        self.items: dict[str, tuple[Chunk, list[float]]] = {}

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for c, e in zip(chunks, embeddings, strict=True):
            self.items[c.id] = (c, e)

    def query(
        self, embedding: list[float], k: int, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        hits = [
            Hit(c.id, c.text, c.metadata, sum(a * b for a, b in zip(embedding, e, strict=True)))
            for c, e in self.items.values()
            if not where or all(c.metadata.get(key) == val for key, val in where.items())
        ]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]

    def get(self, where: dict[str, Any]) -> list[Chunk]:
        conditions = where.get("$and", [where])
        out = [
            c
            for c, _ in self.items.values()
            if all(c.metadata.get(k) == v for cond in conditions for k, v in cond.items())
        ]
        return sorted(out, key=lambda c: c.id)

    def delete(self, ids: list[str]) -> None:
        for i in ids:
            self.items.pop(i, None)

    def hashes(self) -> dict[str, str]:
        return {i: str(c.metadata["content_hash"]) for i, (c, _) in self.items.items()}

    def count(self) -> int:
        return len(self.items)


class FakeLLM:
    """`LLMClient` returning fixed router decisions keyed by the user's message text.

    `routes` maps a message to a RouterDecision dict (missing fields use the model defaults).
    `chat` is the written reply (chat and guide calls): a string, or a function of the
    call's messages. `fail=True` raises AllProvidersFailed, as when every provider is exhausted.
    """

    def __init__(
        self,
        routes: dict[str, dict] | None = None,
        chat: "str | Callable[[list[dict]], str]" = "Hi!",
        fail: bool = False,
        medical: list[dict] | None = None,
        summary: str = "Patient reported symptoms earlier.",
    ):
        self.routes = routes or {}
        self.chat = chat
        self.fail = fail
        self.medical = list(medical or [])  # MedicalAnswer dicts, one per call (last repeats)
        self.summary = summary
        self.calls: list[dict] = []

    async def complete_json(self, model, messages, schema, **kwargs):  # noqa: ANN001, ANN003
        import re

        from app.domain.medical import MedicalAnswer
        from app.domain.responses import AnswerResponse
        from app.domain.routing import RouterDecision
        from app.infrastructure.llm.base import LLMResult
        from app.infrastructure.llm.chain import AllProvidersFailed

        self.calls.append(
            {"model": model, "schema": schema.__name__, "messages": messages, **kwargs}
        )
        if self.fail:
            raise AllProvidersFailed(["groq/fake: rate_limited (HTTP 429)"])
        if schema is RouterDecision:
            text = re.search(r"<message>(.*?)</message>", messages[-1]["content"], re.S)
            key = text.group(1) if text else ""
            if key not in self.routes:
                raise AssertionError(f"FakeLLM has no router decision for {key!r}")
            data = RouterDecision.model_validate({"confidence": 0.95, **self.routes[key]})
        elif schema is AnswerResponse:
            text = self.chat(messages) if callable(self.chat) else self.chat
            data = AnswerResponse(answer=text)
        elif schema is MedicalAnswer:
            if not self.medical:
                raise AssertionError("FakeLLM has no medical answer queued")
            item = self.medical.pop(0) if len(self.medical) > 1 else self.medical[0]
            data = MedicalAnswer.model_validate(item)
        elif schema.__name__ == "ConversationSummary":
            data = schema(summary=self.summary)
        else:
            raise AssertionError(f"FakeLLM cannot produce {schema.__name__}")
        return LLMResult(data=data, provider="fake", model=model, input_tokens=1, output_tokens=1)


class FakeRetriever:
    """Returns fixed `RetrievedEntry`s (in the asked language) and records every search."""

    def __init__(self, entries: list | None = None):
        self.entries = entries or []
        self.searches: list[tuple[list[str], str]] = []

    def retrieve(self, queries: list[str], lang: str) -> list:
        from dataclasses import replace

        self.searches.append((queries, lang))
        return [replace(e, lang=lang) for e in self.entries]


def guide_calls(llm: FakeLLM) -> list[tuple[str, dict]]:
    """(situation, facts) of every guide call the fake LLM received, in order."""
    out = []
    for call in llm.calls:
        if call.get("purpose") != "guide":
            continue
        text = call["messages"][-1]["content"]
        situation = re.search(r"<situation>(.*?)</situation>", text, re.S)
        facts = re.search(r"<facts>(.*?)</facts>", text, re.S)
        out.append((situation.group(1) if situation else "", json.loads(facts.group(1))))
    return out
