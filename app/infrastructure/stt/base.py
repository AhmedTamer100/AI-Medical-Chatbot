"""Speech-to-text interface. Services depend on this, never on an SDK."""

from dataclasses import dataclass
from typing import Literal, Protocol

STTErrorKind = Literal["quota", "rate_limited", "unavailable", "bad_audio", "auth"]


@dataclass(frozen=True)
class Transcript:
    text: str
    provider: str
    model: str
    language: str | None = None  # as detected by the provider, when it says
    duration_s: float | None = None
    latency_ms: int = 0


class STTError(Exception):
    """A transcription failed. Every kind moves on to the next provider."""

    def __init__(
        self, kind: STTErrorKind, message: str, *, provider: str, status: int | None = None
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.status = status


class STTProvider(Protocol):
    name: str
    model: str

    async def transcribe(self, audio: bytes, filename: str, content_type: str) -> Transcript: ...
