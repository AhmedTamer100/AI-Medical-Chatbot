"""LLM provider interface. Services depend on this, never on an SDK."""

import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}
ReasoningEffort = Literal["low", "medium", "high"]
# "gone": the model does not exist (any more) on this provider, e.g. OpenRouter 404 "This
# model is unavailable for free": never retried, the chain moves on at once.
ErrorKind = Literal["rate_limited", "unavailable", "gone", "invalid_output", "bad_request", "auth"]


@dataclass
class LLMResult[T: BaseModel]:
    data: T
    provider: str
    model: str
    input_tokens: int = 0
    reasoning_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    rate_limits: dict[str, str] = field(default_factory=dict)  # remaining requests/tokens


_ORG = re.compile(r"\borg_[A-Za-z0-9]+")


def _private(text: str | None) -> str | None:
    """Drop account identifiers (Groq's `org_…`) from error text before it is logged."""
    return _ORG.sub("org_[redacted]", text) if text else text


class LLMError(Exception):
    """A provider call failed. `kind` decides whether the chain retries, repairs or moves on."""

    def __init__(
        self,
        kind: ErrorKind,
        message: str,
        *,
        provider: str,
        model: str,
        status: int | None = None,
        retry_after: float | None = None,
        raw_output: str | None = None,
        reason: str | None = None,
    ) -> None:
        message, reason = _private(message), _private(reason)
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.model = model
        self.status = status
        self.retry_after = retry_after
        self.raw_output = raw_output
        self.reason = reason  # short cause for the audit log, e.g. "truncated: ..."
        self.limit = limit_kind(reason or message)  # TPM / RPM / RPD / TPD for a 429
        if retry_after is None and kind == "rate_limited":
            self.retry_after = try_again_seconds(reason or message)

    @property
    def truncated(self) -> bool:
        return (self.reason or "").startswith("truncated")


def error_details(body: object) -> tuple[str | None, str | None]:
    """(reason, failed output) from an OpenAI-style error body `{"error": {...}}`.

    Groq puts the model's rejected output in `failed_generation`; a reason that starts with
    "truncated" means the output hit the token limit before the JSON was complete.
    """
    err = body.get("error", body) if isinstance(body, dict) else None
    if not isinstance(err, dict):
        return (str(body)[:200] if body else None), None
    code = str(err.get("code") or err.get("type") or "error")
    message = str(err.get("message") or "")
    truncated = "max completion tokens" in message.lower() or "max_tokens" in message.lower()
    reason = ("truncated: " if truncated else "") + f"{code}: {message}"[:300]
    failed = err.get("failed_generation")
    return reason, failed if isinstance(failed, str) else None


def output_error_reason(finish_reason: str | None, error: Exception) -> str:
    """Reason for output that came back but did not match the schema."""
    if finish_reason == "length":
        return "truncated: finish_reason=length"
    return f"schema: {str(error).splitlines()[0][:200]}"


class LLMProvider(Protocol):
    name: str

    async def complete_json[T: BaseModel](
        self,
        model: str,
        messages: list[Message],
        schema: type[T],
        *,
        temperature: float = 0.0,
        reasoning_effort: ReasoningEffort = "low",
        max_tokens: int = 400,
    ) -> LLMResult[T]: ...


_TRY_AGAIN = re.compile(r"try again in (?:(\d+)m)?([\d.]+)s", re.IGNORECASE)
_LIMITS = {
    "tokens per minute": "TPM",
    "requests per minute": "RPM",
    "requests per day": "RPD",
    "tokens per day": "TPD",
}


def limit_kind(text: str | None) -> str | None:
    """Which Groq limit a 429 hit, from its message ("... on tokens per minute (TPM) ...")."""
    low = (text or "").lower()
    return next((kind for phrase, kind in _LIMITS.items() if phrase in low), None)


def try_again_seconds(text: str | None) -> float | None:
    """The wait Groq names in a 429 message ("Please try again in 15.95s" / "in 2m3.5s")."""
    m = _TRY_AGAIN.search(text or "")
    if not m:
        return None
    return int(m.group(1) or 0) * 60 + float(m.group(2))


def parse_retry_after(value: str | None) -> float | None:
    """Seconds from a Retry-After header (seconds form only); None when absent or unparsable."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


class LLMClient(Protocol):
    """What services call: the provider chain (or a fake in tests)."""

    async def complete_json[T: BaseModel](
        self,
        model: str,
        messages: list[Message],
        schema: type[T],
        *,
        temperature: float = 0.0,
        reasoning_effort: ReasoningEffort = "low",
        max_tokens: int = 400,
        purpose: str = "",
        session_id: str | None = None,
    ) -> LLMResult[T]: ...
