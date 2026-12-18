"""Chain of Responsibility over LLM providers (ARCHITECTURE.md §3.2).

Order: Groq with the requested model → each OpenRouter fallback model. Per step: retries
on 429/5xx/timeouts, one repair attempt on invalid output, then the next step. Every attempt
is written to the audit log (with the Retry-After and which limit a 429 hit).

- A 429 whose Retry-After (or "try again in Ns") is at most MAX_WAIT_SECONDS is a per-minute
  limit: wait and retry the same model (the UI keeps showing "typing…"). A longer wait means
  a spent daily quota: move on.
- A model that is gone on that provider (OpenRouter 404/402) is never retried.
- Before each call on a paced provider (Groq), the TokenPacer waits briefly if the call would
  push the model over its tokens-per-minute limit, so most 429s never happen.
"""

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pydantic import BaseModel

from app.core.exceptions import ProviderError
from app.core.logging import get_logger
from app.infrastructure.audit import AuditLog
from app.infrastructure.llm.base import LLMError, LLMProvider, LLMResult, Message, ReasoningEffort
from app.infrastructure.llm.pacing import TokenPacer, estimate_tokens

log = get_logger(__name__)

MAX_WAIT_SECONDS = 20.0  # longer Retry-After → a spent quota, try the next provider
PACED_PROVIDERS = ("groq",)


@dataclass(frozen=True)
class Step:
    provider: LLMProvider
    model: str | None = None  # None → use the model the caller asked for (Groq)


class AllProvidersFailed(ProviderError):
    def __init__(self, failures: list[str]) -> None:
        super().__init__("All LLM providers failed: " + "; ".join(failures))
        self.failures = failures


def repair_messages(messages: list[Message], err: LLMError) -> list[Message]:
    note = (
        "Your previous reply was not valid for the required JSON schema. Error:\n"
        f"{str(err)[:800]}\nReply again with one JSON object that matches the schema exactly."
    )
    out = list(messages)
    if err.raw_output:
        out.append({"role": "assistant", "content": err.raw_output[:2000]})
    out.append({"role": "user", "content": note})
    return out


class LLMChain:
    def __init__(
        self,
        steps: list[Step],
        audit: AuditLog | None = None,
        max_retries: int = 2,
        base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        pacer: TokenPacer | None = None,
    ) -> None:
        self.steps = steps
        self.audit = audit
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sleep = sleep
        self.pacer = pacer if pacer is not None else TokenPacer(sleep=sleep)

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
    ) -> LLMResult[T]:
        failures: list[str] = []
        if not self.steps:
            raise AllProvidersFailed(["no LLM provider is configured"])
        for step in self.steps:
            step_model = step.model or model
            attempt_messages = messages
            repaired = False
            retries = 0
            paced = step.provider.name in PACED_PROVIDERS
            while True:
                reservation, waited = None, 0.0
                if paced:
                    need = estimate_tokens(attempt_messages) + max_tokens
                    reservation, waited = await self.pacer.acquire(step_model, need)
                try:
                    result = await step.provider.complete_json(
                        step_model,
                        attempt_messages,
                        schema,
                        temperature=temperature,
                        reasoning_effort=reasoning_effort,
                        max_tokens=max_tokens,
                    )
                except LLMError as err:
                    if reservation is not None:
                        self.pacer.settle(step_model, reservation, None)
                    self._audit(
                        purpose, session_id, step, step_model, err=err, repaired=repaired,
                        paced_ms=int(waited * 1000),
                    )  # fmt: skip
                    if err.kind == "invalid_output" and not repaired:
                        attempt_messages, repaired = repair_messages(messages, err), True
                        continue
                    wait = self._delay(err, retries)
                    if wait is not None:
                        retries += 1
                        await self._sleep(wait)
                        continue
                    failures.append(f"{step.provider.name}/{step_model}: {err.kind} ({err})")
                    log.warning("LLM step failed: %s", failures[-1])
                    break
                if reservation is not None:
                    used = result.input_tokens + result.output_tokens
                    limit = result.rate_limits.get("x-ratelimit-limit-tokens")
                    self.pacer.settle(step_model, reservation, used or None, limit)
                self._audit(
                    purpose, session_id, step, step_model, result=result, repaired=repaired,
                    paced_ms=int(waited * 1000),
                )  # fmt: skip
                return result
        raise AllProvidersFailed(failures)

    def _delay(self, err: LLMError, retries: int) -> float | None:
        """Seconds to wait before retrying this step, or None to move to the next step."""
        if err.kind not in ("rate_limited", "unavailable") or retries >= self.max_retries:
            return None
        if err.retry_after is not None:
            return err.retry_after + 0.25 if err.retry_after <= MAX_WAIT_SECONDS else None
        backoff = self.base_delay * (2**retries)
        return backoff + random.uniform(0, backoff / 2)

    def _audit(
        self,
        purpose: str,
        session_id: str | None,
        step: Step,
        model: str,
        *,
        result: LLMResult | None = None,
        err: LLMError | None = None,
        repaired: bool = False,
        paced_ms: int = 0,
    ) -> None:
        if self.audit is None:
            return
        fields: dict = {
            "purpose": purpose,
            "session_id": session_id,
            "provider": step.provider.name,
            "model": model,
            "repair_attempt": repaired,
        }
        if paced_ms:
            fields["paced_ms"] = paced_ms  # the pacer delayed this call to avoid a 429
        if result is not None:
            fields |= {
                "outcome": "ok",
                "input_tokens": result.input_tokens,
                "reasoning_tokens": result.reasoning_tokens,
                "output_tokens": result.output_tokens,
                "latency_ms": result.latency_ms,
                "rate_limits": result.rate_limits,
            }
        if err is not None:
            fields |= {
                "outcome": err.kind,
                "status": err.status,
                "retry_after": err.retry_after,
                "limit": err.limit,
                "error": str(err)[:300],
                "reason": err.reason,
                "truncated": err.truncated,
                "failed_output_chars": len(err.raw_output) if err.raw_output else 0,
            }
        self.audit.record("llm_call", **fields)
