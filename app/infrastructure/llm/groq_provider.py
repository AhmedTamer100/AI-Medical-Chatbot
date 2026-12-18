"""Groq chat completions with strict JSON-schema structured outputs (GPT-OSS models).

Parameters checked against Groq's docs: `response_format.json_schema.strict`,
`reasoning_effort`, `include_reasoning=False` (GPT-OSS does not support
`reasoning_format`), and `max_completion_tokens` (`max_tokens` is deprecated).
"""

import time

import groq
from pydantic import BaseModel, ValidationError

from app.infrastructure.llm.base import (
    LLMError,
    LLMResult,
    Message,
    ReasoningEffort,
    error_details,
    output_error_reason,
    parse_retry_after,
)
from app.infrastructure.llm.schema import to_strict_schema

RATE_HEADERS = (
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
)


class GroqProvider:
    name = "groq"

    def __init__(self, api_key: str, timeout: float = 20.0) -> None:
        # Retries are the chain's job, so the SDK's own retries are off.
        self._client = groq.AsyncGroq(api_key=api_key, timeout=timeout, max_retries=0)

    async def complete_json[T: BaseModel](
        self,
        model: str,
        messages: list[Message],
        schema: type[T],
        *,
        temperature: float = 0.0,
        reasoning_effort: ReasoningEffort = "low",
        max_tokens: int = 400,
    ) -> LLMResult[T]:
        started = time.perf_counter()
        try:
            raw = await self._client.chat.completions.with_raw_response.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "strict": True,
                        "schema": to_strict_schema(schema),
                    },
                },
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                include_reasoning=False,
                max_completion_tokens=max_tokens,
            )
        except groq.RateLimitError as exc:
            raise self._error("rate_limited", exc, model, exc.response) from exc
        except (groq.APITimeoutError, groq.APIConnectionError) as exc:
            raise LLMError(
                "unavailable", type(exc).__name__, provider=self.name, model=model
            ) from exc
        except groq.InternalServerError as exc:
            raise self._error("unavailable", exc, model, exc.response) from exc
        except (groq.AuthenticationError, groq.PermissionDeniedError) as exc:
            raise self._error("auth", exc, model, exc.response) from exc
        except groq.APIStatusError as exc:
            # Groq answers 400 json_validate_failed (or "max completion tokens reached") when
            # the model output did not fit the schema: worth a repair or another provider.
            body = str(exc.body or exc)
            kind = "invalid_output" if exc.status_code == 400 and (
                "json_validate_failed" in body or "max completion tokens" in body.lower()
            ) else "bad_request"  # fmt: skip
            raise self._error(kind, exc, model, exc.response) from exc

        completion = await raw.parse()
        latency_ms = int((time.perf_counter() - started) * 1000)
        choice = completion.choices[0]
        content = choice.message.content or ""
        try:
            data = schema.model_validate_json(content)
        except ValidationError as exc:
            raise LLMError(
                "invalid_output",
                str(exc),
                provider=self.name,
                model=model,
                raw_output=content,
                reason=output_error_reason(choice.finish_reason, exc),
            ) from exc

        usage = completion.usage
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        return LLMResult(
            data=data,
            provider=self.name,
            model=model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0,
            latency_ms=latency_ms,
            rate_limits={h: raw.headers[h] for h in RATE_HEADERS if h in raw.headers},
        )

    def _error(self, kind, exc: groq.APIStatusError, model: str, response) -> LLMError:  # noqa: ANN001
        headers = response.headers if response is not None else {}
        reason, failed = error_details(exc.body)
        return LLMError(
            kind,
            f"HTTP {exc.status_code}" + (f": {reason}" if reason else ""),
            provider=self.name,
            model=model,
            status=exc.status_code,
            retry_after=parse_retry_after(headers.get("retry-after")),
            raw_output=failed,
            reason=reason,
        )
