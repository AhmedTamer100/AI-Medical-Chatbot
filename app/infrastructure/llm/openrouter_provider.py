"""OpenRouter fallback through the `openai` SDK (OpenAI-compatible API).

Checked against OpenRouter's docs: `response_format.json_schema` (strict) for schema
mode, `provider.require_parameters: true` so requests only reach endpoints that support
every parameter sent, and `reasoning: {"effort", "exclude": true}` on Chat Completions.
Models without schema support (Gemma) use `{"type": "json_object"}` with the schema in the
system prompt; Pydantic validates the result and the chain does one repair.
"""

import json
import time

import httpx2
import openai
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

BASE_URL = "https://openrouter.ai/api/v1"
# Free reasoning models spend part of max_tokens on hidden reasoning; with the 300-400 tokens
# the app asks for they returned empty content. Measured: 470-1,560 tokens per short reply.
MIN_MAX_TOKENS = 2000
JSON_OBJECT_MODEL_PREFIXES = ("google/gemma",)


def uses_json_object(model: str) -> bool:
    return model.startswith(JSON_OBJECT_MODEL_PREFIXES)


def schema_instruction(schema: dict) -> str:
    return (
        "Reply with one JSON object only, no prose and no code fences. It must match this "
        f"JSON schema exactly:\n{json.dumps(schema, ensure_ascii=False)}"
    )


class OpenRouterProvider:
    name = "openrouter"

    def __init__(
        self, api_key: str, timeout: float = 20.0, http_client: httpx2.AsyncClient | None = None
    ) -> None:
        # The openai SDK (v3) sends requests with httpx2; tests inject a MockTransport client.
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=BASE_URL,
            timeout=timeout,
            max_retries=0,
            http_client=http_client,
        )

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
        strict = to_strict_schema(schema)
        extra: dict = {"provider": {"require_parameters": True}}
        if uses_json_object(model):
            response_format: dict = {"type": "json_object"}
            messages = [{"role": "system", "content": schema_instruction(strict)}, *messages]
        else:
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "strict": True, "schema": strict},
            }
            extra["reasoning"] = {"effort": reasoning_effort, "exclude": True}

        started = time.perf_counter()
        try:
            completion = await self._client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                response_format=response_format,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max(max_tokens, MIN_MAX_TOKENS),
                extra_body=extra,
            )
        except openai.RateLimitError as exc:
            raise self._error("rate_limited", exc, model) from exc
        except (openai.APITimeoutError, openai.APIConnectionError) as exc:
            raise LLMError(
                "unavailable", type(exc).__name__, provider=self.name, model=model
            ) from exc
        except openai.InternalServerError as exc:
            raise self._error("unavailable", exc, model) from exc
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise self._error("auth", exc, model) from exc
        except openai.APIStatusError as exc:
            # 402 (no credit) and 404 (model gone, e.g. "unavailable for free", or no endpoint
            # supports the parameters) → the next model at once: retrying cannot help.
            kind = "gone" if exc.status_code in (402, 404) else "bad_request"
            raise self._error(kind, exc, model) from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if not completion.choices:
            raise LLMError("unavailable", "empty choices", provider=self.name, model=model)
        choice = completion.choices[0]
        content = _strip_fences(choice.message.content or "")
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
        )

    def _error(self, kind, exc: openai.APIStatusError, model: str) -> LLMError:  # noqa: ANN001
        reason, failed = error_details(exc.body)
        return LLMError(
            kind,
            f"HTTP {exc.status_code}" + (f": {reason}" if reason else ""),
            provider=self.name,
            model=model,
            status=exc.status_code,
            retry_after=parse_retry_after(exc.response.headers.get("retry-after")),
            raw_output=failed,
            reason=reason,
        )


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()
