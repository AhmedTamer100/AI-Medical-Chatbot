"""Gemini native REST provider with strict JSON-schema structured outputs (via httpx).

Calls `generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` with the
API key in the `x-goog-api-key` header (never in the URL) and keeps one `httpx.AsyncClient`
alive for connection pooling.
"""

import re
import time
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.infrastructure.llm.base import (
    ErrorKind,
    LLMError,
    LLMResult,
    Message,
    ReasoningEffort,
    output_error_reason,
    parse_retry_after,
)
from app.infrastructure.llm.schema import to_strict_schema

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_RETRY_DELAY = re.compile(r"^([\d.]+)s$")

_GEMINI3_THINKING: dict[ReasoningEffort, str] = {
    "low": "minimal",
    "medium": "low",
    "high": "medium",
}
_GEMINI25_THINKING: dict[ReasoningEffort, int] = {
    "low": 0,
    "medium": 512,
    "high": 1024,
}


def _thinking_config(model: str, effort: ReasoningEffort) -> dict[str, Any] | None:
    low = model.lower()
    if "gemini-3" in low:
        return {"thinkingLevel": _GEMINI3_THINKING[effort]}
    if "gemini-2.5" in low:
        return {"thinkingBudget": _GEMINI25_THINKING[effort]}
    return None


def _split_messages(messages: list[Message]) -> tuple[str | None, list[dict[str, Any]]]:
    """Separate system messages into `systemInstruction` and merge consecutive same-role turns."""
    systems: list[str] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        text = msg.get("content", "")
        if role == "system":
            if text:
                systems.append(text)
            continue
        gemini_role = "model" if role == "assistant" else "user"
        if contents and contents[-1]["role"] == gemini_role:
            contents[-1]["parts"].append({"text": text})
        else:
            contents.append({"role": gemini_role, "parts": [{"text": text}]})
    if not contents:
        contents.append({"role": "user", "parts": [{"text": ""}]})
    return ("\n\n".join(systems) if systems else None), contents


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def _parse_gemini_error(resp: httpx.Response) -> tuple[str | None, float | None]:
    retry_after = parse_retry_after(resp.headers.get("retry-after"))
    try:
        body = resp.json()
    except ValueError:
        return (resp.text[:200] or None), retry_after
    err = body.get("error", body) if isinstance(body, dict) else None
    if not isinstance(err, dict):
        return str(body)[:200], retry_after
    status = str(err.get("status") or err.get("code") or "error")
    message = str(err.get("message") or "")
    reason = f"{status}: {message}"[:300]
    if retry_after is None:
        for detail in err.get("details") or []:
            if isinstance(detail, dict) and isinstance(delay := detail.get("retryDelay"), str):
                m = _RETRY_DELAY.match(delay.strip())
                if m:
                    retry_after = float(m.group(1))
                    break
    return reason, retry_after


def _error_kind(status_code: int) -> ErrorKind:
    if status_code == 429:
        return "rate_limited"
    if status_code in (401, 403):
        return "auth"
    if status_code == 404:
        return "gone"
    if status_code >= 500:
        return "unavailable"
    return "bad_request"


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        timeout: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._client = http_client or httpx.AsyncClient(timeout=timeout)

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
        system_text, contents = _split_messages(messages)
        # Gemini 3.x counts hidden thinking tokens against maxOutputTokens; give headroom so
        # Arabic JSON responses are never truncated mid-string.
        out_tokens = max(max_tokens, 1024 if reasoning_effort == "low" else 2048)
        gen_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": out_tokens,
            "responseMimeType": "application/json",
            "responseJsonSchema": to_strict_schema(schema),
        }
        if thinking := _thinking_config(model, reasoning_effort):
            gen_config["thinkingConfig"] = thinking

        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_config}
        if system_text:
            payload["systemInstruction"] = {"parts": [{"text": system_text}]}

        model_id = model.removeprefix("models/")
        url = f"{BASE_URL}/{model_id}:generateContent"
        started = time.perf_counter()
        try:
            resp = await self._client.post(
                url,
                headers={"x-goog-api-key": self._api_key},
                json=payload,
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise LLMError(
                "unavailable", type(exc).__name__, provider=self.name, model=model
            ) from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code != 200:
            reason, retry_after = _parse_gemini_error(resp)
            raise LLMError(
                _error_kind(resp.status_code),
                f"HTTP {resp.status_code}" + (f": {reason}" if reason else ""),
                provider=self.name,
                model=model,
                status=resp.status_code,
                retry_after=retry_after,
                reason=reason,
            )

        body = resp.json()
        candidates = body.get("candidates") or []
        if not candidates:
            raise LLMError("unavailable", "empty candidates", provider=self.name, model=model)
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        raw_text = "".join(
            p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")
        )
        content = _strip_fences(raw_text)
        finish_reason = candidate.get("finishReason")
        mapped_finish = "length" if finish_reason == "MAX_TOKENS" else finish_reason

        try:
            data = schema.model_validate_json(content)
        except ValidationError as exc:
            raise LLMError(
                "invalid_output",
                str(exc),
                provider=self.name,
                model=model,
                raw_output=content,
                reason=output_error_reason(mapped_finish, exc),
            ) from exc

        usage = body.get("usageMetadata") or {}
        return LLMResult(
            data=data,
            provider=self.name,
            model=model,
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
            reasoning_tokens=int(usage.get("thoughtsTokenCount") or 0),
            latency_ms=latency_ms,
        )
