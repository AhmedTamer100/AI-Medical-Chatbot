"""Groq Whisper: `client.audio.transcriptions.create` with `STT_FALLBACK_MODEL`.

Optional `language` (ISO-639-1, e.g. "ar") and `prompt` (at most 224 tokens, in the audio's
language) bias the transcript, e.g. toward Egyptian spelling; both are sent only when set.
"""

import time

import groq

from app.infrastructure.stt.base import STTError, Transcript


class GroqWhisper:
    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> None:
        self.model = model
        self._options: dict[str, str] = {}
        if language:
            self._options["language"] = language
        if prompt:
            self._options["prompt"] = prompt
        self._client = groq.AsyncGroq(api_key=api_key, timeout=timeout, max_retries=0)

    async def transcribe(self, audio: bytes, filename: str, content_type: str) -> Transcript:
        started = time.perf_counter()
        try:
            result = await self._client.audio.transcriptions.create(
                file=(filename, audio, content_type),
                model=self.model,
                response_format="verbose_json",
                temperature=0.0,
                **self._options,
            )
        except groq.RateLimitError as exc:
            raise STTError("rate_limited", "HTTP 429", provider=self.name, status=429) from exc
        except (groq.AuthenticationError, groq.PermissionDeniedError) as exc:
            raise STTError("auth", f"HTTP {exc.status_code}", provider=self.name) from exc
        except groq.APIStatusError as exc:
            kind = "bad_audio" if exc.status_code in (400, 413, 422) else "unavailable"
            raise STTError(kind, f"HTTP {exc.status_code}", provider=self.name) from exc
        except (groq.APITimeoutError, groq.APIConnectionError) as exc:
            raise STTError("unavailable", type(exc).__name__, provider=self.name) from exc
        return Transcript(
            text=str(getattr(result, "text", "") or "").strip(),
            provider=self.name,
            model=self.model,
            language=getattr(result, "language", None),
            duration_s=getattr(result, "duration", None),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
