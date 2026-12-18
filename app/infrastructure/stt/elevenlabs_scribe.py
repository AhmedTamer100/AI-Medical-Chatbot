"""ElevenLabs Scribe over REST (adapted from the voice agent's `transcribe_audio`).

POST https://api.elevenlabs.io/v1/speech-to-text, header `xi-api-key`, multipart `file` and
`model_id`. Optional fields (sent only when set): `language_code` (ISO-639-1 or -3; without
it Scribe detects Arabic or English itself), `temperature` (0-2) and `no_verbatim`.
"""

import time

import httpx

from app.infrastructure.stt.base import STTError, STTErrorKind, Transcript

URL = "https://api.elevenlabs.io/v1/speech-to-text"


class ElevenLabsScribe:
    name = "elevenlabs"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
        *,
        language_code: str | None = None,
        temperature: float | None = None,
        no_verbatim: bool | None = None,
    ) -> None:
        self.model = model
        self._options: dict[str, str] = {"model_id": model, "tag_audio_events": "false"}
        if language_code:
            self._options["language_code"] = language_code
        if temperature is not None:
            self._options["temperature"] = str(temperature)
        if no_verbatim is not None:
            self._options["no_verbatim"] = str(no_verbatim).lower()
        self._headers = {"xi-api-key": api_key}
        self._client = http_client or httpx.AsyncClient(timeout=timeout)

    async def transcribe(self, audio: bytes, filename: str, content_type: str) -> Transcript:
        started = time.perf_counter()
        try:
            resp = await self._client.post(
                URL,
                headers=self._headers,
                data=self._options,
                files={"file": (filename, audio, content_type)},
            )
        except httpx.HTTPError as exc:
            raise STTError("unavailable", type(exc).__name__, provider=self.name) from exc
        if resp.status_code != 200:
            raise STTError(
                _kind(resp), f"HTTP {resp.status_code}: {_detail(resp)}",
                provider=self.name, status=resp.status_code,
            )  # fmt: skip
        data = resp.json()
        return Transcript(
            text=str(data.get("text", "")).strip(),
            provider=self.name,
            model=self.model,
            language=data.get("language_code"),
            duration_s=data.get("audio_duration_secs"),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )


def _detail(resp: httpx.Response) -> str:
    """Error status and message only (never the request, which carries the key header)."""
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        detail = resp.text
    if isinstance(detail, dict):
        detail = f"{detail.get('status', '')} {detail.get('message', '')}".strip()
    return str(detail)[:200]


def _kind(resp: httpx.Response) -> STTErrorKind:
    text = resp.text.lower()
    if resp.status_code == 402 or "quota" in text or "credit" in text:
        return "quota"
    if resp.status_code == 429:
        return "rate_limited"
    if resp.status_code in (401, 403):
        return "auth"
    if resp.status_code in (400, 422):
        return "bad_audio"
    return "unavailable"
