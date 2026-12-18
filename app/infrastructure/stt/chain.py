"""STT fallback chain (STT_PRIMARY first), each call written to the audit log.

The transcript is returned exactly as the provider wrote it: Egyptian stays Egyptian. Only
invisible bidi control characters are removed; dialect → MSA happens later, for routing and
retrieval only, never in the text the user sees.
"""

import logging
import re
from dataclasses import replace

from app.core.exceptions import ProviderError
from app.infrastructure.audit import AuditLog
from app.infrastructure.stt.base import STTError, STTProvider, Transcript

log = logging.getLogger(__name__)


# LRM, RLM, LRE/RLE/PDF/LRO/RLO and the isolates LRI/RLI/FSI/PDI: invisible, never words.
_BIDI_CONTROLS = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def strip_bidi_controls(text: str) -> str:
    return _BIDI_CONTROLS.sub("", text).strip()


class AllSTTProvidersFailed(ProviderError):
    def __init__(self, failures: list[str]) -> None:
        super().__init__("All speech-to-text providers failed: " + "; ".join(failures))
        self.failures = failures


class STTChain:
    def __init__(self, providers: list[STTProvider], audit: AuditLog | None = None) -> None:
        self.providers = providers
        self.audit = audit

    async def transcribe(
        self, audio: bytes, filename: str, content_type: str, session_id: str | None = None
    ) -> Transcript:
        failures: list[str] = []
        for provider in self.providers:
            try:
                result = await provider.transcribe(audio, filename, content_type)
            except STTError as err:
                failures.append(f"{provider.name}/{provider.model}: {err.kind} ({err})")
                log.warning("STT step failed: %s", failures[-1])
                self._audit(provider, session_id, len(audio), err=err)
                continue
            result = replace(result, text=strip_bidi_controls(result.text))
            self._audit(provider, session_id, len(audio), result=result)
            return result
        raise AllSTTProvidersFailed(failures or ["no speech-to-text provider is configured"])

    def _audit(
        self,
        provider: STTProvider,
        session_id: str | None,
        size: int,
        *,
        result: Transcript | None = None,
        err: STTError | None = None,
    ) -> None:
        if self.audit is None:
            return
        fields: dict = {
            "purpose": "transcribe",
            "session_id": session_id,
            "provider": provider.name,
            "model": provider.model,
            "audio_bytes": size,
        }
        if result is not None:
            fields |= {
                "outcome": "ok",
                "language": result.language,
                "duration_s": result.duration_s,
                "latency_ms": result.latency_ms,
                "chars": len(result.text),
            }
        if err is not None:
            fields |= {"outcome": err.kind, "status": err.status, "error": str(err)[:300]}
        self.audit.record("stt_call", **fields)
