"""Phase 7: POST /api/v1/voice/transcribe (Scribe → Whisper fallback) and the chat page."""

from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.api.v1 import voice
from app.core import dependencies as deps
from app.infrastructure.audit import AuditLog
from app.infrastructure.db.repositories import HospitalRepository
from app.infrastructure.stt.chain import STTChain
from app.infrastructure.stt.elevenlabs_scribe import URL as SCRIBE_URL
from app.infrastructure.stt.elevenlabs_scribe import ElevenLabsScribe
from app.infrastructure.stt.groq_whisper import GroqWhisper
from app.main import create_app

WHISPER_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
ARABIC = "عندي صداع جامد وسخونية من يومين"
SCRIBE_OK = {
    "language_code": "ara",
    "language_probability": 0.98,
    "text": ARABIC,
    "words": [],
    "audio_duration_secs": 2.4,
}


@pytest.fixture
def audit(tmp_path: Path) -> AuditLog:
    return AuditLog(tmp_path / "audit.jsonl")


@pytest.fixture
def client(audit: AuditLog, hospital_repo: HospitalRepository) -> TestClient:
    chain = STTChain(
        [
            ElevenLabsScribe("test-eleven-key", "scribe_v3"),
            GroqWhisper("test-groq-key", "whisper-large-v3-turbo"),
        ],
        audit=audit,
    )
    app = create_app()
    app.dependency_overrides[deps.get_stt_chain] = lambda: chain
    app.dependency_overrides[deps.get_hospital_repo] = lambda: hospital_repo
    return TestClient(app)


def upload(client: TestClient, data: bytes = b"\x1a\x45\xdf\xa3 fake webm", **kw) -> httpx.Response:
    name = kw.get("name", "voice.webm")
    mime = kw.get("mime", "audio/webm;codecs=opus")
    return client.post(
        "/api/v1/voice/transcribe",
        files={"file": (name, data, mime)},
        data={"session_id": "v1"},
    )


@respx.mock
def test_scribe_transcribes_arabic(client: TestClient, audit: AuditLog) -> None:
    route = respx.post(SCRIBE_URL).mock(return_value=httpx.Response(200, json=SCRIBE_OK))
    r = upload(client)
    assert r.status_code == 200 and r.json() == {"transcribed_text": ARABIC}
    sent = route.calls[0].request
    assert sent.headers["xi-api-key"] == "test-eleven-key"
    body = sent.content
    assert b'name="model_id"' in body and b"scribe_v3" in body
    assert b"language_code" not in body  # Scribe detects Arabic or English itself
    assert b'filename="audio.webm"' in body and b"Content-Type: audio/webm" in body
    [entry] = audit.read("v1")
    assert entry["event"] == "stt_call" and entry["provider"] == "elevenlabs"
    assert entry["outcome"] == "ok" and entry["language"] == "ara" and entry["duration_s"] == 2.4
    assert "test-eleven-key" not in str(entry)


@respx.mock
def test_quota_error_falls_back_to_groq_whisper(client: TestClient, audit: AuditLog) -> None:
    respx.post(SCRIBE_URL).mock(
        return_value=httpx.Response(
            401, json={"detail": {"status": "quota_exceeded", "message": "Quota exceeded."}}
        )
    )
    whisper = respx.post(WHISPER_URL).mock(
        return_value=httpx.Response(
            200, json={"text": f" {ARABIC} ", "language": "arabic", "duration": 2.4}
        )
    )
    r = upload(client, name="clip.m4a", mime="audio/x-m4a")
    assert r.json() == {"transcribed_text": ARABIC}
    assert b"whisper-large-v3-turbo" in whisper.calls[0].request.content
    first, second = audit.read("v1")
    assert (first["provider"], first["outcome"], first["status"]) == ("elevenlabs", "quota", 401)
    assert "quota_exceeded" in first["error"]
    assert (second["provider"], second["outcome"], second["language"]) == ("groq", "ok", "arabic")


@respx.mock
def test_all_providers_failing_returns_503(client: TestClient) -> None:
    respx.post(SCRIBE_URL).mock(return_value=httpx.Response(500, json={"detail": "boom"}))
    respx.post(WHISPER_URL).mock(return_value=httpx.Response(503, json={"error": {}}))
    r = upload(client)
    assert r.status_code == 503 and r.json()["error"]["code"] == "provider_unavailable"
    assert "elevenlabs/scribe_v3: unavailable" in r.json()["error"]["message"]


def test_unsupported_format_is_rejected(client: TestClient) -> None:
    r = upload(client, name="notes.txt", mime="text/plain")
    assert r.status_code == 415 and "webm, ogg, wav, mp3, m4a" in r.json()["error"]["message"]


def test_extension_is_used_when_the_mime_type_is_generic(client: TestClient) -> None:
    assert voice.audio_format("clip.MP3", "application/octet-stream") == "mp3"
    assert voice.audio_format("blob", "audio/ogg; codecs=opus") == "ogg"


def test_empty_and_oversized_audio(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert upload(client, data=b"").status_code == 422
    monkeypatch.setattr(voice, "MAX_AUDIO_BYTES", 10)
    assert upload(client, data=b"x" * 11).status_code == 413


def test_chat_page_and_its_endpoints(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and '<script src="/static/app.js">' in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/v1/voice/config").json() == {
        "auto_send_transcript": True,
        "max_audio_mb": 25,
    }
    assert client.get("/api/v1/hospital").json()["name_ar"] == "مجموعة دي ام اس"


EGYPTIAN = "انا عايز أحجز مع دكتور، عندي كحة جامدة من امبارح وبقالي يومين تعبان"


@respx.mock
def test_egyptian_transcript_is_returned_word_for_word(client: TestClient) -> None:
    """Only invisible bidi marks are removed; no dialect word is changed to MSA."""
    marked = "\u200f" + EGYPTIAN.replace("كحة", "\u2067كحة\u2069") + "\u200e"
    respx.post(SCRIBE_URL).mock(
        return_value=httpx.Response(200, json={**SCRIBE_OK, "text": marked})
    )
    r = upload(client)
    assert r.json() == {"transcribed_text": EGYPTIAN}


def test_scribe_and_whisper_options_are_sent_only_when_set() -> None:
    plain = ElevenLabsScribe("k", "scribe_v3")
    assert plain._options == {"model_id": "scribe_v3", "tag_audio_events": "false"}
    tuned = ElevenLabsScribe("k", "scribe_v3", language_code="ar", temperature=0, no_verbatim=False)
    assert tuned._options["language_code"] == "ar"
    assert (tuned._options["temperature"], tuned._options["no_verbatim"]) == ("0", "false")
    whisper = GroqWhisper("k", "whisper-large-v3-turbo", language="ar", prompt="انا عايز")
    assert whisper._options == {"language": "ar", "prompt": "انا عايز"}
    assert GroqWhisper("k", "whisper-large-v3-turbo")._options == {}


def test_primary_provider_comes_first(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import get_settings

    monkeypatch.setenv("STT_PRIMARY", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-eleven-key")
    get_settings.cache_clear()
    deps.get_stt_chain.cache_clear()
    try:
        assert [p.name for p in deps.get_stt_chain().providers] == ["groq", "elevenlabs"]
    finally:
        get_settings.cache_clear()
        deps.get_stt_chain.cache_clear()
