"""Voice: POST /api/v1/voice/transcribe → {"transcribed_text": "..."}.

The transcript is not answered here: the UI puts it in the input box and sends it to
/api/v1/chat like typed text, so voice turns follow the same path (and context) as text.
"""

from pathlib import PurePath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.dependencies import get_stt_chain
from app.core.exceptions import PayloadTooLarge, UnsupportedMedia, ValidationFailed
from app.infrastructure.stt.chain import STTChain

router = APIRouter(prefix="/voice", tags=["voice"])

MAX_AUDIO_BYTES = 25 * 1024 * 1024  # the smaller of the two providers' limits (Groq free tier)
# Accepted formats: extension → MIME type sent to the provider.
AUDIO_TYPES = {
    "webm": "audio/webm",
    "ogg": "audio/ogg",
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
}
_MIME_TO_EXT = {
    "audio/webm": "webm", "video/webm": "webm", "audio/ogg": "ogg", "audio/wav": "wav",
    "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3",
    "audio/mp4": "m4a", "audio/m4a": "m4a", "audio/x-m4a": "m4a",
}  # fmt: skip


class TranscriptResponse(BaseModel):
    transcribed_text: str


class VoiceConfig(BaseModel):
    auto_send_transcript: bool
    max_audio_mb: int


def audio_format(filename: str | None, content_type: str | None) -> str:
    """The audio format from the MIME type (browsers add ";codecs=…") or the extension."""
    mime = (content_type or "").split(";")[0].strip().lower()
    ext = PurePath(filename or "").suffix.lstrip(".").lower()
    fmt = _MIME_TO_EXT.get(mime) or (ext if ext in AUDIO_TYPES else None)
    if fmt is None:
        allowed = ", ".join(AUDIO_TYPES)
        raise UnsupportedMedia(f"Unsupported audio format; use one of: {allowed}.")
    return fmt


@router.post("/transcribe", response_model=TranscriptResponse)
async def transcribe(
    file: Annotated[UploadFile, File(description="webm, ogg, wav, mp3 or m4a; at most 25 MB")],
    stt: Annotated[STTChain, Depends(get_stt_chain)],
    session_id: Annotated[str | None, Form(max_length=100)] = None,
) -> TranscriptResponse:
    fmt = audio_format(file.filename, file.content_type)
    audio = await file.read(MAX_AUDIO_BYTES + 1)
    if len(audio) > MAX_AUDIO_BYTES:
        raise PayloadTooLarge("Audio is larger than 25 MB.")
    if not audio:
        raise ValidationFailed("The audio file is empty.")
    result = await stt.transcribe(audio, f"audio.{fmt}", AUDIO_TYPES[fmt], session_id)
    return TranscriptResponse(transcribed_text=result.text)


@router.get("/config", response_model=VoiceConfig)
def config(settings: Annotated[Settings, Depends(get_settings)]) -> VoiceConfig:
    return VoiceConfig(
        auto_send_transcript=settings.AUTO_SEND_TRANSCRIPT,
        max_audio_mb=MAX_AUDIO_BYTES // (1024 * 1024),
    )
