"""GET /health — readiness report. Booleans only; never key values."""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.dependencies import db_has_hospital_data, index_is_ready

router = APIRouter(tags=["health"])


class ProvidersStatus(BaseModel):
    gemini: bool
    groq: bool
    elevenlabs: bool
    openrouter: bool


class HealthResponse(BaseModel):
    status: str
    providers: ProvidersStatus
    db_ready: bool
    index_ready: bool


@router.get("/health", response_model=HealthResponse)
def health(
    settings: Annotated[Settings, Depends(get_settings)],
    db_ready: Annotated[bool, Depends(db_has_hospital_data)],
    index_ready: Annotated[bool, Depends(index_is_ready)],
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        providers=ProvidersStatus(
            gemini=settings.has_key("gemini"),
            groq=settings.has_key("groq"),
            elevenlabs=settings.has_key("elevenlabs"),
            openrouter=settings.has_key("openrouter"),
        ),
        db_ready=db_ready,
        index_ready=index_ready,
    )
