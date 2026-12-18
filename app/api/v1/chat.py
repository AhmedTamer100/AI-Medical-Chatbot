"""POST /api/v1/chat: one turn, one of the two response shapes."""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.core.dependencies import get_chat_manager
from app.domain.responses import ChatResponse
from app.services.chat_manager import ChatManager

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100, examples=["demo-1"])
    # Length and content limits are checked by the pre-guard, which answers in the user's
    # language instead of returning a validation error.
    message: str = Field(max_length=20000, examples=["Who are the cardiologists in Riyadh?"])
    # A click in the chat UI: book this doctor (a card), or cancel this booking (after a
    # yes). The message is then only the text shown in the chat; no name matching.
    doctor_id: str | None = Field(default=None, max_length=32)
    appointment_id: int | None = None


@router.post("/chat", response_model=ChatResponse, response_model_exclude_none=True)
async def chat(
    body: ChatRequest, manager: Annotated[ChatManager, Depends(get_chat_manager)]
) -> ChatResponse:
    return await manager.run(body.session_id, body.message, body.doctor_id, body.appointment_id)
