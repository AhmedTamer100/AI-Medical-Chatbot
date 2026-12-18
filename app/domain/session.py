"""Conversation memory (ARCHITECTURE.md §10)."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

Language = Literal["ar", "en"]


def _now() -> datetime:
    return datetime.now(UTC)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime = Field(default_factory=_now)


class Candidate(BaseModel):
    """A doctor shown to the user, so "the second one" / "book with her" can be resolved."""

    doctor_id: str
    name_en: str
    name_ar: str


SpecialtyOrigin = Literal["explicit", "symptoms"]


class Slots(BaseModel):
    """What the conversation is about. Each slot has one writer at a time: the latest wins."""

    symptoms: list[str] = Field(default_factory=list)
    # The active specialty list, primary first (at most 2). Written by a medical answer
    # (its suggested specialty) and by an action that named a specialty or symptoms.
    specialty_ids: list[str] = Field(default_factory=list)
    specialty_origin: SpecialtyOrigin | None = None  # how specialty_ids was chosen
    matched_condition: str | None = None  # KB entry behind specialty_ids, when known
    # The user's words point to the first specialty ("severe cough" → Pulmonology, "cough
    # and sore throat" → ENT, listed first): it is marked recommended. Otherwise both fit
    # and the user decides.
    recommended: bool = False
    branch_id: str | None = None  # a branch the user chose (cleared by a country)
    country: str | None = None  # country_en of a country-wide location (cleared by a branch)
    doctor_id: str | None = None


class Pending(BaseModel):
    """A yes/no question the assistant just asked; the next message answers it."""

    kind: Literal["book", "cancel"]
    doctor_id: str | None = None  # book: the doctor to book after a yes
    appointment_id: int | None = None  # cancel: the appointment to cancel after a yes


class SessionState(BaseModel):
    session_id: str
    language: Language = "en"
    language_override: Language | None = None  # explicit "answer in English" / "رد بالعربي"
    recent_turns: list[Turn] = Field(default_factory=list)
    summary: str = ""
    slots: Slots = Field(default_factory=Slots)
    last_candidates: list[Candidate] = Field(default_factory=list)
    pending: Pending | None = None
    turn_count: int = 0
    disclaimer_shown: bool = False  # the medical disclaimer is shown once per conversation
    updated_at: datetime = Field(default_factory=_now)
