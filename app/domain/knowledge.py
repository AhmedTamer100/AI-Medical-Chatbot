"""Medical knowledge-base entries (ARCHITECTURE.md §8.2)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

SpecialtyId = Literal[
    "IM", "CARD", "NEURO", "ORTHO", "DERM", "PED", "ENT",
    "OPH", "GI", "PULM", "OBGYN", "URO", "ENDO", "PSY",
]  # fmt: skip
KBUrgency = Literal["routine", "soon", "emergency"]
ReviewStatus = Literal["draft", "approved"]

SOURCE_NOTE = "AI-generated synthetic content for the DMS assessment"


class KBSection(BaseModel):
    """One language version of an entry."""

    model_config = ConfigDict(extra="forbid")

    title: str
    summary: str
    symptoms: list[str]
    possible_causes: list[str]
    self_care: list[str]
    red_flags: list[str]
    when_to_see_doctor: str


class KBContent(BaseModel):
    """The written content of an entry; `KBEntry` adds identity and review fields."""

    model_config = ConfigDict(extra="forbid")

    specialty_ids: list[SpecialtyId]
    urgency: KBUrgency
    en: KBSection
    ar: KBSection


class KBEntry(KBContent):
    id: str
    review_status: ReviewStatus = "draft"
    source_note: str = SOURCE_NOTE


class KBTopic(BaseModel):
    id: str
    title_en: str
    specialty_ids: list[SpecialtyId]
    urgency_hint: KBUrgency = "routine"
    notes: str = ""
