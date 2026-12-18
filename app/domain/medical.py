"""Medical agent output (ARCHITECTURE.md §4). Only `answer` reaches the user; the rest goes
to the session (suggested specialty and symptoms, used by booking and follow-ups) and the
audit log (sources)."""

from pydantic import BaseModel, ConfigDict, Field

from app.domain.knowledge import KBUrgency, SpecialtyId


class MedicalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    suggested_specialty_id: SpecialtyId
    urgency: KBUrgency
    used_entry_ids: list[str]
    symptoms: list[str] = Field(default_factory=list)  # short English phrases
