"""Router output (ARCHITECTURE.md §2 stage 3, §3.1)."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Route(StrEnum):
    MEDICAL = "medical"
    ACTION = "action"
    CHAT = "chat"
    OUT_OF_SCOPE = "out_of_scope"


class ActionType(StrEnum):
    BOOK_APPOINTMENT = "book_appointment"
    LIST_DOCTORS = "list_doctors"
    LIST_SPECIALIZATIONS = "list_specializations"
    LIST_BRANCHES = "list_branches"
    DOCTOR_PROFILE = "doctor_profile"
    # "Which doctor / specialty should I see?": answered in words (a specialty and why),
    # never with a doctor list.
    RECOMMEND_SPECIALTY = "recommend_specialty"
    CANCEL_APPOINTMENT = "cancel_appointment"
    LIST_APPOINTMENTS = "list_appointments"


class Urgency(StrEnum):
    ROUTINE = "routine"
    SOON = "soon"
    EMERGENCY = "emergency"


class Complexity(StrEnum):
    LOW = "low"
    HIGH = "high"


class Entities(BaseModel):
    """Entity strings exactly as the user wrote them in this message; code resolves them.

    `specialty` is a medical specialty only ("cardiologists", "باطنة"); symptom or disease
    words ("كحة", "heart disease") go in `symptoms`, which code maps to specialties.
    `location` is any place: a branch city, a country, another city or a district.
    """

    model_config = ConfigDict(extra="forbid")

    doctor: str | None = None
    specialty: str | None = None
    location: str | None = None
    symptoms: str | None = None


class RouterDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: Route
    action: ActionType | None = None
    entities: Entities = Field(default_factory=Entities)
    uses_context: bool = False
    urgency: Urgency = Urgency.ROUTINE
    complexity: Complexity = Complexity.LOW
    query_msa: str | None = None
    query_en: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
