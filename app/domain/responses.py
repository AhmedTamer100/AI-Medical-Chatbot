"""The response contract (ARCHITECTURE.md §4): exactly one of two shapes.

`AnswerResponse` -> {"answer": "..."}; `ActionResponse` -> {"action": "...", ...}.
Field names follow the brief's samples (English canonical values), plus IDs and `*_ar` fields.
Serialize with `dump_response()` so unset fields are dropped, matching the samples.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# not_available_here: the place exists but lacks the recommended specialty; the response
# carries the nearest branches that have it (`available_doctors`), the labelled alternative
# specialty at the place, and Internal Medicine as a first contact when neither is there.
# needs_confirmation: a yes/no question before acting (a partly matched doctor name, a
# cancellation); cancelled: the appointment was cancelled.
ActionStatus = Literal[
    "ready",
    "needs_selection",
    "needs_confirmation",
    "cancelled",
    "not_found",
    "not_available_here",
]
MatchSource = Literal["explicit", "symptoms", "context"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnswerResponse(_Strict):
    answer: str


# --- items used inside actions ---


class DoctorItem(_Strict):
    doctor_id: str
    name: str
    name_ar: str
    specialty_id: str | None = None
    specialty: str | None = None
    specialty_ar: str | None = None
    branch_id: str | None = None
    branch: str | None = None
    branch_ar: str | None = None
    country: str | None = None
    country_ar: str | None = None
    years_experience: int | None = None
    languages: list[str] | None = None


class BranchItem(_Strict):
    branch_id: str
    branch: str  # city, as in the brief ("Cairo")
    branch_ar: str
    hospital: str  # display name ("DMS Medical Group - Cairo Branch")
    hospital_ar: str
    country: str
    country_ar: str
    address: str | None = None
    address_ar: str | None = None
    phone: str | None = None
    working_hours: str | None = None
    working_hours_ar: str | None = None


class SpecialtyItem(_Strict):
    specialty_id: str
    name: str
    name_ar: str
    # Two specialties fit (cough → Pulmonology, ENT): when to choose this one, from the data,
    # and whether the user's words point to it ("severe cough" → Pulmonology).
    hint: str | None = None
    hint_ar: str | None = None
    recommended: bool | None = None


class SpecialtyBranches(_Strict):
    """A specialty and the branches (cities) that offer it."""

    specialty_id: str
    name: str
    name_ar: str
    branches: list[str]
    branches_ar: list[str]
    branch_ids: list[str]


class AppointmentItem(_Strict):
    appointment_id: int
    status: Literal["booked", "cancelled"]
    doctor_id: str
    doctor_name: str
    doctor_name_ar: str
    specialty_id: str
    specialty: str
    specialty_ar: str
    branch_id: str
    branch: str
    branch_ar: str
    created_at: str  # ISO 8601, UTC


class _ActionBase(_Strict):
    action: str  # narrowed to a Literal in each subclass; declared here so it serializes first
    status: ActionStatus | None = None
    # Valid options returned with status "not_found" (and for clarifying choices).
    available_branches: list[BranchItem] | None = None
    available_specializations: list[SpecialtyItem] | None = None
    available_doctors: list[DoctorItem] | None = None
    # The second specialty of a symptom match (ENT for a cough) at the requested place,
    # shown under its own label: when the place lacks the recommended specialty, or when the
    # symptoms point to it directly (throat, nose, ear).
    alternative_specialty: SpecialtyItem | None = None
    alternative_doctors: list[DoctorItem] | None = None
    # Internal Medicine at the requested place, when it has neither specialty.
    first_contact_doctors: list[DoctorItem] | None = None
    # Set when the user asked for the "best" doctor: doctors are not ranked, only ordered by
    # years of experience (always the order within a branch).
    sorted_by: Literal["years_experience"] | None = None
    # How the result was chosen, so a client can explain it without free text:
    specialties: list[SpecialtyItem] | None = None  # the full list, primary first
    match_source: MatchSource | None = None
    symptoms: str | None = None  # the user's symptom words, when match_source is "symptoms"
    matched_condition: str | None = None  # KB entry ID the specialties came from
    location_scope: Literal["branch", "country"] | None = None
    requested_location: str | None = None  # the user's words
    country: str | None = None
    country_ar: str | None = None
    no_branch_in_city: bool | None = None  # a known city without a branch (→ its country)
    city: str | None = None
    city_ar: str | None = None


# --- action responses ---


class BookAppointment(_ActionBase):
    action: Literal["book_appointment"] = "book_appointment"
    hospital_id: str | None = None
    hospital: str | None = None
    hospital_ar: str | None = None
    branch_id: str | None = None
    branch: str | None = None
    branch_ar: str | None = None
    specialty_id: str | None = None
    specialty: str | None = None
    specialty_ar: str | None = None
    doctor_id: str | None = None
    doctor_name: str | None = None
    doctor_name_ar: str | None = None


class SelectDoctor(_ActionBase):
    action: Literal["select_doctor"] = "select_doctor"
    branch_id: str | None = None
    branch: str | None = None
    branch_ar: str | None = None
    specialty_id: str | None = None
    specialty: str | None = None
    specialty_ar: str | None = None
    doctors: list[DoctorItem]


class ListDoctors(_ActionBase):
    action: Literal["list_doctors"] = "list_doctors"
    # "all": every doctor at the place, every specialty (grouped by branch, then specialty).
    scope: Literal["all"] | None = None
    specialty_id: str | None = None
    specialty: str | None = None
    specialty_ar: str | None = None
    branch_id: str | None = None
    branch: str | None = None
    branch_ar: str | None = None
    doctors: list[DoctorItem] = Field(default_factory=list)


class ListSpecializations(_ActionBase):
    action: Literal["list_specializations"] = "list_specializations"
    branch_id: str | None = None
    branch: str | None = None
    branch_ar: str | None = None
    specializations: list[str] = Field(default_factory=list)  # English names, as in the brief
    specializations_ar: list[str] = Field(default_factory=list)  # same order
    specialization_ids: list[str] = Field(default_factory=list)  # same order
    # Hospital-wide list: the branches offering each specialty.
    specialization_branches: list[SpecialtyBranches] | None = None


class ListBranches(_ActionBase):
    action: Literal["list_branches"] = "list_branches"
    specialty_id: str | None = None  # set when filtered by specialty
    specialty: str | None = None
    specialty_ar: str | None = None
    branches: list[BranchItem] = Field(default_factory=list)


class DoctorProfile(_ActionBase):
    action: Literal["doctor_profile"] = "doctor_profile"
    doctor_id: str | None = None
    doctor_name: str | None = None
    doctor_name_ar: str | None = None
    title: str | None = None
    title_ar: str | None = None
    specialty_id: str | None = None
    specialty: str | None = None
    specialty_ar: str | None = None
    branch_id: str | None = None
    branch: str | None = None
    branch_ar: str | None = None
    hospital: str | None = None
    hospital_ar: str | None = None
    years_experience: int | None = None
    languages: list[str] | None = None
    working_days: list[str] | None = None


class ConfirmDoctor(_ActionBase):
    """A doctor name that matched one doctor only partly ("Dr Ahmed"): book after a yes."""

    action: Literal["confirm_doctor"] = "confirm_doctor"
    doctor_id: str
    doctor_name: str
    doctor_name_ar: str
    specialty_id: str
    specialty: str
    specialty_ar: str
    branch_id: str
    branch: str
    branch_ar: str
    country: str | None = None
    country_ar: str | None = None


class CancelAppointment(_ActionBase):
    """needs_confirmation (one appointment, cancel after a yes) → cancelled; needs_selection
    (several, the user picks from `appointments`)."""

    action: Literal["cancel_appointment"] = "cancel_appointment"
    appointment: AppointmentItem | None = None
    appointments: list[AppointmentItem] | None = None


class ListAppointments(_ActionBase):
    action: Literal["list_appointments"] = "list_appointments"
    appointments: list[AppointmentItem] = Field(default_factory=list)


ActionResponse = Annotated[
    BookAppointment
    | SelectDoctor
    | ListDoctors
    | ListSpecializations
    | ListBranches
    | DoctorProfile
    | ConfirmDoctor
    | CancelAppointment
    | ListAppointments,
    Field(discriminator="action"),
]
ChatResponse = AnswerResponse | ActionResponse


def dump_response(response: AnswerResponse | BaseModel) -> dict[str, Any]:
    """JSON-ready dict without unset/None fields (matches the brief's samples)."""
    return response.model_dump(mode="json", exclude_none=True)
