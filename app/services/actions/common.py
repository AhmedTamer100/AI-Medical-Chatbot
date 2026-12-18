"""Shared pieces of the action path: the handler context, result type and item builders.

Every value in an action response comes from the hospital repository (SQLite), never from
the LLM; the router only supplies the user's own words, which the resolver maps to IDs.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from rapidfuzz import fuzz

from app.domain.hospital import Branch, Doctor, Hospital, Specialty
from app.domain.responses import BranchItem, ChatResponse, DoctorItem, SpecialtyItem
from app.domain.routing import Entities
from app.domain.session import Candidate, SessionState
from app.infrastructure.db.base import AppointmentStore, HospitalReader
from app.services.actions.resolver import Resolver, clean
from app.services.actions.symptoms import match_symptoms
from app.services.language import Lang, dialect_to_msa

if TYPE_CHECKING:
    from app.services.actions.places import PlaceResolver
    from app.services.retrieval import RetrievedEntry

IN_MESSAGE = 85  # partial_ratio for "the user wrote this entity in this message"


@dataclass
class ActionContext:
    repo: HospitalReader
    resolver: Resolver
    hospital: Hospital
    session: SessionState
    entities: Entities
    lang: Lang
    places: "PlaceResolver"
    message: str = ""
    queries: list[str] = field(default_factory=list)  # router's symptom-only search queries
    uses_context: bool = False
    # KB search for symptoms the lexicon does not know (None in code paths without an index).
    find_conditions: "Callable[[list[str]], list[RetrievedEntry]] | None" = None
    appointments: AppointmentStore | None = None  # the bookings made in this session


def explicit_entities(
    entities: Entities,
    message: str,
    session: SessionState,
    resolver: Resolver,
    places: "PlaceResolver",
) -> tuple[Entities, list[str]]:
    """Drop a location, specialty or symptoms the router copied from the session.

    Remembered values stay soft (a first try the booking code may relax), while values the
    user actually wrote are firm. Only an entity that is absent from the message and points
    to what the session slots already hold is dropped, so nothing the user said is lost.
    """
    text = f"{clean(message)} {clean(dialect_to_msa(message))}"
    slots = session.slots

    def same_location(value: str) -> bool:
        place = places.resolve(value)
        if place is None:
            return False
        if place.scope == "branch":
            return place.branches[0].id == slots.branch_id
        return place.country_en == slots.country

    def same_specialty(value: str) -> bool:
        match = resolver.resolve_specialty(value).one
        return match is not None and slots.specialty_ids[:1] == [match.id]

    def same_symptoms(value: str) -> bool:
        ids = match_symptoms(value).specialty_ids
        return bool(ids) and ids == slots.specialty_ids

    checks = (
        ("location", same_location, bool(slots.branch_id or slots.country)),
        ("specialty", same_specialty, bool(slots.specialty_ids)),
        ("symptoms", same_symptoms, bool(slots.specialty_ids)),
    )
    updates: dict[str, None] = {}
    for name, same, remembered in checks:
        value = getattr(entities, name)
        if not value or not remembered or fuzz.partial_ratio(clean(value), text) >= IN_MESSAGE:
            continue
        if same(value):
            updates[name] = None
    dropped = [f"{k}={getattr(entities, k)}" for k in updates]
    return entities.model_copy(update=updates), dropped


GuideSituation = Literal[
    "recommend",
    "ask_location",
    "ask_specialty",
    "confirm_place",
    "ask_doctor",
    "declined_doctor",  # "no" to "Do you mean Dr. X?": nothing booked, how to continue
    "kept_booking",  # "no" to "Cancel your booking with Dr. X?"
    "no_booking",  # cancel / my bookings with no booking in this session
    "not_offered",  # a specialty or service the hospital does not have
]


@dataclass(frozen=True)
class GuideRequest:
    """A reply the conversation agent writes in its own words from these facts (all from
    the hospital data); the outcome's `response` is the fixed template used if it fails."""

    situation: GuideSituation
    facts: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionOutcome:
    response: ChatResponse
    slots: dict[str, Any] = field(default_factory=dict)  # updates for session.slots
    candidates: list[Candidate] | None = None  # None = keep, [] = clear
    guide: GuideRequest | None = None  # set for questions and advice written by the LLM


def doctor_item(d: Doctor, repo: HospitalReader) -> DoctorItem:
    s = repo.get_specialty(d.specialty_id)
    b = repo.get_branch(d.branch_id)
    return DoctorItem(
        doctor_id=d.id,
        name=d.name_en,
        name_ar=d.name_ar,
        specialty_id=d.specialty_id,
        specialty=s.name_en if s else None,
        specialty_ar=s.name_ar if s else None,
        branch_id=d.branch_id,
        branch=b.city_en if b else None,
        branch_ar=b.city_ar if b else None,
        country=b.country_en if b else None,
        country_ar=b.country_ar if b else None,
        years_experience=d.years_experience,
        languages=d.languages,
    )


def doctor_items(doctors: list[Doctor], repo: HospitalReader) -> list[DoctorItem] | None:
    """Items for an optional list field: None when empty, so the field is left out."""
    return [doctor_item(d, repo) for d in doctors] or None


def branch_item(b: Branch) -> BranchItem:
    return BranchItem(
        branch_id=b.id,
        branch=b.city_en,
        branch_ar=b.city_ar,
        hospital=b.name_en,
        hospital_ar=b.name_ar,
        country=b.country_en,
        country_ar=b.country_ar,
        address=b.address_en,
        address_ar=b.address_ar,
        phone=b.phone,
        working_hours=b.working_hours_en,
        working_hours_ar=b.working_hours_ar,
    )


def specialty_item(s: Specialty) -> SpecialtyItem:
    return SpecialtyItem(specialty_id=s.id, name=s.name_en, name_ar=s.name_ar)


def candidates_of(doctors: list[Doctor]) -> list[Candidate]:
    return [Candidate(doctor_id=d.id, name_en=d.name_en, name_ar=d.name_ar) for d in doctors]
