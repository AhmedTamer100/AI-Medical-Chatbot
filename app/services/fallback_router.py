"""Rule-based router, used only when the LLM router cannot be reached (every provider is
rate-limited or down). Clear requests still get an answer instead of "service busy":

  "من هم أطباء طب العيون في فرع الجيزة؟" → list_doctors(specialty, location)
  "cancel my appointment with Dr Ahmed"  → cancel_appointment(doctor)

Keywords pick the action; the entities are words found by the same lexicons the action
path uses (places, specialties, symptoms), so the dispatcher works unchanged. Anything
unclear returns None and the caller answers "service busy".
"""

import re

from app.domain.routing import ActionType, Entities, Route, RouterDecision
from app.infrastructure.db.base import HospitalReader
from app.services.actions.lexicon import PhraseIndex
from app.services.actions.places import PlaceResolver
from app.services.actions.resolver import clean_specialty
from app.services.actions.symptoms import match_symptoms
from app.services.conversation import template_key
from app.services.language import normalize_ar

# Checked in this order against a lowercased, normalize_ar copy of the message.
_ACTIONS: list[tuple[ActionType, re.Pattern[str]]] = [
    (ActionType.CANCEL_APPOINTMENT, re.compile(
        r"\bcancel|الغاء|الغي|الغ\b|كنسل|إلغاء")),
    (ActionType.LIST_APPOINTMENTS, re.compile(
        r"\bmy\s+(?:appointments?|bookings?|reservations?)\b|حجوزاتي|مواعيدي|حجزي")),
    (ActionType.BOOK_APPOINTMENT, re.compile(
        r"\bbook|\bappointment|\breserve|احجز|حجز|موعد|ميعاد")),
    (ActionType.LIST_SPECIALIZATIONS, re.compile(
        r"\bspecial(?:ty|ties|ization|izations|ities)\b|\bdepartments?\b|تخصص|اقسام|الاقسام")),
    (ActionType.LIST_DOCTORS, re.compile(
        r"\bdoctors?\b|\bdr\b|\bphysicians?\b|اطباء|دكاتره|دكاترة|دكتور|طبيب")),
    (ActionType.LIST_BRANCHES, re.compile(r"\bbranch(?:es)?\b|فروع|فرع")),
]  # fmt: skip
_DOCTOR_NAME = re.compile(
    r"(?:\bdr\.?|\bdoctor|د\.|دكتوره?|الدكتوره?)\s+([\w\-]+(?:\s+(?:el|al|abdel|abd|عبد|ال)?[\w\-]+)?)",
    re.IGNORECASE,
)
_FILLER_AFTER_DR = {"in", "at", "for", "with", "في", "من", "مع", "عند"}


class FallbackRouter:
    def __init__(self, repo: HospitalReader, places: PlaceResolver) -> None:
        self.places = places
        phrases = [
            (clean_specialty(name), s.id)
            for s in repo.list_specialties()
            for name in (s.name_en, s.name_ar, *s.aliases_en, *s.aliases_ar)
        ]
        self.specialties: PhraseIndex[str] = PhraseIndex(phrases)

    def route(self, message: str) -> RouterDecision | None:
        text = normalize_ar(message.lower())
        if template_key(message) is not None:  # hi / thanks / bye / what can you do
            return RouterDecision(route=Route.CHAT, confidence=0.5)
        action = next((a for a, pattern in _ACTIONS if pattern.search(text)), None)
        entities = Entities(
            doctor=self._doctor(message),
            specialty=self._specialty(message),
            location=self.places.mentioned(message),
            symptoms=" ".join(match_symptoms(message).terms) or None,
        )
        wants_doctors = bool(entities.specialty or entities.symptoms)
        if action == ActionType.LIST_BRANCHES and wants_doctors and entities.location:
            action = ActionType.LIST_DOCTORS  # "cardiologists at the Riyadh branch"
        if action is None and entities.specialty:
            action = ActionType.LIST_DOCTORS  # "cardiology in Dubai"
        if action is None:
            if entities.symptoms:  # a health question: the medical path may still answer
                return RouterDecision(route=Route.MEDICAL, entities=entities, confidence=0.4)
            return None
        if action == ActionType.LIST_DOCTORS and entities.doctor and not entities.specialty:
            action = ActionType.DOCTOR_PROFILE
        return RouterDecision(route=Route.ACTION, action=action, entities=entities, confidence=0.5)

    def _specialty(self, message: str) -> str | None:
        text = clean_specialty(message)  # "the cardiologists" → "cardiologist"
        hits = self.specialties.find_all(text)
        if not hits:
            return None
        tokens = self.specialties.tokens(text)
        return " ".join(tokens[hits[0].start : hits[0].start + hits[0].length])

    def _doctor(self, message: str) -> str | None:
        m = _DOCTOR_NAME.search(message)
        if not m:
            return None
        words = [w for w in m.group(1).split() if w.lower() not in _FILLER_AFTER_DR]
        name = " ".join(words)
        if not words or self.specialties.find_all(name) or match_symptoms(name).terms:
            return None  # "doctor of cardiology", "دكتور قلب": not a name
        return name
