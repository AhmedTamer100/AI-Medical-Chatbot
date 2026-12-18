"""Checkpoint 8c code rules: yes/no, the rule-based fallback router, specialty hints and
severity, the fallback specialty, and the cancel/book keywords. No LLM."""

import pytest

from app.domain.routing import ActionType, Route
from app.infrastructure.db.repositories import HospitalRepository
from app.services.actions.places import PlaceResolver
from app.services.actions.resolver import Resolver
from app.services.actions.symptoms import (
    all_hints,
    fallback_specialty,
    hints_for,
    is_child,
    match_symptoms,
)
from app.services.confirmation import yes_no
from app.services.fallback_router import FallbackRouter


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("yes", "yes"),
        ("Yes please book it", "yes"),
        ("أيوه", "yes"),
        ("تمام", "yes"),
        ("نعم، هو", "yes"),
        ("ok", "yes"),
        ("no", "no"),
        ("لا", "no"),
        ("لأ شكرا", "no"),
        ("مش ده", "no"),
        ("no i mean all the doctors for all the diseases", None),  # says something new
        ("i need to book with DR SARA", None),
        ("Dr Ahmed", None),
    ],
)
def test_yes_no(text: str, expected: str | None) -> None:
    assert yes_no(text) == expected


@pytest.fixture(scope="module")
def fallback(hospital_repo: HospitalRepository) -> FallbackRouter:
    return FallbackRouter(hospital_repo, PlaceResolver(hospital_repo, Resolver(hospital_repo)))


@pytest.mark.parametrize(
    ("text", "action", "entities"),
    [
        ("من هم أطباء طب العيون في فرع الجيزة؟", ActionType.LIST_DOCTORS, {"location": "جيزه"}),
        ("Who are the cardiologists at the Riyadh branch?", ActionType.LIST_DOCTORS, {}),
        ("cancel my appointment with Dr Ahmed El-Sayed", ActionType.CANCEL_APPOINTMENT,
         {"doctor": "Ahmed El-Sayed"}),
        ("الغي الحجز", ActionType.CANCEL_APPOINTMENT, {}),
        ("حجوزاتي", ActionType.LIST_APPOINTMENTS, {}),
        ("my bookings", ActionType.LIST_APPOINTMENTS, {}),
        ("i need to book with Dr ahmed", ActionType.BOOK_APPOINTMENT, {"doctor": "ahmed"}),
        ("ايه الاقسام المتاحة في القاهرة", ActionType.LIST_SPECIALIZATIONS, {}),
        ("What branches do you have?", ActionType.LIST_BRANCHES, {}),
        ("عايز دكتور قلب في القاهرة", ActionType.LIST_DOCTORS, {"doctor": None}),
    ],
)  # fmt: skip
def test_fallback_router_clear_requests(
    fallback: FallbackRouter, text: str, action: ActionType, entities: dict
) -> None:
    decision = fallback.route(text)
    assert decision is not None and decision.route == Route.ACTION
    assert decision.action == action
    for key, value in entities.items():
        assert getattr(decision.entities, key) == value


def test_fallback_router_chat_medical_and_unclear(fallback: FallbackRouter) -> None:
    assert fallback.route("hi").route == Route.CHAT
    assert fallback.route("what's your name ?").route == Route.CHAT
    assert fallback.route("I have a headache").route == Route.MEDICAL
    assert fallback.route("tell me something interesting") is None  # → "service busy"


def test_two_specialty_rules_have_hints_in_both_languages() -> None:
    pairs = all_hints()
    assert {frozenset(p) for p, _ in pairs} >= {frozenset({"PULM", "ENT"})}
    for specs, hints in pairs:
        assert set(hints) == set(specs)
        assert all(h["en"] and h["ar"] for h in hints.values())
    assert hints_for(["ENT", "PULM"]) == hints_for(["PULM", "ENT"])  # either order


def test_cough_hints_are_the_requested_wording() -> None:
    hints = match_symptoms("كحة").hints
    assert hints["PULM"]["en"] == "severe or persistent cough, or with shortness of breath"
    assert hints["PULM"]["ar"] == "كحة شديدة أو مستمرة أو مع ضيق في التنفس"
    assert hints["ENT"]["en"] == "milder cough, or with throat, nose or sinus symptoms"
    assert hints["ENT"]["ar"] == "كحة أخف أو مع أعراض في الحلق أو الأنف أو الجيوب الأنفية"


@pytest.mark.parametrize(
    ("text", "recommended"),
    [
        ("كحة", None),  # both fit: the user decides
        ("كحة شديدة", "PULM"),
        ("كحة جامدة", "PULM"),
        ("severe cough", "PULM"),
        ("a really bad cough", "PULM"),
        ("كحة والتهاب في الحلق", "ENT"),
        ("high blood pressure", None),  # "high" is part of the symptom, not severity
    ],
)
def test_severity_and_direct_symptoms_pick_the_recommended(
    text: str, recommended: str | None
) -> None:
    assert match_symptoms(text).recommended == recommended


@pytest.mark.parametrize(
    ("text", "specialty"),
    [
        ("طب لو ابن اخويا عنده مرض مناعي المفروض اروح لمين", "PED"),
        ("my nephew has an immune disease", "PED"),
        ("انا حامل وعندي مرض مناعي", "OBGYN"),
        ("I have an immune disease", "IM"),
    ],
)
def test_fallback_specialty(text: str, specialty: str) -> None:
    assert fallback_specialty(text) == specialty


def test_child_terms_include_relatives() -> None:
    assert is_child("ابن اخويا") and is_child("my niece") and not is_child("اخويا")
