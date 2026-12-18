"""Clarifying questions and advice of the action path, as `ActionOutcome`s with a guide.

Each outcome carries the facts (from the hospital data) for the conversation agent to word
the reply itself, and a fixed template as the response if that fails.
"""

from dataclasses import replace
from typing import Any

from app.domain.hospital import Branch, Doctor
from app.domain.responses import AnswerResponse
from app.services.actions.common import ActionContext, ActionOutcome, GuideRequest
from app.services.actions.matching import (
    Found,
    Located,
    SpecialtyChoice,
    branches_for,
    wants_best,
)
from app.services.actions.places import Place
from app.services.actions.symptoms import is_child
from app.services.conversation import clarify
from app.services.templates import render

MAX_OPTIONS = 6


def _city(b: Branch, ar: bool) -> str:
    return b.city_ar if ar else b.city_en


def place_name(place: Place, ar: bool) -> str:
    """How the place is called to the user: its branch city, country or city."""
    if place.no_branch_in_city:
        return (place.city_ar if ar else place.city_en) or place.requested
    if place.branch is not None:
        return _city(place.branch, ar)
    return place.country_ar if ar else place.country_en


def branches_by_country(branches: list[Branch], ar: bool) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for b in branches:
        out.setdefault(b.country_ar if ar else b.country_en, []).append(_city(b, ar))
    return out


def _options(by_country: dict[str, list[str]], ar: bool) -> str:
    joiner, sep = ("، ", "؛ ") if ar else (", ", "; ")
    return sep.join(f"{c} ({joiner.join(cities)})" for c, cities in by_country.items())


def _names(choice: SpecialtyChoice, ar: bool) -> list[str]:
    return [s.name_ar if ar else s.name_en for s in choice.specialties]


def _cities_of(ctx: ActionContext, doctors: list[Doctor], ar: bool) -> list[str]:
    branches = [b for d in doctors if (b := ctx.repo.get_branch(d.branch_id))]
    return list(dict.fromkeys(_city(b, ar) for b in branches))


def ask_specialty(ctx: ActionContext, place: Place | None, slots: dict) -> ActionOutcome:
    """Which specialty (or symptom)? Options: specialties offered in the place, if any."""
    ar = ctx.lang == "ar"
    if place is None:
        options = ctx.repo.list_specialties()
    else:
        seen = {s.id: s for b in place.branches for s in ctx.repo.list_specialties(b.id)}
        options = list(seen.values())
    facts = {
        "specialties_offered": [s.name_ar if ar else s.name_en for s in options],
        "user_location": place_name(place, ar) if place else None,
    }
    return ActionOutcome(
        clarify("ask_specialty", ctx.lang, options[:MAX_OPTIONS]),
        slots,
        guide=GuideRequest("ask_specialty", facts),
    )


def ask_location(ctx: ActionContext, choice: SpecialtyChoice, slots: dict) -> ActionOutcome:
    """Which country or city? Never a doctor list before the place is known."""
    ar = ctx.lang == "ar"
    offering = branches_for(ctx, replace(choice, specialties=choice.specialties[:1]), None)
    names = _names(choice, ar)
    response = AnswerResponse(
        answer=render(
            "ask_location",
            ctx.lang,
            specialty=(" أو " if ar else " or ").join(names[:1]),
            options=_options(branches_by_country(offering, ar), ar),
        )
    )
    facts = {
        "recommended_specialty": names[0] if names else None,
        "our_branches_by_country": branches_by_country(ctx.repo.list_branches(), ar),
        "branches_with_this_specialty": [_city(b, ar) for b in offering],
        "user_asked_for_the_best_doctor": wants_best(ctx.message),
    }
    return ActionOutcome(response, slots, guide=GuideRequest("ask_location", facts))


def confirm_place(ctx: ActionContext, located: Located, slots: dict) -> ActionOutcome:
    """ "Did you mean Giza?" for a place name that is probably misspelt."""
    assert located.suggestion is not None
    name = place_name(located.suggestion, ctx.lang == "ar")
    response = AnswerResponse(answer=render("confirm_place", ctx.lang, place=name))
    facts = {"user_wrote": located.unknown, "did_you_mean": name}
    return ActionOutcome(response, slots, guide=GuideRequest("confirm_place", facts))


def recommend(
    ctx: ActionContext,
    choice: SpecialtyChoice,
    located: Located,
    found: Found | None,
    slots: dict,
) -> ActionOutcome:
    """ "Which doctor should I see?": the specialty and why, then where (no doctor cards)."""
    ar = ctx.lang == "ar"
    names = _names(choice, ar)
    place = located.place
    where = place_name(place, ar) if place else None
    facts: dict[str, Any] = {
        "recommended_specialty": names[0],
        "other_specialty": names[1] if len(names) > 1 else None,
        "symptoms": choice.symptoms or ", ".join(ctx.session.slots.symptoms) or None,
        "health_topic": choice.matched_condition,
        "in_our_medical_guide": choice.in_guide,
        "patient": "a child" if is_child(ctx.message) else None,
        "user_location": where,
    }
    if len(choice.specialties) > 1:
        lang = "ar" if ar else "en"
        facts["when_to_choose"] = {
            n: choice.hints[s.id][lang]
            for n, s in zip(names, choice.specialties, strict=True)
            if s.id in choice.hints
        }
        facts["recommended_is_clear"] = choice.recommended
    if place is None or found is None:
        by_country = branches_by_country(ctx.repo.list_branches(), ar)
        facts["our_branches_by_country"] = by_country
        line = render("recommend_ask_place", ctx.lang, options=_options(by_country, ar))
    elif found.doctors:
        facts["available_at_user_location"] = True
        line = render("recommend_here", ctx.lang, specialty=names[0], place=where)
    else:
        nearest = _cities_of(ctx, found.elsewhere, ar)
        alternative = found.alternative
        facts |= {
            "available_at_user_location": False,
            "nearest_branches_with_it": nearest,
            "other_specialty_at_user_location": (
                (alternative.name_ar if ar else alternative.name_en) if alternative else None
            ),
        }
        joined = ("، " if ar else ", ").join(nearest)
        line = render(
            "recommend_not_here", ctx.lang, specialty=names[0], place=where, nearest=joined
        )
    text = render("recommend_specialty", ctx.lang, specialty=names[0], location_line=line)
    return ActionOutcome(AnswerResponse(answer=text), slots, guide=GuideRequest("recommend", facts))


def not_offered(ctx: ActionContext, requested: str, place: Place | None) -> ActionOutcome:
    """A specialty or service we do not have ("cancer doctors", "pharmacists"): say so
    honestly and who can help instead (Internal Medicine assesses and refers)."""
    ar = ctx.lang == "ar"
    if place is None:
        offered = ctx.repo.list_specialties()
    else:
        seen = {s.id: s for b in place.branches for s in ctx.repo.list_specialties(b.id)}
        offered = list(seen.values())
    names = [s.name_ar if ar else s.name_en for s in offered]
    im = ctx.repo.get_specialty("IM")
    suggested = (im.name_ar if ar else im.name_en) if im else None
    response = AnswerResponse(
        answer=render(
            "not_offered",
            ctx.lang,
            requested=requested,
            options=("، " if ar else ", ").join(names),
        )
    )
    facts = {
        "requested": requested,
        "specialties_offered": names,
        "suggested_specialty": suggested,
        "user_location": place_name(place, ar) if place else None,
    }
    return ActionOutcome(response, guide=GuideRequest("not_offered", facts))
