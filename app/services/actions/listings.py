"""Look-up actions: branches, specializations, doctors, doctor profile (ARCHITECTURE.md §4, §9).

Doctor listing rules (matching.find_doctors):
- no place known → ask where (worded by the LLM); never a list;
- a branch → that branch only; a country or a city without a branch → every branch in
  that country, doctors grouped by branch, the most experienced first;
- only the recommended (primary) specialty is listed; the second one is a labelled
  alternative at the place;
- the place lacks the primary → `not_available_here` with its nearest doctors (same country
  first), the alternative at the place and, for symptoms, Internal Medicine there;
- every doctor at a branch only when the user asks for the doctors there and no specialty
  or symptom is active;
- "which doctor should I see?" (recommend_specialty) → the specialty and why, in words.
"""

import re
from dataclasses import replace as dc_replace

from app.domain.hospital import Specialty
from app.domain.responses import (
    DoctorProfile,
    ListBranches,
    ListDoctors,
    ListSpecializations,
    SelectDoctor,
    SpecialtyBranches,
)
from app.services.actions.booking import chosen_doctor_slots
from app.services.actions.common import (
    ActionContext,
    ActionOutcome,
    GuideRequest,
    branch_item,
    candidates_of,
    doctor_item,
)
from app.services.actions.matching import (
    Located,
    SpecialtyChoice,
    branch_fields,
    branches_for,
    choose_specialties,
    find_doctors,
    found_fields,
    locate,
    match_fields,
    slot_updates,
    specialty_fields,
    wants_best,
)
from app.services.actions.places import Place
from app.services.actions.questions import (
    ask_location,
    ask_specialty,
    confirm_place,
    not_offered,
    recommend,
)
from app.services.conversation import clarify
from app.services.language import normalize_ar


def list_branches(ctx: ActionContext) -> ActionOutcome:
    # "What branches do you have?" lists every branch; the remembered specialty filters
    # only a follow-up ("which branches have it?").
    choice = choose_specialties(ctx, use_context=ctx.uses_context)
    located = locate(ctx, use_memory=False)
    if choice.unknown:
        return not_offered(ctx, choice.unknown, located.place)
    if _asks_for_a_branch_city(ctx):  # "مفيش فرع في جدة؟" right after chest doctors
        return list_doctors(_with_location(ctx))
    branches = branches_for(ctx, choice, located.place)
    response = ListBranches(
        **specialty_fields(choice.primary),
        **match_fields(choice, located.place),
        branches=[branch_item(b) for b in branches],
    )
    return ActionOutcome(response, slots=slot_updates(choice, Located()))


def list_specializations(ctx: ActionContext) -> ActionOutcome:
    """A place named now (or, for a follow-up, the remembered one) → its specialties;
    otherwise every specialty with the branches that offer it ("all departments")."""
    located = locate(ctx, use_memory=ctx.uses_context)
    if located.unknown:
        return ActionOutcome(
            ListSpecializations(
                status="not_found",
                available_branches=[branch_item(b) for b in ctx.repo.list_branches()],
            )
        )
    place = located.place
    if place is None:
        specialties = ctx.repo.list_specialties()
    else:
        seen = {s.id: s for b in place.branches for s in ctx.repo.list_specialties(b.id)}
        specialties = list(seen.values())
    response = ListSpecializations(
        **branch_fields(place.branch if place else None),
        **match_fields(SpecialtyChoice(), place),
        specializations=[s.name_en for s in specialties],
        specializations_ar=[s.name_ar for s in specialties],
        specialization_ids=[s.id for s in specialties],
        specialization_branches=_branches_of(ctx, specialties) if place is None else None,
    )
    return ActionOutcome(response, slots=slot_updates(SpecialtyChoice(), located))


def _branches_of(ctx: ActionContext, specialties: list[Specialty]) -> list[SpecialtyBranches]:
    branches = ctx.repo.list_branches()
    out = []
    for s in specialties:
        offering = [b for b in branches if ctx.repo.branch_offers(b.id, s.id)]
        out.append(
            SpecialtyBranches(
                specialty_id=s.id,
                name=s.name_en,
                name_ar=s.name_ar,
                branches=[b.city_en for b in offering],
                branches_ar=[b.city_ar for b in offering],
                branch_ids=[b.id for b in offering],
            )
        )
    return out


def list_doctors(ctx: ActionContext) -> ActionOutcome:
    choice = choose_specialties(ctx)
    located = locate(ctx)
    if located.suggestion is not None:
        return confirm_place(ctx, located, slot_updates(choice, Located()))
    if located.unknown:
        return ActionOutcome(
            ListDoctors(
                status="not_found",
                **specialty_fields(choice.primary),
                available_branches=[branch_item(b) for b in branches_for(ctx, choice, None)],
            ),
            slots=slot_updates(choice, Located()),
        )
    place = located.place
    if choice.unknown:
        return not_offered(ctx, choice.unknown, place)
    if wants_all(ctx) and place is not None:
        return _everyone_at(ctx, located)  # "all the doctors in Egypt", "كل المتاح في القاهرة"
    if not choice.specialties:
        if place is not None and located.from_message and place.branch is not None:
            return _everyone_at(ctx, located)  # "Who are the doctors in Dubai?"
        return ask_specialty(ctx, place, slot_updates(choice, located))

    found = find_doctors(ctx, choice, located)
    if found.needs_location:
        return ask_location(ctx, choice, slot_updates(choice, located))
    response = ListDoctors(
        **found_fields(ctx, choice, found),
        doctors=[doctor_item(d, ctx.repo) for d in found.doctors],
    )
    return ActionOutcome(
        response, slots=slot_updates(choice, located), candidates=candidates_of(found.shown)
    )


def recommend_specialty(ctx: ActionContext) -> ActionOutcome:
    """ "Which doctor should I go to?": the specialty and why, then the place, in words.

    "Who is the best one in Giza?" names a place and asks for doctors: that is a list.
    """
    choice = choose_specialties(ctx)
    located = locate(ctx)
    if located.from_message and located.place is not None and wants_best(ctx.message):
        return list_doctors(ctx)
    if located.suggestion is not None:
        return confirm_place(ctx, located, slot_updates(choice, Located()))
    if choice.unknown:
        return not_offered(ctx, choice.unknown, located.place)
    if located.unknown:
        located = Located()  # an unknown place: recommend, then ask where among ours
    if not choice.specialties:
        return ask_specialty(ctx, located.place, slot_updates(choice, located))
    found = find_doctors(ctx, choice, located) if located.place else None
    return recommend(ctx, choice, located, found, slot_updates(choice, located))


def _everyone_at(ctx: ActionContext, located: Located) -> ActionOutcome:
    """Every doctor at the place, grouped by branch, then specialty (dataset order), the
    most experienced first. The active specialty is cleared: the user asked for everyone."""
    place = located.place
    assert place is not None
    order = {s.id: i for i, s in enumerate(ctx.repo.list_specialties())}
    doctors = [
        d
        for b in place.branches
        for d in sorted(
            ctx.repo.list_doctors(branch_id=b.id),
            key=lambda d: (order.get(d.specialty_id, 99), -d.years_experience),
        )
    ]
    response = ListDoctors(
        scope="all" if place.scope == "country" or wants_all(ctx) else None,
        **branch_fields(place.branch),
        **match_fields(SpecialtyChoice(), place),
        doctors=[doctor_item(d, ctx.repo) for d in doctors],
    )
    slots = slot_updates(SpecialtyChoice(), located) | {
        "specialty_ids": [],
        "specialty_origin": None,
        "matched_condition": None,
        "recommended": False,
    }
    return ActionOutcome(response, slots=slots, candidates=candidates_of(doctors))


_ALL = re.compile(
    r"\b(?:all|every|everyone|everybody|whole|full\s+list)\b"
    r"|(?:^|\s)[وبل]?(?:كل|جميع|الكل)(?=\s|$)|ليست\s+كامله|القائمه\s+كامله"
)


def wants_all(ctx: ActionContext) -> bool:
    """ "all the doctors (for all the diseases)", "كل المتاح": every specialty, unless this
    message names one ("all the cardiologists in Cairo")."""
    named = ctx.entities.specialty or ctx.entities.symptoms
    return not named and bool(_ALL.search(normalize_ar(ctx.message.lower())))


_FOLLOW_UP = re.compile(r"مفيش|ما فيش|مافيش|ما في|مافي|ليس|اليس|الا يوجد|\bno\b|\bisn|\bany\b")


def _asks_for_a_branch_city(ctx: ActionContext) -> bool:
    """ "No branch in Jeddah?" while a specialty is active: a follow-up about doctors there."""
    if not ctx.session.slots.specialty_ids:
        return False
    place = ctx.places.resolve(ctx.entities.location or ctx.places.mentioned(ctx.message))
    question = _FOLLOW_UP.search(normalize_ar(ctx.message.lower()))
    return place is not None and place.scope == "branch" and bool(question)


def _with_location(ctx: ActionContext) -> ActionContext:
    location = ctx.entities.location or ctx.places.mentioned(ctx.message)
    return dc_replace(ctx, entities=ctx.entities.model_copy(update={"location": location}))


def doctor_profile(ctx: ActionContext) -> ActionOutcome:
    if not ctx.entities.doctor:
        return ActionOutcome(clarify("ask_doctor", ctx.lang), guide=GuideRequest("ask_doctor"))
    m = ctx.resolver.resolve_doctor(
        ctx.entities.doctor, candidates=ctx.session.last_candidates or None
    )
    if m.kind == "ambiguous":
        return ActionOutcome(
            SelectDoctor(
                status="needs_selection", doctors=[doctor_item(d, ctx.repo) for d in m.items]
            ),
            candidates=candidates_of(m.items),
        )
    d = m.one
    if d is None:
        place = locate(ctx).place
        branch = place.branch if place else None
        pool = ctx.repo.list_doctors(branch_id=branch.id if branch else None)
        return ActionOutcome(
            DoctorProfile(
                status="not_found", available_doctors=[doctor_item(x, ctx.repo) for x in pool]
            )
        )
    s = ctx.repo.get_specialty(d.specialty_id)
    b = ctx.repo.get_branch(d.branch_id)
    response = DoctorProfile(
        doctor_id=d.id,
        doctor_name=d.name_en,
        doctor_name_ar=d.name_ar,
        title=d.title_en,
        title_ar=d.title_ar,
        specialty_id=d.specialty_id,
        specialty=s.name_en if s else None,
        specialty_ar=s.name_ar if s else None,
        branch_id=d.branch_id,
        branch=b.city_en if b else None,
        branch_ar=b.city_ar if b else None,
        hospital=b.name_en if b else None,
        hospital_ar=b.name_ar if b else None,
        years_experience=d.years_experience,
        languages=d.languages,
        working_days=d.working_days,
    )
    return ActionOutcome(response, slots=chosen_doctor_slots(d), candidates=candidates_of([d]))


def _branch_id(place: Place | None) -> str | None:
    return place.branch.id if place and place.branch else None
