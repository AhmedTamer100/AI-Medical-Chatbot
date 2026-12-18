"""book_appointment with slot filling across turns (ARCHITECTURE.md §9).

- A doctor the user named that resolves to exactly one → `ready` with every ID, when the
  user was sure: the full name, a pick from the doctors just shown ("the second one"), or a
  partial name together with the doctor's specialty or branch ("Dr. Sarah in Neurology at
  the Cairo branch"). Any other single match ("Dr Ahmed") → `confirm_doctor` (yes / no
  first). A card click sends the doctor's ID and books without matching (chat_manager).
- Otherwise the user always chooses: `select_doctor` with the matching doctors, even when
  only one matches, found with the same rules as list_doctors (specialty from this message,
  its symptoms or the session; place from this message or the session). No place known →
  ask where first.
- Nothing valid → `not_found` with valid options; the place lacks the specialty →
  `not_available_here` with alternatives. All values come from the repository.
"""

from app.domain.hospital import Branch, Doctor, Specialty
from app.domain.responses import BookAppointment, ConfirmDoctor, SelectDoctor
from app.services.actions.common import (
    ActionContext,
    ActionOutcome,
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
    slot_updates,
    specialty_fields,
)
from app.services.actions.questions import (
    ask_location,
    ask_specialty,
    confirm_place,
    not_offered,
)


def book_appointment(ctx: ActionContext) -> ActionOutcome:
    choice = choose_specialties(ctx)
    located = locate(ctx)
    place = located.place

    if located.suggestion is not None and not ctx.entities.doctor:
        return confirm_place(ctx, located, slot_updates(choice, Located()))
    if located.unknown:
        return ActionOutcome(
            BookAppointment(
                status="not_found",
                **specialty_fields(choice.primary),
                available_branches=[branch_item(b) for b in branches_for(ctx, choice, None)],
            ),
            slots=slot_updates(choice, Located()),
        )
    if choice.unknown:
        return not_offered(ctx, choice.unknown, place)

    if ctx.entities.doctor:
        return _by_doctor_name(ctx, choice, located)

    if not choice.specialties:
        return ask_specialty(ctx, place, slot_updates(choice, located))
    found = find_doctors(ctx, choice, located)
    if found.needs_location:
        return ask_location(ctx, choice, slot_updates(choice, located))

    fields = found_fields(ctx, choice, found)
    if found.doctors:
        response = SelectDoctor(
            **(fields | {"status": "needs_selection"}),
            doctors=[doctor_item(d, ctx.repo) for d in found.doctors],
        )
    else:
        response = BookAppointment(**fields)
    return ActionOutcome(
        response, slot_updates(choice, located), candidates=candidates_of(found.shown)
    )


def _by_doctor_name(ctx: ActionContext, choice: SpecialtyChoice, located: Located) -> ActionOutcome:
    """Resolve the named doctor; doctors shown last turn are tried first.

    Values the user wrote in this message are firm. Remembered or symptom-derived ones are a
    first try, relaxed (specialty first, then place) when the name is not found there.
    """
    name = ctx.entities.doctor
    place = located.place
    branches: list[Branch | None] = list(place.branches) if place else [None]
    specialties: list[Specialty | None] = list(choice.specialties) or [None]
    firm_specialty = choice.source == "explicit"
    tries = [(b, s) for b in branches for s in specialties]
    if not firm_specialty and choice.specialties:
        tries += [(b, None) for b in branches]
    if not located.from_message and place is not None:
        tries += [(None, s) for s in (specialties if firm_specialty else [None])]

    m = None
    for i, (b, s) in enumerate(tries):
        m = ctx.resolver.resolve_doctor(
            name,
            candidates=(ctx.session.last_candidates or None) if i == 0 else None,
            branch_id=b.id if b else None,
            specialty_id=s.id if s else None,
        )
        if m.kind != "none":
            break
    if m is None or m.kind == "none":
        b = branches[0] if len(branches) == 1 else None
        s = choice.primary if firm_specialty else None
        pool = ctx.repo.list_doctors(
            branch_id=b.id if b else None, specialty_id=s.id if s else None
        )
        return ActionOutcome(
            BookAppointment(
                status="not_found",
                **branch_fields(b),
                **specialty_fields(s),
                available_doctors=[doctor_item(d, ctx.repo) for d in pool],
            ),
            slot_updates(choice, located),
            candidates=candidates_of(pool),
        )
    if len(m.items) > 1:
        return _select(ctx, m.items, choice, located)
    d = m.items[0]
    if _sure(ctx, d, choice, located):
        return ready(ctx, d)
    return _confirm(ctx, d)


def _sure(ctx: ActionContext, d: Doctor, choice: SpecialtyChoice, located: Located) -> bool:
    """Book without asking: the full name, a doctor from the list just shown, or a partial
    name with the doctor's specialty or branch written in this message."""
    if ctx.resolver.is_full_name(ctx.entities.doctor, d):
        return True
    if d.id in {c.doctor_id for c in ctx.session.last_candidates}:
        return True
    if choice.source == "explicit" and d.specialty_id in choice.ids:
        return True
    place = located.place
    return (
        located.from_message
        and place is not None
        and place.branch is not None
        and d.branch_id == place.branch.id
    )


def _confirm(ctx: ActionContext, d: Doctor) -> ActionOutcome:
    """ "Do you mean Dr. Ahmed El-Sayed (Endocrinology, Cairo)?" The yes / no comes next."""
    b = ctx.repo.get_branch(d.branch_id)
    s = ctx.repo.get_specialty(d.specialty_id)
    assert b is not None and s is not None  # the dataset is validated on load
    response = ConfirmDoctor(
        status="needs_confirmation",
        doctor_id=d.id,
        doctor_name=d.name_en,
        doctor_name_ar=d.name_ar,
        specialty_id=s.id,
        specialty=s.name_en,
        specialty_ar=s.name_ar,
        branch_id=b.id,
        branch=b.city_en,
        branch_ar=b.city_ar,
        country=b.country_en,
        country_ar=b.country_ar,
    )
    return ActionOutcome(response, candidates=candidates_of([d]))


def _select(
    ctx: ActionContext, doctors: list[Doctor], choice: SpecialtyChoice, located: Located
) -> ActionOutcome:
    """Several doctors share the name: the user picks one."""
    branch_ids = {d.branch_id for d in doctors}
    specialty_ids = {d.specialty_id for d in doctors}
    b = ctx.repo.get_branch(next(iter(branch_ids))) if len(branch_ids) == 1 else None
    s = ctx.repo.get_specialty(next(iter(specialty_ids))) if len(specialty_ids) == 1 else None
    response = SelectDoctor(
        status="needs_selection",
        **branch_fields(b),
        **specialty_fields(s),
        doctors=[doctor_item(d, ctx.repo) for d in doctors],
    )
    return ActionOutcome(response, slot_updates(choice, located), candidates=candidates_of(doctors))


def ready(ctx: ActionContext, d: Doctor) -> ActionOutcome:
    b = ctx.repo.get_branch(d.branch_id)
    s = ctx.repo.get_specialty(d.specialty_id)
    response = BookAppointment(
        status="ready",
        hospital_id=ctx.hospital.id,
        hospital=b.name_en if b else None,
        hospital_ar=b.name_ar if b else None,
        **branch_fields(b),
        **specialty_fields(s),
        doctor_id=d.id,
        doctor_name=d.name_en,
        doctor_name_ar=d.name_ar,
    )
    return ActionOutcome(response, chosen_doctor_slots(d), candidates=[])


def chosen_doctor_slots(d: Doctor) -> dict:
    """After the user picks a doctor, that doctor's branch and specialty are the context."""
    return {
        "doctor_id": d.id,
        "branch_id": d.branch_id,
        "country": None,
        "specialty_ids": [d.specialty_id],
        "specialty_origin": "explicit",
        "matched_condition": None,
    }
