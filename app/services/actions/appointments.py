"""cancel_appointment and list_appointments over the bookings of this session (§9.4).

A booking is saved when a `book_appointment` reply is `ready`. Cancelling always asks first:
one booking (the one whose doctor the user named, or the only one) → `needs_confirmation`,
and the next "yes" cancels it (chat_manager); several and unclear → `needs_selection`.
No booking → the conversation agent says so and offers to help book.
"""

from app.domain.appointments import Appointment
from app.domain.responses import (
    AnswerResponse,
    AppointmentItem,
    CancelAppointment,
    ListAppointments,
)
from app.domain.session import Candidate
from app.services.actions.common import ActionContext, ActionOutcome, GuideRequest
from app.services.templates import render


def appointment_item(a: Appointment, ctx: ActionContext) -> AppointmentItem:
    d = ctx.repo.get_doctor(a.doctor_id)
    s = ctx.repo.get_specialty(a.specialty_id)
    b = ctx.repo.get_branch(a.branch_id)
    assert d is not None and s is not None and b is not None
    return AppointmentItem(
        appointment_id=a.id,
        status=a.status,
        doctor_id=d.id,
        doctor_name=d.name_en,
        doctor_name_ar=d.name_ar,
        specialty_id=s.id,
        specialty=s.name_en,
        specialty_ar=s.name_ar,
        branch_id=b.id,
        branch=b.city_en,
        branch_ar=b.city_ar,
        created_at=a.created_at.isoformat(),
    )


def _bookings(ctx: ActionContext) -> list[Appointment]:
    if ctx.appointments is None:
        return []
    return ctx.appointments.for_session(ctx.session.session_id, "booked")


def no_booking(
    ctx: ActionContext, asked_doctor: str | None = None, booked: list[Appointment] | None = None
) -> ActionOutcome:
    """No booking (with the named doctor) to cancel or show; `booked`: the ones there are."""
    ar = ctx.lang == "ar"
    current = [
        (d.name_ar if ar else d.name_en)
        for a in booked or []
        if (d := ctx.repo.get_doctor(a.doctor_id))
    ]
    response = AnswerResponse(answer=render("no_booking", ctx.lang))
    facts = {"user_named_doctor": asked_doctor, "current_bookings_with": current}
    return ActionOutcome(response, guide=GuideRequest("no_booking", facts))


def cancel_appointment(ctx: ActionContext) -> ActionOutcome:
    booked = _bookings(ctx)
    if not booked:
        return no_booking(ctx, ctx.entities.doctor)
    chosen = booked
    if ctx.entities.doctor:
        shown = [Candidate(doctor_id=a.doctor_id, name_en="", name_ar="") for a in booked]
        m = ctx.resolver.resolve_doctor(ctx.entities.doctor, candidates=shown)
        ids = {d.id for d in m.items}
        chosen = [a for a in booked if a.doctor_id in ids]
        if not chosen:  # no booking with that doctor: say so, name the ones there are
            return no_booking(ctx, ctx.entities.doctor, booked)
    if len(chosen) == 1:
        return confirm_cancel(ctx, chosen[0])
    return ActionOutcome(
        CancelAppointment(
            status="needs_selection", appointments=[appointment_item(a, ctx) for a in chosen]
        )
    )


def confirm_cancel(ctx: ActionContext, a: Appointment) -> ActionOutcome:
    """ "Cancel your booking with Dr. X?" The yes / no comes next."""
    item = appointment_item(a, ctx)
    return ActionOutcome(CancelAppointment(status="needs_confirmation", appointment=item))


def cancelled(ctx: ActionContext, a: Appointment) -> ActionOutcome:
    return ActionOutcome(
        CancelAppointment(status="cancelled", appointment=appointment_item(a, ctx))
    )


def list_appointments(ctx: ActionContext) -> ActionOutcome:
    booked = _bookings(ctx)
    if not booked:
        return no_booking(ctx)
    return ActionOutcome(ListAppointments(appointments=[appointment_item(a, ctx) for a in booked]))
