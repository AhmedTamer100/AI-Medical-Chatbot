"""ActionType → handler. Plain Python dispatch: no LLM tool-calling loop."""

from collections.abc import Callable

from app.domain.routing import ActionType
from app.services.actions.appointments import cancel_appointment, list_appointments
from app.services.actions.booking import book_appointment
from app.services.actions.common import ActionContext, ActionOutcome
from app.services.actions.listings import (
    doctor_profile,
    list_branches,
    list_doctors,
    list_specializations,
    recommend_specialty,
)

HANDLERS: dict[ActionType, Callable[[ActionContext], ActionOutcome]] = {
    ActionType.BOOK_APPOINTMENT: book_appointment,
    ActionType.LIST_DOCTORS: list_doctors,
    ActionType.LIST_SPECIALIZATIONS: list_specializations,
    ActionType.LIST_BRANCHES: list_branches,
    ActionType.DOCTOR_PROFILE: doctor_profile,
    ActionType.RECOMMEND_SPECIALTY: recommend_specialty,
    ActionType.CANCEL_APPOINTMENT: cancel_appointment,
    ActionType.LIST_APPOINTMENTS: list_appointments,
}


def dispatch(action: ActionType, ctx: ActionContext) -> ActionOutcome:
    return HANDLERS[action](ctx)
