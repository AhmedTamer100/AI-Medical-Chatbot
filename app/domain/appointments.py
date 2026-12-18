"""An appointment request saved when a booking is ready (ARCHITECTURE.md §9.4)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

AppointmentStatus = Literal["booked", "cancelled"]


class Appointment(BaseModel):
    id: int
    session_id: str
    doctor_id: str
    branch_id: str
    specialty_id: str
    status: AppointmentStatus
    created_at: datetime
