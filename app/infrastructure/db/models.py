"""SQLAlchemy 2.0 ORM models.

Hospital tables are rebuilt from `data/hospital/hospital_group.json` by `scripts/build_db.py`;
session tables (`sessions`, `messages`) are kept across rebuilds.
"""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


# --- hospital data ---


class HospitalRow(Base):
    __tablename__ = "hospitals"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    name_en: Mapped[str] = mapped_column(String(200))
    name_ar: Mapped[str] = mapped_column(String(200))


class BranchRow(Base):
    __tablename__ = "branches"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    hospital_id: Mapped[str] = mapped_column(ForeignKey("hospitals.id"))
    sort_order: Mapped[int] = mapped_column(Integer)
    name_en: Mapped[str] = mapped_column(String(200))
    name_ar: Mapped[str] = mapped_column(String(200))
    city_en: Mapped[str] = mapped_column(String(100))
    city_ar: Mapped[str] = mapped_column(String(100))
    country_en: Mapped[str] = mapped_column(String(100))
    country_ar: Mapped[str] = mapped_column(String(100))
    address_en: Mapped[str] = mapped_column(String(300))
    address_ar: Mapped[str] = mapped_column(String(300))
    phone: Mapped[str] = mapped_column(String(40))
    emergency_number: Mapped[str] = mapped_column(String(10))
    working_hours_en: Mapped[str] = mapped_column(String(200))
    working_hours_ar: Mapped[str] = mapped_column(String(200))


class SpecialtyRow(Base):
    __tablename__ = "specialties"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    sort_order: Mapped[int] = mapped_column(Integer)
    name_en: Mapped[str] = mapped_column(String(100))
    name_ar: Mapped[str] = mapped_column(String(100))
    aliases_en: Mapped[list[str]] = mapped_column(JSON, default=list)
    aliases_ar: Mapped[list[str]] = mapped_column(JSON, default=list)


class BranchSpecialtyRow(Base):
    __tablename__ = "branch_specialties"

    branch_id: Mapped[str] = mapped_column(ForeignKey("branches.id"), primary_key=True)
    specialty_id: Mapped[str] = mapped_column(ForeignKey("specialties.id"), primary_key=True)


class DoctorRow(Base):
    __tablename__ = "doctors"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name_en: Mapped[str] = mapped_column(String(200))
    name_ar: Mapped[str] = mapped_column(String(200))
    gender: Mapped[str] = mapped_column(String(10))
    title_en: Mapped[str] = mapped_column(String(100))
    title_ar: Mapped[str] = mapped_column(String(100))
    specialty_id: Mapped[str] = mapped_column(ForeignKey("specialties.id"))
    branch_id: Mapped[str] = mapped_column(ForeignKey("branches.id"))
    years_experience: Mapped[int] = mapped_column(Integer)
    languages: Mapped[list[str]] = mapped_column(JSON, default=list)
    working_days: Mapped[list[str]] = mapped_column(JSON, default=list)


class AppointmentRow(Base):
    """A booking the assistant made ready (status booked → cancelled). No time slot yet:
    `scheduled_at` is reserved for the hospital-management project. Reloading the hospital
    dataset clears it, since it references the doctors."""

    __tablename__ = "appointments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doctor_id: Mapped[str] = mapped_column(ForeignKey("doctors.id"))
    branch_id: Mapped[str] = mapped_column(ForeignKey("branches.id"))
    specialty_id: Mapped[str] = mapped_column(ForeignKey("specialties.id"))
    session_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    scheduled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="booked")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


HOSPITAL_TABLES = [
    HospitalRow.__table__,
    BranchRow.__table__,
    SpecialtyRow.__table__,
    BranchSpecialtyRow.__table__,
    DoctorRow.__table__,
    AppointmentRow.__table__,
]


# --- conversation memory ---


class SessionRow(Base):
    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    state: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    messages: Mapped[list["MessageRow"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )


class MessageRow(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("sessions.session_id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    meta: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    session: Mapped[SessionRow] = relationship(back_populates="messages")
