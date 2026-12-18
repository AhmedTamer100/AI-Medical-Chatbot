"""SQLAlchemy implementations of the repository interfaces in `base.py`."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.domain.appointments import Appointment, AppointmentStatus
from app.domain.hospital import Branch, Doctor, Hospital, HospitalDataset, Specialty
from app.domain.session import SessionState
from app.infrastructure.db.models import (
    HOSPITAL_TABLES,
    AppointmentRow,
    BranchRow,
    BranchSpecialtyRow,
    DoctorRow,
    HospitalRow,
    MessageRow,
    SessionRow,
    SpecialtyRow,
)


def _branch(row: BranchRow) -> Branch:
    return Branch.model_validate(row, from_attributes=True)


def _specialty(row: SpecialtyRow) -> Specialty:
    return Specialty.model_validate(row, from_attributes=True)


def _doctor(row: DoctorRow) -> Doctor:
    return Doctor.model_validate(row, from_attributes=True)


class HospitalRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def get_hospital(self) -> Hospital:
        with self._sf() as s:
            row = s.scalars(select(HospitalRow)).one()
            return Hospital.model_validate(row, from_attributes=True)

    def list_branches(self) -> list[Branch]:
        with self._sf() as s:
            return [_branch(r) for r in s.scalars(select(BranchRow).order_by(BranchRow.sort_order))]

    def get_branch(self, branch_id: str) -> Branch | None:
        with self._sf() as s:
            row = s.get(BranchRow, branch_id)
            return _branch(row) if row else None

    def list_specialties(self, branch_id: str | None = None) -> list[Specialty]:
        stmt = select(SpecialtyRow).order_by(SpecialtyRow.sort_order)
        if branch_id is not None:
            stmt = stmt.join(
                BranchSpecialtyRow, BranchSpecialtyRow.specialty_id == SpecialtyRow.id
            ).where(BranchSpecialtyRow.branch_id == branch_id)
        with self._sf() as s:
            return [_specialty(r) for r in s.scalars(stmt)]

    def get_specialty(self, specialty_id: str) -> Specialty | None:
        with self._sf() as s:
            row = s.get(SpecialtyRow, specialty_id)
            return _specialty(row) if row else None

    def list_doctors(
        self, branch_id: str | None = None, specialty_id: str | None = None
    ) -> list[Doctor]:
        stmt = select(DoctorRow).order_by(DoctorRow.id)
        if branch_id is not None:
            stmt = stmt.where(DoctorRow.branch_id == branch_id)
        if specialty_id is not None:
            stmt = stmt.where(DoctorRow.specialty_id == specialty_id)
        with self._sf() as s:
            return [_doctor(r) for r in s.scalars(stmt)]

    def get_doctor(self, doctor_id: str) -> Doctor | None:
        with self._sf() as s:
            row = s.get(DoctorRow, doctor_id)
            return _doctor(row) if row else None

    def branch_offers(self, branch_id: str, specialty_id: str) -> bool:
        with self._sf() as s:
            return s.get(BranchSpecialtyRow, (branch_id, specialty_id)) is not None


class SessionRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def load(self, session_id: str) -> SessionState | None:
        with self._sf() as s:
            row = s.get(SessionRow, session_id)
            return SessionState.model_validate(row.state) if row else None

    def save(self, state: SessionState) -> None:
        state.updated_at = datetime.now(UTC)
        data = state.model_dump(mode="json")
        with self._sf.begin() as s:
            row = s.get(SessionRow, state.session_id)
            if row is None:
                s.add(SessionRow(session_id=state.session_id, state=data))
            else:
                row.state = data
                row.updated_at = state.updated_at

    def append_message(
        self, session_id: str, role: str, content: str, meta: dict[str, Any] | None = None
    ) -> None:
        with self._sf.begin() as s:
            if s.get(SessionRow, session_id) is None:
                s.add(
                    SessionRow(
                        session_id=session_id,
                        state=SessionState(session_id=session_id).model_dump(mode="json"),
                    )
                )
                s.flush()
            s.add(MessageRow(session_id=session_id, role=role, content=content, meta=meta))

    def delete(self, session_id: str) -> bool:
        with self._sf.begin() as s:
            s.execute(delete(MessageRow).where(MessageRow.session_id == session_id))
            result = s.execute(delete(SessionRow).where(SessionRow.session_id == session_id))
            return bool(result.rowcount)


def _appointment(row: AppointmentRow) -> Appointment:
    created = row.created_at if row.created_at.tzinfo else row.created_at.replace(tzinfo=UTC)
    return Appointment(
        id=row.id,
        session_id=row.session_id or "",
        doctor_id=row.doctor_id,
        branch_id=row.branch_id,
        specialty_id=row.specialty_id,
        status="cancelled" if row.status == "cancelled" else "booked",
        created_at=created,
    )


class AppointmentRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def add(
        self, session_id: str, doctor_id: str, branch_id: str, specialty_id: str
    ) -> Appointment:
        with self._sf.begin() as s:
            row = AppointmentRow(
                session_id=session_id,
                doctor_id=doctor_id,
                branch_id=branch_id,
                specialty_id=specialty_id,
                status="booked",
                created_at=datetime.now(UTC),
            )
            s.add(row)
            s.flush()
            return _appointment(row)

    def get(self, appointment_id: int) -> Appointment | None:
        with self._sf() as s:
            row = s.get(AppointmentRow, appointment_id)
            return _appointment(row) if row else None

    def for_session(
        self, session_id: str, status: AppointmentStatus | None = None
    ) -> list[Appointment]:
        query = select(AppointmentRow).where(AppointmentRow.session_id == session_id)
        if status:
            query = query.where(AppointmentRow.status == status)
        with self._sf() as s:
            return [_appointment(r) for r in s.scalars(query.order_by(AppointmentRow.id))]

    def set_status(self, appointment_id: int, status: AppointmentStatus) -> Appointment | None:
        with self._sf.begin() as s:
            row = s.get(AppointmentRow, appointment_id)
            if row is None:
                return None
            row.status = status
            s.flush()
            return _appointment(row)


def load_hospital_dataset(engine: Engine, dataset: HospitalDataset) -> None:
    """Drop and recreate the hospital tables, then insert the dataset. Sessions are kept."""
    for table in reversed(HOSPITAL_TABLES):
        table.drop(engine, checkfirst=True)
    for table in HOSPITAL_TABLES:
        table.create(engine)

    h = dataset.hospital
    with Session(engine) as s, s.begin():
        s.add(HospitalRow(id=h.id, name_en=h.name_en, name_ar=h.name_ar))
        s.flush()
        for i, b in enumerate(dataset.branches):
            s.add(BranchRow(hospital_id=h.id, sort_order=i, **b.model_dump()))
        for i, sp in enumerate(dataset.specialties):
            s.add(SpecialtyRow(sort_order=i, **sp.model_dump()))
        s.flush()
        for branch_id, specialty_ids in dataset.branch_specialties.items():
            for sid in specialty_ids:
                s.add(BranchSpecialtyRow(branch_id=branch_id, specialty_id=sid))
        s.flush()
        for d in dataset.doctors:
            s.add(DoctorRow(**d.model_dump()))
