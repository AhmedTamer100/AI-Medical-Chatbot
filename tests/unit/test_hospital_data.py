"""Phase 1 checks: the generated dataset loads into SQLite and keeps its guarantees."""

from pathlib import Path

import pytest

from app.domain.hospital import HospitalDataset
from app.domain.session import SessionState, Slots
from app.infrastructure.db.engine import init_db, make_engine, make_session_factory
from app.infrastructure.db.repositories import (
    HospitalRepository,
    SessionRepository,
    load_hospital_dataset,
)

DATASET_PATH = Path("data/hospital/hospital_group.json")


@pytest.fixture(scope="module")
def dataset() -> HospitalDataset:
    return HospitalDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def db(tmp_path: Path, dataset: HospitalDataset):
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    init_db(engine)
    load_hospital_dataset(engine, dataset)
    sf = make_session_factory(engine)
    return engine, HospitalRepository(sf), SessionRepository(sf)


def _names(doctors) -> set[str]:
    return {d.name_en for d in doctors}


def test_hospital_identity(db) -> None:
    _, repo, _ = db
    h = repo.get_hospital()
    assert (h.id, h.name_en, h.name_ar) == ("DMS", "DMS Medical Group", "مجموعة دي ام اس")
    cairo = repo.get_branch("CAI")
    assert cairo and cairo.name_en == "DMS Medical Group - Cairo Branch"
    assert cairo.name_ar == "مجموعة دي ام اس - فرع القاهرة"


def test_branches_and_emergency_numbers(db) -> None:
    _, repo, _ = db
    numbers = {b.id: b.emergency_number for b in repo.list_branches()}
    assert numbers == {
        "CAI": "123", "ALX": "123", "GIZ": "123", "RUH": "997", "JED": "997", "DXB": "998",
    }  # fmt: skip


def test_alexandria_has_exactly_four_specialties(db) -> None:
    _, repo, _ = db
    names = [s.name_en for s in repo.list_specialties("ALX")]
    assert names == ["Cardiology", "Neurology", "Orthopedics", "Dermatology"]


def test_fixed_doctors(db) -> None:
    _, repo, _ = db
    assert _names(repo.list_doctors("RUH", "CARD")) == {
        "Dr. Khalid Al-Mansouri",
        "Dr. Layla Nasser",
    }
    assert _names(repo.list_doctors("CAI", "NEURO")) == {"Dr. Sarah Hassan", "Dr. Omar Fathy"}
    sarah = repo.get_doctor("D-CAI-NEURO-01")
    assert sarah and sarah.name_en == "Dr. Sarah Hassan" and sarah.name_ar == "د. سارة حسن"
    sarahs_in_cairo = {
        d.name_en for d in repo.list_doctors("CAI") if d.name_en.startswith("Dr. Sarah")
    }
    assert sarahs_in_cairo == {"Dr. Sarah Hassan", "Dr. Sarah Mahmoud"}


def test_first_names_are_unique_except_the_two_sarahs(dataset: HospitalDataset) -> None:
    firsts = [d.name_en.split()[1] for d in dataset.doctors]
    assert firsts.count("Sarah") == 2
    others = [f for f in firsts if f != "Sarah"]
    assert len(others) == len(set(others))


def test_every_doctor_specialty_is_offered_at_branch(db, dataset: HospitalDataset) -> None:
    _, repo, _ = db
    for d in dataset.doctors:
        assert repo.branch_offers(d.branch_id, d.specialty_id), d.id


def test_every_branch_specialty_pair_has_a_doctor(db, dataset: HospitalDataset) -> None:
    _, repo, _ = db
    for branch_id, specialty_ids in dataset.branch_specialties.items():
        for sid in specialty_ids:
            assert repo.list_doctors(branch_id, sid), f"{branch_id}/{sid}"


def test_ids_are_unique(dataset: HospitalDataset) -> None:
    for items in (dataset.branches, dataset.specialties, dataset.doctors):
        ids = [x.id for x in items]
        assert len(ids) == len(set(ids))
    assert len({d.name_en for d in dataset.doctors}) == len(dataset.doctors)


def test_doctor_count_in_range(dataset: HospitalDataset) -> None:
    assert 55 <= len(dataset.doctors) <= 65


def test_session_roundtrip_and_delete(db) -> None:
    _, _, sessions = db
    state = SessionState(session_id="s1", language="ar", slots=Slots(branch_id="CAI"))
    sessions.save(state)
    sessions.append_message("s1", "user", "مرحبا")
    loaded = sessions.load("s1")
    assert loaded and loaded.language == "ar" and loaded.slots.branch_id == "CAI"
    assert sessions.delete("s1") is True
    assert sessions.load("s1") is None
    assert sessions.delete("s1") is False


def test_rebuild_keeps_sessions(db, dataset: HospitalDataset) -> None:
    engine, repo, sessions = db
    sessions.save(SessionState(session_id="keep-me"))
    load_hospital_dataset(engine, dataset)
    assert sessions.load("keep-me") is not None
    assert len(repo.list_doctors()) == len(dataset.doctors)
