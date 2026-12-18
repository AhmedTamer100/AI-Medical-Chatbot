"""Shared fixtures. Tests never touch the network or the real data/dms.db."""

import ipaddress
import socket
from pathlib import Path

import pytest

from app.domain.hospital import HospitalDataset
from app.infrastructure.db.engine import init_db, make_engine, make_session_factory
from app.infrastructure.db.repositories import HospitalRepository, load_hospital_dataset

DATASET_PATH = Path("data/hospital/hospital_group.json")


@pytest.fixture(scope="session")
def hospital_dataset() -> HospitalDataset:
    return HospitalDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def hospital_repo(tmp_path_factory, hospital_dataset: HospitalDataset) -> HospitalRepository:
    engine = make_engine(f"sqlite:///{tmp_path_factory.mktemp('db') / 'hospital.db'}")
    init_db(engine)
    load_hospital_dataset(engine, hospital_dataset)
    return HospitalRepository(make_session_factory(engine))


_real_connect = socket.socket.connect


def _guarded_connect(self: socket.socket, address) -> None:  # noqa: ANN001
    host = address[0] if isinstance(address, tuple) else address
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host in ("localhost",) or not isinstance(host, str)
    if not local:
        raise RuntimeError(f"Network access in tests is not allowed: {address!r}")
    return _real_connect(self, address)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that opens a non-local connection (the fake LLM and mocks only)."""
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
