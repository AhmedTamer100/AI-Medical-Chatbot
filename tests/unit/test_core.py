from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.dependencies import db_has_hospital_data, index_is_ready
from app.main import create_app

FAKE_KEY = "gsk_test_secret_value_123"


def _client(settings: Settings) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[db_has_hospital_data] = lambda: False
    app.dependency_overrides[index_is_ready] = lambda: False
    return TestClient(app)


def test_health_reports_booleans_only() -> None:
    settings = Settings(_env_file=None, GROQ_API_KEY=FAKE_KEY)
    resp = _client(settings).get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["providers"] == {
        "gemini": False,
        "groq": True,
        "elevenlabs": False,
        "openrouter": False,
    }
    assert FAKE_KEY not in resp.text


def test_settings_never_expose_keys() -> None:
    settings = Settings(_env_file=None, GROQ_API_KEY=FAKE_KEY)
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings.model_dump())


def test_unknown_route_uses_error_shape() -> None:
    resp = _client(Settings(_env_file=None)).get("/api/v1/does-not-exist")
    assert resp.status_code == 404
    assert resp.json() == {"error": {"code": "not_found", "message": "Not Found"}}


def test_network_is_blocked_in_tests() -> None:
    import socket

    import pytest

    with pytest.raises(RuntimeError, match="Network access in tests"):
        socket.create_connection(("1.1.1.1", 443), timeout=1)
