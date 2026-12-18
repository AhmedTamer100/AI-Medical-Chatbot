"""The response contract: exactly one of two shapes, serialized like the brief's samples."""

import pytest
from pydantic import TypeAdapter, ValidationError

from app.domain.responses import (
    ActionResponse,
    AnswerResponse,
    ChatResponse,
    DoctorItem,
    ListDoctors,
    ListSpecializations,
    dump_response,
)

chat_adapter = TypeAdapter(ChatResponse)
action_adapter = TypeAdapter(ActionResponse)


def test_answer_shape() -> None:
    assert dump_response(AnswerResponse(answer="hi")) == {"answer": "hi"}


def test_list_specializations_matches_brief_sample_fields() -> None:
    resp = ListSpecializations(
        branch="Alexandria",
        specializations=["Cardiology", "Neurology", "Orthopedics", "Dermatology"],
    )
    assert dump_response(resp) == {
        "action": "list_specializations",
        "branch": "Alexandria",
        "specializations": ["Cardiology", "Neurology", "Orthopedics", "Dermatology"],
        "specializations_ar": [],
        "specialization_ids": [],
    }


def test_unset_optional_fields_are_dropped() -> None:
    resp = ListDoctors(
        specialty="Cardiology",
        branch="Riyadh",
        doctors=[DoctorItem(doctor_id="D-1", name="Dr. X", name_ar="د. س", specialty="Cardiology")],
    )
    out = dump_response(resp)
    assert "status" not in out and "available_branches" not in out
    assert out["doctors"][0] == {
        "doctor_id": "D-1",
        "name": "Dr. X",
        "name_ar": "د. س",
        "specialty": "Cardiology",
    }


def test_action_discriminator_picks_model() -> None:
    parsed = action_adapter.validate_python({"action": "list_doctors", "doctors": []})
    assert isinstance(parsed, ListDoctors)


def test_mixed_answer_and_action_is_rejected() -> None:
    with pytest.raises(ValidationError):
        chat_adapter.validate_python({"answer": "text", "action": "list_doctors", "doctors": []})


def test_unknown_action_is_rejected() -> None:
    with pytest.raises(ValidationError):
        action_adapter.validate_python({"action": "launch_rocket"})
