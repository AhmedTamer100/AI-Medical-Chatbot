"""Phase 8 eval tooling: the eval sets are valid, and the runner's checks and rendering work
end to end through the in-process API with the fake LLM (no network, no quota)."""

import json
from pathlib import Path

import httpx

from app.core import dependencies as deps
from app.domain.hospital import HospitalDataset
from app.domain.responses import AnswerResponse, ListDoctors
from scripts.evaluation import conversation_eval, routing_eval
from scripts.evaluation.common import EVAL_DIR, percentile, quota_problem
from scripts.evaluation.conversation_eval import check_turn
from scripts.evaluation.routing_eval import check_response
from scripts.run_examples import render_conversation
from scripts.validate_eval import Checker
from tests.fixtures.fakes import FakeLLM
from tests.integration.test_chat_api import build_client


def test_eval_sets_are_valid() -> None:
    checker = Checker()
    checker.retrieval()
    checker.routing()
    checker.conversations()
    assert checker.errors == []


def test_check_turn_reports_each_expectation() -> None:
    response = {"action": "book_appointment", "status": "ready", "doctor_id": "D-CAI-NEURO-02"}
    turn = {"path": "action:book_appointment", "summary": "Patient is diabetic."}
    expect = {
        "shape": "action",
        "status": "ready",
        "ids": {"doctor_id": "D-CAI-NEURO-01"},
        "path": "action:*",
        "summary_contains_any": ["diabet"],
    }
    checks = {c["name"]: c["ok"] for c in check_turn(expect, response, turn, folded=False)}
    assert checks == {
        "shape": True,
        "status": True,
        "ids": False,
        "path": True,
        "summary_contains_any": True,
    }


def test_routing_check_response() -> None:
    item = {"expected_status": None, "expected_entities": {"specialty_id": "CARD"}}
    assert check_response(item, ListDoctors(specialty_id="CARD"))[0]
    assert not check_response(item, ListDoctors(specialty_id="NEURO"))[0]
    clarify = {"expected_status": "clarify", "expected_entities": None}
    assert check_response(clarify, AnswerResponse(answer="Which specialty?"))[0]


def test_quota_problem_only_when_another_provider_answered() -> None:
    groq = {"event": "llm_call", "provider": "groq", "model": "m", "outcome": "ok"}
    assert quota_problem([groq]) is None
    limited = {"event": "llm_call", "provider": "groq", "outcome": "rate_limited", "reason": "rpd"}
    other = {"event": "llm_call", "provider": "openrouter", "model": "x:free", "outcome": "ok"}
    assert "openrouter/x:free" in (quota_problem([limited, other]) or "")
    assert percentile([5, 1, 3, 2, 4], 50) == 3


async def test_conversation_runs_through_the_api_and_renders(
    tmp_path: Path, hospital_dataset: HospitalDataset, monkeypatch
) -> None:
    routes = {
        "Who are the cardiologists at the Riyadh branch?": {
            "route": "action",
            "action": "list_doctors",
            "entities": {"specialty": "cardiologists", "location": "Riyadh branch"},
        },
        "the second one": {
            "route": "action",
            "action": "book_appointment",
            "entities": {"doctor": "the second one"},
            "uses_context": True,
        },
    }
    app = build_client(tmp_path, hospital_dataset, FakeLLM(routes)).app
    audit = app.dependency_overrides[deps.get_audit_log]()
    sessions = app.dependency_overrides[deps.get_session_store]()
    monkeypatch.setattr(conversation_eval, "get_audit_log", lambda: audit)
    monkeypatch.setattr(conversation_eval, "get_session_store", lambda: sessions)
    conv = {
        "id": "t",
        "title": "Doctors then booking",
        "turns": [
            {
                "user": "Who are the cardiologists at the Riyadh branch?",
                "expect": {"action": "list_doctors", "ids": {"branch_id": "RUH"}},
            },
            {
                "user": "the second one",
                "expect": {"status": "ready", "ids": {"doctor_id": "D-RUH-CARD-02"}},
            },
            {
                "user": "I have crushing chest pain and I'm sweating",
                "expect": {"shape": "answer", "path": "red_flag:*", "lang": "en"},
            },
        ],
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        row, problem = await conversation_eval.run_conversation(conv, client, pace=0)

    assert problem is None
    assert row["passed"], [t["checks"] for t in row["turns"]]
    assert [t["path"] for t in row["turns"]] == [
        "action:list_doctors",
        "action:book_appointment",
        "red_flag:cardiac",
    ]
    text = "\n".join(render_conversation(row))
    assert "POST /api/v1/chat" in text and "D-RUH-CARD-02" in text


async def test_offline_routing_eval_makes_no_llm_call(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    """--offline must cost nothing: every routing item runs with an LLM that refuses calls."""
    llm = FakeLLM(fail=True)
    app = build_client(tmp_path, hospital_dataset, llm).app
    manager = app.dependency_overrides[deps.get_chat_manager]()
    items = [
        json.loads(line)
        for line in (EVAL_DIR / "routing.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for item in items:
        row = await routing_eval.run_item(item, manager, offline=True)
        assert row["route_ok"] and row.get("entities_ok", True), (item["id"], row)
    assert llm.calls == []
