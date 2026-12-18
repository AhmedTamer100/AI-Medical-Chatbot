"""Routing part: each message of data/eval/routing.jsonl through the turn's first steps.

pre-guard → red-flag rules → router (live LLM, or the expected labels with --offline) →
for actions, the real action code against SQLite. Medical answers are not generated here
(the conversations part does that), so one message costs one router request at most.
"""

import asyncio
import time
from pathlib import Path
from typing import Any

from app.core.dependencies import get_audit_log, get_chat_manager
from app.domain.responses import AnswerResponse, dump_response
from app.domain.routing import Entities, Route, RouterDecision, Urgency
from app.domain.session import Candidate, SessionState, Slots, Turn
from app.infrastructure.llm.chain import AllProvidersFailed
from app.services.chat_manager import ChatManager, TurnTrace
from app.services.language import detect, dialect_to_msa
from app.services.safety import pre_guard, red_flags
from app.services.validator import check_action_ids
from scripts.evaluation.common import (
    EVAL_DIR,
    append_jsonl,
    call_rows,
    latest_by_id,
    load_jsonl,
    quota_problem,
    remaining,
)


def expected_label(item: dict[str, Any]) -> str:
    return "emergency" if item["expected_urgency"] == "emergency" else item["expected_route"]


def build_session(item: dict[str, Any], session_id: str, manager: ChatManager) -> SessionState:
    ctx = item.get("context") or {}
    candidates = []
    for doctor_id in ctx.get("candidates", []):
        d = manager.repo.get_doctor(doctor_id)
        if d is not None:
            candidates.append(Candidate(doctor_id=d.id, name_en=d.name_en, name_ar=d.name_ar))
    return SessionState(
        session_id=session_id,
        language=item["lang"],
        recent_turns=[Turn(role=t["role"], content=t["content"]) for t in ctx.get("turns", [])],
        summary=ctx.get("summary", ""),
        slots=Slots(**ctx.get("slots", {})),
        last_candidates=candidates,
    )


def oracle_decision(item: dict[str, Any]) -> RouterDecision:
    """--offline: the expected labels stand in for the router (tests the code after it)."""
    return RouterDecision(
        route=Route(item["expected_route"]),
        action=item["expected_action"],
        entities=Entities(**(item.get("router_entities") or {})),
        uses_context=bool(item.get("context")),
        urgency=Urgency(item["expected_urgency"]),
        confidence=1.0,
    )


# Expected-entity keys that check a list in the response, in the order shown to the user.
LIST_FIELDS = {
    "doctor_ids": ("doctors", "doctor_id"),
    "nearest_ids": ("available_doctors", "doctor_id"),  # the primary at the nearest branches
    "alternative_ids": ("alternative_doctors", "doctor_id"),  # second specialty, labelled
    "first_contact_ids": ("first_contact_doctors", "doctor_id"),
    "specialty_ids": ("specialties", "specialty_id"),
}


def _list_field(data: dict[str, Any], key: str) -> list[str]:
    field, id_key = LIST_FIELDS[key]
    return [x[id_key] for x in data.get(field, [])]


def check_response(item: dict[str, Any], response: Any) -> tuple[bool, str]:
    status = item.get("expected_status")
    if status == "clarify":
        ok = isinstance(response, AnswerResponse)
        return ok, "" if ok else "expected a clarifying question"
    if isinstance(response, AnswerResponse):
        return False, f"got an answer: {response.answer[:80]}"
    data = dump_response(response)
    problems = []
    if data.get("status") != status:
        problems.append(f"status {data.get('status')} != {status}")
    for key, value in (item.get("expected_entities") or {}).items():
        got = _list_field(data, key) if key in LIST_FIELDS else data.get(key)
        if got != value:
            problems.append(f"{key} {got} != {value}")
    return not problems, "; ".join(problems)


async def run_item(item: dict[str, Any], manager: ChatManager, offline: bool) -> dict[str, Any]:
    session_id = f"eval-routing-{item['id']}-{int(time.time())}"
    session = build_session(item, session_id, manager)
    text = item["text"]
    lang = detect(text, fallback=session.language)
    row: dict[str, Any] = {"id": item["id"], "lang": item["lang"], "dialect": item["dialect"]}
    row["expected"] = expected_label(item)
    started = time.perf_counter()
    decision = None
    if pre_guard(text).blocked:
        row["path"], row["predicted"] = "blocked", "blocked"
    elif flag := red_flags(text):
        row["path"], row["predicted"] = f"red_flag:{flag.category}", "emergency"
    else:
        if offline:
            decision = oracle_decision(item)
        else:
            routed = await manager.router.route(text, dialect_to_msa(text), lang, session)
            decision = routed.decision
            row["escalated"] = len(routed.calls) > 1
        row["path"] = "router"
        row["decision"] = decision.model_dump(mode="json")
        emergency = decision.urgency == Urgency.EMERGENCY
        row["predicted"] = "emergency" if emergency else decision.route.value
    row["latency_ms"] = int((time.perf_counter() - started) * 1000)

    row["route_ok"] = row["predicted"] == row["expected"]
    if item["expected_action"]:
        got = decision.action.value if decision and decision.action else None
        row["action_ok"] = got == item["expected_action"]
        row["entities_ok"], row["entities_detail"] = False, "not routed to this action"
    if decision and row["predicted"] == "action" and decision.action:
        # The real action code, as ChatManager runs it: IDs come from SQLite, never the LLM.
        # Questions keep their template (word=False): no LLM call, so --offline stays offline.
        trace = TurnTrace(lang=lang)
        response = await manager._action(text, decision, lang, session, trace, word=False)
        row["response"] = dump_response(response)
        row["dropped_entities"] = trace.dropped_entities
        is_answer = isinstance(response, AnswerResponse)
        row["nonexistent_ids"] = [] if is_answer else check_action_ids(response, manager.repo)
        if row.get("action_ok"):
            row["entities_ok"], row["entities_detail"] = check_response(item, response)
    row["calls"] = [] if offline else call_rows(get_audit_log().read(session_id, limit=50))
    return row


async def run(path: Path, offline: bool, limit: int | None, pace: float, fresh: bool) -> int:
    """Run the items not yet saved in `path`; returns 0, or 2 when a quota stop happened."""
    manager = get_chat_manager()
    items = load_jsonl(EVAL_DIR / "routing.jsonl")
    done = set() if fresh else set(latest_by_id(load_jsonl(path)))
    if fresh and path.exists():
        path.unlink()
    todo = [i for i in items if i["id"] not in done][: limit or None]
    print(f"routing: {len(done)} done, running {len(todo)} of {len(items) - len(done)} left")
    for n, item in enumerate(todo, 1):
        try:
            row = await run_item(item, manager, offline)
        except AllProvidersFailed as exc:
            print(f"STOP at {item['id']}: every LLM provider failed: {'; '.join(exc.failures)}")
            return 2
        append_jsonl(path, row)
        mark = "✓" if row["route_ok"] and row.get("entities_ok", True) else "✗"
        left = remaining(row["calls"])
        print(f"  [{n}/{len(todo)}] {mark} {item['id']}: {row['predicted']} {left or ''}")
        problem = quota_problem(row["calls"])
        if problem:
            print(f"STOP: {problem}")
            return 2
        if row["calls"] and n < len(todo):
            await asyncio.sleep(pace)
    return 0
