"""Conversations part: data/eval/conversations.yaml through the real HTTP API, in process.

Every turn is a real `POST /api/v1/chat` (audio turns first go through
`POST /api/v1/voice/transcribe`), with the live LLMs, retrieval and SQLite. The full transcript
(requests, JSON responses, path, retrieval, LLM calls, summary) is saved per conversation; the
report and docs/examples/ are both built from it, so the examples cost no extra requests.
"""

import asyncio
import glob
import json
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

from app.core.dependencies import get_audit_log, get_engine, get_session_store
from app.infrastructure.db.engine import init_db
from app.main import create_app
from app.services.language import detect, dialect_markers, is_msa
from scripts.evaluation.common import (
    EVAL_DIR,
    append_jsonl,
    call_rows,
    latest_by_id,
    load_jsonl,
    quota_problem,
    remaining,
)
from scripts.evaluation.routing_eval import LIST_FIELDS

AUDIO_TYPES = {
    ".m4a": "audio/mp4",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
}


def _matches(path: str, pattern: str) -> bool:
    return path.startswith(pattern[:-1]) if pattern.endswith("*") else path == pattern


def check_turn(
    expect: dict[str, Any], response: dict[str, Any], turn: dict[str, Any], folded: bool
) -> list[dict[str, Any]]:
    """One {name, ok, detail} per expectation."""
    answer = response.get("answer")
    medical = turn.get("medical") or {}
    used = medical.get("used_entry_ids") or []
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": "" if ok else str(detail)})

    for key, want in expect.items():
        if key == "shape":
            add(key, ("answer" if answer is not None else "action") == want, response)
        elif key in ("action", "status"):
            add(key, response.get(key) == want, response.get(key))
        elif key == "path":
            add(key, _matches(turn["path"], want), turn["path"])
        elif key == "paths":
            add(key, any(_matches(turn["path"], p) for p in want), turn["path"])
        elif key == "lang":
            add(key, answer is not None and detect(answer) == want, answer and detect(answer))
        elif key == "msa":
            add(key, answer is not None and is_msa(answer) == want, "dialect words in answer")
        elif key == "ids":
            wrong = {k: response.get(k) for k, v in want.items() if response.get(k) != v}
            add(key, not wrong, wrong)
        elif key == "json_contains":
            text = json.dumps(response, ensure_ascii=False)
            missing = [s for s in want if s not in text]
            add(key, not missing, missing)
        elif key == "answer_contains_any":
            low = (answer or "").lower()
            add(key, any(s.lower() in low for s in want), "none found")
        elif key == "answer_not_contains":
            low = (answer or "").lower()
            add(key, not any(s.lower() in low for s in want), "found")
        elif key == "used_entries_any":
            add(key, bool(set(want) & set(used)), used)
        elif key == "no_entries_used":
            add(key, (not used) == want, used)
        elif key == "specialty":
            add(key, medical.get("specialty_id") == want, medical.get("specialty_id"))
        elif key == "summary_contains_any":
            low = turn.get("summary", "").lower()
            add(key, any(s.lower() in low for s in want), turn.get("summary", "")[:120])
        elif key == "folded_by_now":
            add(key, folded == want, folded)
        elif key in LIST_FIELDS:
            field, id_key = LIST_FIELDS[key]
            got = [x[id_key] for x in response.get(field, [])]
            add(key, got == want, got)
        elif key == "no_specialties":
            shown = [
                d["specialty_id"]
                for f in (
                    "doctors",
                    "available_doctors",
                    "alternative_doctors",
                    "first_contact_doctors",
                )
                for d in response.get(f, [])
            ]
            add(key, not set(shown) & set(want), shown)
        elif key == "guide":  # an LLM-worded reply for this situation (not the template)
            guide = turn.get("guide") or {}
            got = (guide.get("situation"), guide.get("written"))
            add(key, got == (want, True), got)
        elif key == "word_count_max":
            words = len((answer or "").split())
            add(key, answer is not None and words <= want, words)
        elif key == "transcript_keeps_dialect":
            said = turn.get("transcribe", {}).get("body", {}).get("transcribed_text", "")
            add(key, bool(dialect_markers(said)) == want, said)
    return checks


class ApiSession:
    """One conversation against the in-process app."""

    def __init__(self, client: httpx.AsyncClient, session_id: str) -> None:
        self.client = client
        self.session_id = session_id

    async def transcribe(self, path: Path) -> dict[str, Any]:
        files = {"file": (path.name, path.read_bytes(), AUDIO_TYPES[path.suffix.lower()])}
        r = await self.client.post(
            "/api/v1/voice/transcribe", files=files, data={"session_id": self.session_id}
        )
        return {"status_code": r.status_code, "body": r.json()}

    async def chat(self, message: str) -> dict[str, Any]:
        body = {"session_id": self.session_id, "message": message}
        r = await self.client.post("/api/v1/chat", json=body)
        return {"status_code": r.status_code, "request": body, "body": r.json()}


async def run_conversation(
    conv: dict[str, Any], client: httpx.AsyncClient, pace: float
) -> tuple[dict[str, Any], str | None]:
    session_id = f"eval-{conv['id']}-{int(time.time())}"
    api, audit, store = ApiSession(client, session_id), get_audit_log(), get_session_store()
    turns: list[dict[str, Any]] = []
    folded = False
    for spec in conv["turns"]:
        seen = len(audit.read(session_id, limit=100_000))
        turn: dict[str, Any] = {}
        message = spec.get("user")
        if spec.get("audio"):
            found = [Path(f) for p in spec["audio"] for f in sorted(glob.glob(p))]
            path = found[0]
            turn["audio_file"] = path.as_posix()
            turn["transcribe"] = await api.transcribe(path)
            message = turn["transcribe"]["body"].get("transcribed_text", "")
        started = time.perf_counter()
        result = await api.chat(message)
        turn["wall_ms"] = int((time.perf_counter() - started) * 1000)
        rows = audit.read(session_id, limit=100_000)[seen:]
        chat_turn = next((r for r in reversed(rows) if r.get("event") == "chat_turn"), {})
        state = store.load(session_id)
        folded = folded or bool(chat_turn.get("summary_updated"))
        turn |= {
            "user": message,
            "request": result["request"],
            "status_code": result["status_code"],
            "response": result["body"],
            "path": chat_turn.get("path", ""),
            "decision": chat_turn.get("decision"),
            "medical": chat_turn.get("medical"),
            "dropped_entities": chat_turn.get("dropped_entities"),
            "guide": chat_turn.get("guide"),
            "summary_updated": bool(chat_turn.get("summary_updated")),
            "summary": state.summary if state else "",
            "latency_ms": chat_turn.get("latency_ms"),
            "calls": call_rows(rows),
        }
        turn["checks"] = check_turn(spec.get("expect", {}), result["body"], turn, folded)
        turn["passed"] = all(c["ok"] for c in turn["checks"])
        turns.append(turn)
        mark = "✓" if turn["passed"] else "✗"
        left = remaining(turn["calls"])
        print(f"    {mark} {turn['path'] or turn['status_code']}: {message[:60]} {left or ''}")
        problem = quota_problem(turn["calls"])
        if turn["path"] == "service_busy":
            problem = "every LLM provider failed (service_busy); see logs/audit.jsonl"
        if problem:
            return {"id": conv["id"], "turns": turns}, problem
        if any(c["event"] == "llm_call" for c in turn["calls"]):
            await asyncio.sleep(pace)
    result_row = {
        "id": conv["id"],
        "title": conv["title"],
        "example": conv.get("example"),
        "session_id": session_id,
        "turns": turns,
        "passed": all(t["passed"] for t in turns),
    }
    return result_row, None


def _missing_audio(conv: dict[str, Any]) -> list[str] | None:
    for spec in conv["turns"]:
        if spec.get("audio") and not any(glob.glob(p) for p in spec["audio"]):
            return spec["audio"]
    return None


async def run(path: Path, limit: int | None, pace: float, fresh: bool, only: list[str]) -> int:
    convs = yaml.safe_load((EVAL_DIR / "conversations.yaml").read_text(encoding="utf-8"))
    convs = [c for c in convs["conversations"] if not only or c["id"] in only]
    done = set() if fresh else set(latest_by_id(load_jsonl(path)))
    todo = [c for c in convs if c["id"] not in done][: limit or None]
    print(f"conversations: {len(done)} done, running {len(todo)}")
    init_db(get_engine())
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://eval", timeout=120) as c:
        for conv in todo:
            print(f"  {conv['id']}")
            if missing := _missing_audio(conv):
                print(f"    skipped: no audio file matches {missing}")
                continue
            row, problem = await run_conversation(conv, c, pace)
            if problem:
                print(f"STOP: {problem} (this conversation is not saved; re-run resumes it)")
                return 2
            append_jsonl(path, row)
    return 0
