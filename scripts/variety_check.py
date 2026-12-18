"""Variety check: the same conversation in fresh sessions → different wording, same facts.

Each case runs RUNS times, each time in a new session, through the real chat pipeline (live
LLM calls). For every turn the replies are compared: identical text, word overlap
(rapidfuzz token_sort_ratio, 100 = same words), and whether the opening (first 4 words)
repeats. "Same facts" means the same route and specialty, and for medical answers the same
knowledge-base entries; for action replies, the same response JSON.

  uv run python scripts/variety_check.py --plan     # requests needed, no calls
  uv run python scripts/variety_check.py            # resumable: finished runs are kept
  uv run python scripts/variety_check.py --fresh    # start over

Results: logs/variety_check.jsonl (raw) and docs/notes/variety_check.md (report).
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rapidfuzz import fuzz  # noqa: E402

from app.core.dependencies import get_audit_log, get_chat_manager, get_engine  # noqa: E402
from app.domain.responses import dump_response  # noqa: E402
from app.infrastructure.db.engine import init_db  # noqa: E402
from scripts.evaluation.common import (  # noqa: E402
    append_jsonl,
    call_rows,
    load_jsonl,
    quota_problem,
    remaining,
)

RUNS = 2
RAW = Path("logs/variety_check.jsonl")
REPORT = Path("docs/notes/variety_check.md")
CASES: dict[str, list[str]] = {
    # The user's first two turns: a medical answer, then "which doctor?" in words.
    "ar_cough_then_which_doctor": [
        "عندي كحة شديدة اوي و مش عارف اروح لدكتور ايه",
        "طيب تنصحني اروخ لدكتور ايه",
    ],
    "en_sore_throat": [
        "I've had a sore throat and a mild fever since yesterday, what should I do?"
    ],
    # A booking with no place: the "where are you?" question is written by the LLM.
    "ar_book_cardiology_no_place": ["عايز احجز مع دكتور قلب"],
}
# 20b: one router call per turn, one writer call per guide/chat turn. 120b: medical answers.
PLAN = {"openai/gpt-oss-20b": 3 + 1 + 2, "openai/gpt-oss-120b": 1 + 1}  # per run of all cases


def facts_of(response: dict[str, Any], turn: dict[str, Any]) -> dict[str, Any]:
    """What must not change between runs."""
    medical = turn.get("medical") or {}
    if "answer" in response:
        return {
            "path": turn.get("path"),
            "specialty_id": medical.get("specialty_id"),
            "used_entry_ids": medical.get("used_entry_ids"),
            "guide": (turn.get("guide") or {}).get("situation"),
        }
    return {"path": turn.get("path"), "response": response}


async def run_case(case: str, messages: list[str], run: int) -> dict[str, Any]:
    manager, audit = get_chat_manager(), get_audit_log()
    session_id = f"variety-{case}-{run}-{int(time.time())}"
    turns = []
    for message in messages:
        seen = len(audit.read(session_id, limit=10_000))
        response = dump_response(await manager.run(session_id, message))
        rows = audit.read(session_id, limit=10_000)[seen:]
        chat_turn = next((r for r in reversed(rows) if r.get("event") == "chat_turn"), {})
        calls = call_rows(rows)
        turns.append(
            {
                "user": message,
                "response": response,
                "path": chat_turn.get("path"),
                "medical": chat_turn.get("medical"),
                "guide": chat_turn.get("guide"),
                "calls": calls,
            }
        )
        if problem := quota_problem(calls) or (
            "every LLM provider failed" if chat_turn.get("path") == "service_busy" else None
        ):
            return {"case": case, "run": run, "turns": turns, "stopped": problem}
        print(f"  {case} #{run}: {chat_turn.get('path')} {remaining(calls) or ''}")
    return {"case": case, "run": run, "turns": turns}


def text_of(response: dict[str, Any]) -> str:
    return response.get("answer") or json.dumps(response, ensure_ascii=False, sort_keys=True)


def opening(text: str, n: int = 4) -> str:
    return " ".join(text.split()[:n])


def compare(case: str, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for i, first in enumerate(runs[0]["turns"]):
        others = [r["turns"][i] for r in runs[1:] if len(r["turns"]) > i]
        texts = [text_of(t["response"]) for t in [first, *others]]
        facts = [facts_of(t["response"], t) for t in [first, *others]]
        written = "answer" in first["response"]
        rows.append(
            {
                "case": case,
                "turn": i + 1,
                "user": first["user"],
                "texts": texts,
                "written": written,
                "identical": len(set(texts)) == 1,
                "similarity": min(fuzz.token_sort_ratio(texts[0], t) for t in texts[1:]),
                "same_opening": len({opening(t) for t in texts}) == 1,
                "same_facts": all(f == facts[0] for f in facts[1:]),
                "facts": facts[0],
            }
        )
    return rows


def write_report(rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Variety check",
        "",
        "Generated by `scripts/variety_check.py`: each conversation was run twice in fresh",
        "sessions with the live models. Written replies should differ in wording (not",
        "identical, different opening) while the facts stay the same (route, specialty,",
        "knowledge-base entries; action JSON identical).",
        "",
        "| Case | Turn | Kind | Identical | Same opening | Word overlap | Same facts |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        kind = "written reply" if r["written"] else "action JSON"
        yes = lambda b: "yes" if b else "no"  # noqa: E731
        lines.append(
            f"| {r['case']} | {r['turn']} | {kind} | {yes(r['identical'])} | "
            f"{yes(r['same_opening'])} | {r['similarity']:.0f} | {yes(r['same_facts'])} |"
        )
    lines += ["", "## Replies", ""]
    for r in rows:
        if not r["written"]:
            continue
        lines += [f"### {r['case']}, turn {r['turn']}: {r['user']}", ""]
        lines += [f"Facts: `{json.dumps(r['facts'], ensure_ascii=False)}`", ""]
        for n, text in enumerate(r["texts"], 1):
            quoted = "\n".join(f"> {line}" if line else ">" for line in text.splitlines())
            lines += [f"Run {n}:", "", quoted, ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true", help="print the requests needed")
    parser.add_argument("--fresh", action="store_true", help="forget earlier runs")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.fresh and RAW.exists():
        RAW.unlink()
    done = {(r["case"], r["run"]): r for r in load_jsonl(RAW) if not r.get("stopped")}
    todo = [(c, n) for c in CASES for n in range(1, RUNS + 1) if (c, n) not in done]
    if args.plan:
        share = len(todo) / (len(CASES) * RUNS)
        for model, per_run in PLAN.items():
            print(f"{model}: about {round(per_run * RUNS * share)} requests (+ regenerations)")
        print(f"runs left: {len(todo)} of {len(CASES) * RUNS}")
        return 0

    init_db(get_engine())
    RAW.parent.mkdir(parents=True, exist_ok=True)
    for case, run in todo:
        result = await run_case(case, CASES[case], run)
        append_jsonl(RAW, result)
        if result.get("stopped"):
            print(f"STOPPED: {result['stopped']}. Re-run to resume from {case} #{run}.")
            return 1
        done[(case, run)] = result
    rows = [
        row
        for case in CASES
        for row in compare(case, [done[(case, n)] for n in range(1, RUNS + 1)])
    ]
    write_report(rows)
    for r in rows:
        print(
            f"{r['case']} turn {r['turn']}: identical={r['identical']} "
            f"same_opening={r['same_opening']} overlap={r['similarity']:.0f} "
            f"same_facts={r['same_facts']}"
        )
    print(f"report: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
