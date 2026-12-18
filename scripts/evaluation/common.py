"""Shared pieces of the eval runner: paths, saved results, audit rows and small statistics."""

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "eval"
LIVE_DIR = ROOT / "docs" / "eval_runs"  # live results: committed, the report is built from them
OFFLINE_DIR = ROOT / "logs" / "eval_offline"  # offline results: git-ignored
REPORT = ROOT / "docs" / "eval_report.md"


def results_dir(offline: bool) -> Path:
    path = OFFLINE_DIR if offline else LIVE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def latest_by_id(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The last saved result for each id (a re-run replaces the earlier one)."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        out[row["id"]] = row
    return out


def call_rows(audit_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """LLM and STT calls from audit rows, reduced to what the report needs."""
    keep = (
        "purpose", "provider", "model", "outcome", "repair_attempt", "input_tokens",
        "reasoning_tokens", "output_tokens", "latency_ms", "reason",
    )  # fmt: skip
    out = []
    for row in audit_rows:
        if row.get("event") not in ("llm_call", "stt_call"):
            continue
        call = {k: row[k] for k in keep if row.get(k) is not None}
        call["event"] = row["event"]
        remaining = (row.get("rate_limits") or {}).get("x-ratelimit-remaining-requests")
        if remaining is not None:
            call["remaining_requests"] = remaining
        out.append(call)
    return out


def quota_problem(calls: list[dict[str, Any]]) -> str | None:
    """Why a live run must stop: a provider fell back or every provider failed."""
    ok = [c for c in calls if c.get("event") == "llm_call" and c.get("outcome") == "ok"]
    fallback = [c for c in ok if c.get("provider") != "groq"]
    if fallback:
        failed = [c for c in calls if c.get("provider") == "groq" and c.get("outcome") != "ok"]
        why = failed[-1].get("reason") or failed[-1].get("outcome") if failed else "unknown"
        return (
            f"Groq did not answer ({why}); {fallback[0]['provider']}/{fallback[0]['model']} "
            "took over. Stopping so the results stay on the planned models."
        )
    return None


def remaining(calls: list[dict[str, Any]]) -> dict[str, str]:
    """Last x-ratelimit-remaining-requests seen per Groq model."""
    out: dict[str, str] = {}
    for c in calls:
        if c.get("provider") == "groq" and "remaining_requests" in c:
            out[c["model"]] = c["remaining_requests"]
    return out


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, math.ceil(p / 100 * len(ordered)) - 1)
    return ordered[rank]


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def ratio(num: int, den: int) -> str:
    return f"{num}/{den} ({num / den:.0%})" if den else "–"
