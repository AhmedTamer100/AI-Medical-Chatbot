"""Replay a recorded chat live, in order, in one session, and write each turn's reply.

Reads `data/eval/replay_8c.yaml` (the user's chat and the booking/cancellation flow). Every
LLM call goes through the normal chain, so the token pacer keeps each Groq model under its
per-minute limit; `--pace` adds a pause between turns. Resumable: finished turns are kept
in the output file, and a rerun continues after the last one (`--fresh` starts again).

  uv run python scripts/replay_chat.py --plan              # requests needed, no calls
  uv run python scripts/replay_chat.py --part chat --pace 6
  uv run python scripts/replay_chat.py --part flow
  uv run python scripts/replay_chat.py --report            # rebuild the markdown only
"""

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.core.dependencies import get_audit_log, get_chat_manager, get_engine  # noqa: E402
from app.domain.responses import dump_response  # noqa: E402
from app.infrastructure.db.engine import init_db  # noqa: E402

SOURCE = Path("data/eval/replay_8c.yaml")
OUT = Path("logs/replay_8c")
REPORT = Path("docs/notes/replay_8c.md")
YES_NO = {"yes", "no", "نعم", "لا", "أيوه", "تمام"}


def plan(turns: dict[str, list[str]]) -> None:
    """Upper-bound request counts per model (no calls)."""
    s = get_settings()
    chat, flow = turns["chat"], turns["flow"]
    routed = len(chat) + sum(1 for m in flow if m.lower() not in YES_NO)
    folds = (len(chat) + len(flow)) // 4 + 1
    print("Requests needed (upper bound):")
    print(f"  {s.ROUTER_MODEL:24} router {routed} + summaries ~{folds} + repairs ~3")
    print(f"  {s.WRITER_MODEL:24} chat and worded questions ~14")
    print(f"  {s.ANSWER_MODEL:24} medical answers and router escalations ~5")
    print("  OpenRouter               0 expected (fallback only)")


async def replay(part: str, messages: list[str], pace: float, fresh: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{part}.jsonl"
    done = [] if fresh or not path.exists() else read(path)
    session_id = done[0]["session"] if done else f"replay-{part}-{uuid.uuid4().hex[:6]}"
    if fresh and path.exists():
        path.unlink()
    manager, audit = get_chat_manager(), get_audit_log()
    for i, message in enumerate(messages[len(done) :], start=len(done)):
        before = len(audit.read(session_id, limit=10_000))
        started = time.perf_counter()
        response = await manager.run(session_id, message)
        steps = audit.read(session_id, limit=10_000)[before:]
        row = {
            "session": session_id,
            "turn": i + 1,
            "user": message,
            "response": dump_response(response),
            "seconds": round(time.perf_counter() - started, 1),
            "path": next((s["path"] for s in steps if s["event"] == "chat_turn"), None),
            "calls": [
                {
                    "purpose": s.get("purpose"),
                    "model": f"{s.get('provider')}/{s.get('model')}",
                    "outcome": s.get("outcome"),
                    "tokens": (s.get("input_tokens") or 0) + (s.get("output_tokens") or 0),
                    "paced_ms": s.get("paced_ms"),
                    "limit": s.get("limit"),
                    "remaining": (s.get("rate_limits") or {}).get("x-ratelimit-remaining-requests"),
                }
                for s in steps
                if s["event"] == "llm_call"
            ],
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{part} {i + 1}/{len(messages)}] {row['path']} {row['seconds']}s  {message[:50]}")
        if pace and i + 1 < len(messages):
            await asyncio.sleep(pace)


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def short(response: dict) -> str:
    if "answer" in response:
        return response["answer"].replace("\n", " ")
    keep = {k: v for k, v in response.items() if not isinstance(v, list | dict)}
    lists = {
        k: [x.get("name") or x.get("doctor_name") or x.get("specialty_id") for x in v]
        for k, v in response.items()
        if isinstance(v, list) and v and isinstance(v[0], dict)
    }
    return json.dumps({**keep, **lists}, ensure_ascii=False)


def report() -> None:
    lines = ["# Checkpoint 8c — live replay", ""]
    for part in ("chat", "flow"):
        path = OUT / f"{part}.jsonl"
        if not path.exists():
            continue
        rows = read(path)
        calls = [c for r in rows for c in r["calls"]]
        not_ok = [c for c in calls if c["outcome"] != "ok"]
        lines += [
            f"## {part} ({len(rows)} turns, session `{rows[0]['session']}`)",
            "",
            f"LLM calls: {len(calls)}; not ok: {len(not_ok)} "
            f"({', '.join(sorted({str(c['outcome']) for c in not_ok})) or 'none'}); "
            f"paced: {sum(1 for c in calls if c['paced_ms'])}.",
            "",
            "| # | user | path | reply |",
            "|---|---|---|---|",
        ]
        for r in rows:
            reply = short(r["response"]).replace("|", "\\|")
            user = r["user"].replace("|", "\\|")
            lines.append(f"| {r['turn']} | {user} | `{r['path']}` | {reply} |")
        lines.append("")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {REPORT}")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("chat", "flow"), nargs="+", default=["chat", "flow"])
    parser.add_argument("--pace", type=float, default=0.0, help="seconds between turns")
    parser.add_argument("--limit", type=int, default=None, help="turns per part this run")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    turns = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    if args.plan:
        plan(turns)
        return 0
    if not args.report:
        init_db(get_engine())
        for part in args.part:
            messages = turns[part]
            if args.limit is not None:
                path = OUT / f"{part}.jsonl"
                already = 0 if args.fresh or not path.exists() else len(read(path))
                messages = messages[: already + args.limit]
            await replay(part, messages, args.pace, args.fresh)
    report()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
