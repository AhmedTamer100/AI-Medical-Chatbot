"""Send messages through the real chat pipeline (live LLM calls) and print the JSON replies.

Each message is one turn; all turns share one session, so follow-ups use context. After each
turn the LLM calls it made are listed from the audit log (provider, model, tokens, latency).

  uv run python scripts/run_chat.py "Who are the cardiologists at the Riyadh branch?"
  uv run python scripts/run_chat.py --session demo "عايز أحجز مع دكتورة سارة" "سارة حسن"
"""

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.dependencies import get_audit_log, get_chat_manager, get_engine  # noqa: E402
from app.domain.responses import dump_response  # noqa: E402
from app.infrastructure.db.engine import init_db  # noqa: E402


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("messages", nargs="+")
    parser.add_argument("--session", default=None, help="session id (default: a new one)")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    init_db(get_engine())
    manager, audit = get_chat_manager(), get_audit_log()
    session_id = args.session or f"cli-{uuid.uuid4().hex[:8]}"

    for message in args.messages:
        before = len(audit.read(session_id, limit=10_000))
        response = await manager.run(session_id, message)
        print(f"\n>>> {message}")
        print(json.dumps(dump_response(response), ensure_ascii=False, indent=2))
        for step in audit.read(session_id, limit=10_000)[before:]:
            if step["event"] == "llm_call":
                print(
                    f"    llm: {step['purpose']} {step['provider']}/{step['model']} "
                    f"{step['outcome']} in={step.get('input_tokens')} "
                    f"reasoning={step.get('reasoning_tokens')} out={step.get('output_tokens')} "
                    f"{step.get('latency_ms')}ms remaining={
                        step.get('rate_limits', {}).get('x-ratelimit-remaining-requests')
                    }"
                )
            elif step["event"] == "chat_turn":
                print(f"    path: {step['path']}")
    print(f"\nsession: {session_id}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
