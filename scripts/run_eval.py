"""Run the evaluation in parts and write docs/eval_report.md (ARCHITECTURE.md §14).

Parts: retrieval (local, no LLM) · routing (1 router request per message) · conversations
(full turns through the HTTP API) · fallback (simulated failures, no network).
Live parts are resumable: results are saved per item and a re-run continues where it stopped,
so `--limit` splits a run across quota windows. A run stops by itself when Groq stops
answering (a fallback provider took over) or every provider fails.

  uv run python scripts/run_eval.py --plan                      # requests still needed
  uv run python scripts/run_eval.py --part retrieval fallback   # no LLM requests
  uv run python scripts/run_eval.py --part routing --limit 40   # live, first 40 left
  uv run python scripts/run_eval.py --part conversations --only demo_voice
  uv run python scripts/run_eval.py --offline --part routing    # expected labels as router
  uv run python scripts/run_eval.py --report                    # rebuild the report only
"""

import argparse
import asyncio
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.services.safety import pre_guard, red_flags  # noqa: E402
from scripts.evaluation import (  # noqa: E402
    conversation_eval,
    fallback_eval,
    report,
    retrieval_eval,
    routing_eval,
)
from scripts.evaluation.common import (  # noqa: E402
    EVAL_DIR,
    REPORT,
    latest_by_id,
    load_jsonl,
    results_dir,
)

PARTS = ("retrieval", "routing", "conversations", "fallback")


def _needs_router(text: str) -> bool:
    return not pre_guard(text).blocked and red_flags(text) is None


def plan(results: Path) -> None:
    """Print the LLM requests the parts not yet run still need, per model."""
    s = get_settings()
    done = set(latest_by_id(load_jsonl(results / "routing.jsonl")))
    left = [i for i in load_jsonl(EVAL_DIR / "routing.jsonl") if i["id"] not in done]
    routing = sum(_needs_router(i["text"]) for i in left)

    convs = yaml.safe_load((EVAL_DIR / "conversations.yaml").read_text(encoding="utf-8"))
    done_c = set(latest_by_id(load_jsonl(results / "conversations.jsonl")))
    router = answers = written = summaries = stt = maybe = 0
    for conv in convs["conversations"]:
        if conv["id"] in done_c:
            continue
        for turn in conv["turns"]:
            expect = turn.get("expect", {})
            if turn.get("audio"):
                stt += 1
                router += 1
                answers += 1  # the clip is a symptom description
                continue
            if not _needs_router(turn["user"]):
                continue
            router += 1
            path = expect.get("path") or ""
            if path == "medical":
                answers += 1
            elif path.startswith("action:") or path == "chat" or expect.get("guide"):
                written += 1 if expect.get("shape") == "answer" else 0  # worded by the 20b
            elif expect.get("shape") == "answer" and not path and not expect.get("paths"):
                maybe += 1  # a medical answer or a written chat reply
        summaries += len(conv["turns"]) * 2 // 12  # one fold per 12 stored messages
    print("Requests still needed (before any retry, repair or regeneration):")
    print(f"  routing:       {routing} × {s.ROUTER_MODEL} ({len(left)} messages left)")
    print(
        f"  conversations: {router + written + summaries} × {s.ROUTER_MODEL} "
        f"({router} router + {written} written replies + {summaries} summary), "
        f"{answers} × {s.ANSWER_MODEL} (answers), "
        f"{maybe} more on either model, {stt} speech-to-text"
    )
    print(
        f"  total:         ~{routing + router + written + summaries} × {s.ROUTER_MODEL}, "
        f"~{answers} × {s.ANSWER_MODEL} (+{maybe} either), plus escalations of "
        f"low-confidence routes to {s.ANSWER_MODEL} and medical regenerations"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", nargs="+", choices=PARTS, default=[])
    parser.add_argument("--limit", type=int, default=None, help="items (or conversations)")
    parser.add_argument("--only", nargs="+", default=[], help="conversation ids")
    parser.add_argument("--pace", type=float, default=20.0, help="seconds between live items")
    parser.add_argument("--fresh", action="store_true", help="ignore saved results of the part")
    parser.add_argument("--offline", action="store_true", help="no LLM: expected labels")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--report", action="store_true", help="only rebuild the report")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    results = results_dir(args.offline)
    report_path = results / "eval_report.md" if args.offline else REPORT
    if args.plan:
        plan(results)
        return 0
    code = 0
    for part in args.part:
        if part == "retrieval":
            retrieval_eval.run(results / "retrieval.jsonl")
        elif part == "fallback":
            fallback_eval.run(results / "fallback.json")
        elif part == "routing":
            code = asyncio.run(
                routing_eval.run(
                    results / "routing.jsonl", args.offline, args.limit, args.pace, args.fresh
                )
            )
        elif part == "conversations":
            if args.offline:
                print("conversations need the live models; skipped in --offline")
                continue
            code = asyncio.run(
                conversation_eval.run(
                    results / "conversations.jsonl", args.limit, args.pace, args.fresh, args.only
                )
            )
        if code:
            break
    report.build(results, report_path, args.offline)
    print(f"report: {report_path}")
    return code


if __name__ == "__main__":
    sys.exit(main())
