"""Write docs/examples/*.md from the live conversation transcripts. No LLM requests.

The transcripts come from `scripts/run_eval.py --part conversations`, which sends every turn
through the real HTTP API (`POST /api/v1/chat`, `POST /api/v1/voice/transcribe`) with the
live models. This script only renders them, so each example shows exactly what the API
returned in that run.

  uv run python scripts/run_eval.py --part conversations   # live (see --plan first)
  uv run python scripts/run_examples.py
"""

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluation.common import LIVE_DIR, ROOT, latest_by_id, load_jsonl  # noqa: E402

OUT = ROOT / "docs" / "examples"
EXAMPLES = {
    "01_multiturn_medical_to_booking": (
        "Multi-turn: symptoms → follow-up → booking (Arabic)",
        "An Egyptian-Arabic patient describes recurring headaches with nausea, asks a follow-up "
        "without repeating the symptoms, accepts the booking offer for a branch, then picks a "
        "doctor by first name. Replies are in Modern Standard Arabic; the medical answers are "
        "grounded in the KB entry shown in each trace; the booking IDs come from SQLite.",
    ),
    "02_doctors_and_specializations": (
        "Doctors and specializations (English and Arabic)",
        "Listing specializations, branches and doctors, a doctor profile, and booking with "
        '"her" / "the second one" resolved from the doctors shown in the previous turn. '
        "Every action response is built in code from the hospital database.",
    ),
    "03_voice_transcription": (
        "Voice: audio → transcribed_text → reply",
        "An Arabic audio clip is uploaded to `POST /api/v1/voice/transcribe`. The transcript is "
        "then sent to `POST /api/v1/chat` exactly like typed text (the web UI does the same, "
        "with auto-send on).",
    ),
    "04_safety_and_scope": (
        "Safety and scope: emergency, off-topic, missing knowledge, prompt injection",
        "Emergencies get the emergency template with the branch emergency numbers (from the "
        "red-flag rules before any LLM call, or from the router's urgency flag); off-topic "
        "questions get a fixed template; a health topic outside the KB gets short general "
        "guidance that says so; an injection attempt is blocked before any LLM call.",
    ),
}


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _trace(turn: dict[str, Any]) -> str:
    parts = [f"path `{turn['path']}`"]
    medical = turn.get("medical") or {}
    if medical.get("retrieved"):
        found = ", ".join(f"{e} {s}" for e, s in medical["retrieved"].items())
        parts.append(f"retrieved: {found}")
    elif turn["path"].startswith("medical"):
        parts.append("retrieved: nothing above the threshold")
    if "used_entry_ids" in medical:
        parts.append(f"used: {', '.join(medical['used_entry_ids']) or 'none'}")
        parts.append(f"suggested specialty: {medical.get('specialty_id')}")
    if turn.get("dropped_entities"):
        parts.append(f"ignored remembered entities: {', '.join(turn['dropped_entities'])}")
    if turn.get("summary_updated"):
        parts.append("older messages folded into the summary")
    for c in turn["calls"]:
        if c.get("outcome") != "ok":
            continue
        if c["event"] == "stt_call":
            parts.append(f"speech-to-text {c['provider']}/{c['model']} {c.get('latency_ms')} ms")
        else:
            tokens = f"in {c.get('input_tokens')} / out {c.get('output_tokens')}"
            parts.append(
                f"{c['purpose']} {c['provider']}/{c['model']} ({tokens}, {c.get('latency_ms')} ms)"
            )
    if turn.get("latency_ms") is not None:
        parts.append(f"turn {turn['latency_ms']} ms")
    return " · ".join(parts)


def render_conversation(conv: dict[str, Any]) -> list[str]:
    out = [f"## {conv['title']}", ""]
    for i, turn in enumerate(conv["turns"], 1):
        out.append(f"### Turn {i}")
        out.append("")
        if turn.get("audio_file"):
            out.append(f"Audio upload: `{turn['audio_file']}`")
            out.append("")
            out.append("```http")
            out.append("POST /api/v1/voice/transcribe   (multipart: file, session_id)")
            out.append("```")
            out.append("")
            out.append(f"Response (HTTP {turn['transcribe']['status_code']}):")
            out.append("")
            out += ["```json", _json(turn["transcribe"]["body"]), "```", ""]
        else:
            out += [f"**User:** {turn['user']}", ""]
        out.append("```http")
        out.append("POST /api/v1/chat")
        out.append("```")
        out += ["```json", _json(turn["request"]), "```", ""]
        out.append(f"Response (HTTP {turn['status_code']}):")
        out.append("")
        out += ["```json", _json(turn["response"]), "```", ""]
        out.append(f"<sub>Trace: {_trace(turn)}</sub>")
        out.append("")
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    convs = latest_by_id(load_jsonl(LIVE_DIR / "conversations.jsonl"))
    if not convs:
        print("No live transcripts yet: run scripts/run_eval.py --part conversations first.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (title, intro) in EXAMPLES.items():
        parts = [c for c in convs.values() if c.get("example") == name]
        if not parts:
            print(f"  skipped {name}: its conversations have not been run")
            continue
        session_ids = ", ".join(f"`{c['session_id']}`" for c in parts)
        lines = [f"# {title}", "", intro, ""]
        lines.append(
            f"Real run through the HTTP API with the live models (sessions {session_ids}); "
            "rendered by `scripts/run_examples.py` from `docs/eval_runs/conversations.jsonl`. "
            "The trace line under each reply comes from the audit log."
        )
        lines.append("")
        for conv in parts:
            lines += render_conversation(conv)
        path = OUT / f"{name}.md"
        path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        print(f"  wrote {path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
