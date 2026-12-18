"""Render KB entries for human review, and approve them.

  uv run python scripts/review_kb.py                    # writes docs/kb_review.md
  uv run python scripts/review_kb.py --approve all      # approve every entry
  uv run python scripts/review_kb.py --approve id1,id2  # approve some entries

Only approved entries are indexed by scripts/ingest_kb.py.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.domain.knowledge import KBEntry  # noqa: E402

KB = Path("data/medical_kb/conditions.jsonl")
REVIEW = Path("docs/kb_review.md")
LIST_FIELDS = ("symptoms", "possible_causes", "self_care", "red_flags")


def load() -> list[KBEntry]:
    lines = KB.read_text(encoding="utf-8").splitlines() if KB.exists() else []
    return [KBEntry.model_validate_json(line) for line in lines if line.strip()]


def save(entries: list[KBEntry]) -> None:
    KB.write_text("".join(e.model_dump_json() + "\n" for e in entries), encoding="utf-8")


def _cell(value: str | list[str]) -> str:
    items = value if isinstance(value, list) else [value]
    return "<br>".join(f"• {i}" if isinstance(value, list) else i for i in items).replace(
        "|", "\\|"
    )


def render(entries: list[KBEntry]) -> str:
    approved = sum(e.review_status == "approved" for e in entries)
    out = [
        "# Medical KB review",
        "",
        f"{len(entries)} entries ({approved} approved, {len(entries) - approved} draft). "
        "Content is AI-generated synthetic data; check medical safety, MSA Arabic, and that "
        "self-care has no medicines or doses.",
        "",
        "Approve with `uv run python scripts/review_kb.py --approve all` (or `--approve id1,id2`).",
        "",
        "## Contents",
        "",
    ]
    out += [f"- [{e.id}](#{e.id}) — {e.en.title} ({e.review_status})" for e in entries]
    for e in entries:
        out += [
            "",
            f"## {e.id}",
            "",
            f"**Status:** {e.review_status} · **Specialties:** {', '.join(e.specialty_ids)} · "
            f"**Urgency:** {e.urgency}",
            "",
            "| Field | English | العربية |",
            "|---|---|---|",
            f"| title | {_cell(e.en.title)} | {_cell(e.ar.title)} |",
            f"| summary | {_cell(e.en.summary)} | {_cell(e.ar.summary)} |",
        ]
        for f in LIST_FIELDS:
            out.append(f"| {f} | {_cell(getattr(e.en, f))} | {_cell(getattr(e.ar, f))} |")
        out.append(
            f"| when_to_see_doctor | {_cell(e.en.when_to_see_doctor)} | "
            f"{_cell(e.ar.when_to_see_doctor)} |"
        )
    return "\n".join(out) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve", default="", help="'all' or comma-separated entry ids")
    args = parser.parse_args()

    entries = load()
    if args.approve:
        ids = {e.id for e in entries} if args.approve == "all" else set(args.approve.split(","))
        unknown = ids - {e.id for e in entries}
        if unknown:
            raise SystemExit(f"Unknown entry ids: {sorted(unknown)}")
        for e in entries:
            if e.id in ids:
                e.review_status = "approved"
        save(entries)
        print(f"Approved {len(ids)} entries.")

    REVIEW.write_text(render(entries), encoding="utf-8")
    approved = sum(e.review_status == "approved" for e in entries)
    print(f"Wrote {REVIEW}: {len(entries)} entries, {approved} approved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
