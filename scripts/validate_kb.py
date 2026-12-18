"""Validate data/medical_kb/conditions.jsonl. Checks only; no LLM calls.

Checks per entry: Pydantic schema (KBEntry), id is a known topic and not duplicated,
specialty IDs exist in the hospital data and belong to the topic, list sizes (2-6),
word counts, no dose patterns, red flags non-empty, Arabic is MSA (no dialect markers),
no script mixing, fixed fields (source_note, review_status).

  uv run python scripts/validate_kb.py                  # all entries; missing topics are reported
  uv run python scripts/validate_kb.py --only a,b,c     # just these entries
  uv run python scripts/validate_kb.py --require-all    # also fail if any topic has no entry

Exit code 0 when everything checked passes, 1 otherwise.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.domain.hospital import HospitalDataset  # noqa: E402
from app.domain.knowledge import SOURCE_NOTE, KBEntry, KBTopic  # noqa: E402
from app.services.kb_checks import check_kb_content  # noqa: E402

KB = Path("data/medical_kb/conditions.jsonl")
TOPICS = Path("data/medical_kb/topics.yaml")
HOSPITAL = Path("data/hospital/hospital_group.json")


def load_topics() -> dict[str, KBTopic]:
    raw = yaml.safe_load(TOPICS.read_text(encoding="utf-8"))
    return {t["id"]: KBTopic.model_validate(t) for t in raw["topics"]}


def word_count(entry: KBEntry, lang: str) -> int:
    s = getattr(entry, lang)
    texts = [s.title, s.summary, s.when_to_see_doctor, *s.symptoms, *s.possible_causes]
    texts += [*s.self_care, *s.red_flags]
    return sum(len(t.split()) for t in texts)


def validate_line(
    line: str, topics: dict[str, KBTopic], known_specialties: set[str]
) -> tuple[str, KBEntry | None, list[str]]:
    try:
        entry = KBEntry.model_validate_json(line)
    except ValidationError as exc:
        entry_id = json.loads(line).get("id", "?") if line.strip().startswith("{") else "?"
        errors = [f"schema: {'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5]]
        return entry_id, None, errors

    issues: list[str] = []
    topic = topics.get(entry.id)
    if topic is None:
        return entry.id, entry, [f"unknown topic id {entry.id!r}"]
    unknown = sorted(set(entry.specialty_ids) - known_specialties)
    if unknown:
        issues.append(f"specialty IDs not in hospital data: {unknown}")
    issues += check_kb_content(entry, topic)
    if entry.source_note != SOURCE_NOTE:
        issues.append(f"source_note must be {SOURCE_NOTE!r}")
    return entry.id, entry, issues


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="comma-separated entry ids")
    parser.add_argument("--require-all", action="store_true", help="fail if a topic is missing")
    args = parser.parse_args()

    topics = load_topics()
    dataset = HospitalDataset.model_validate_json(HOSPITAL.read_text(encoding="utf-8"))
    known_specialties = {s.id for s in dataset.specialties}
    only = set(args.only.split(",")) if args.only else None

    lines = [ln for ln in KB.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen: dict[str, int] = {}
    failures = 0
    checked = 0
    print(f"{'entry':<26} {'en words':>8} {'ar words':>8}  result")
    for line in lines:
        entry_id, entry, issues = validate_line(line, topics, known_specialties)
        seen[entry_id] = seen.get(entry_id, 0) + 1
        if only and entry_id not in only:
            continue
        checked += 1
        en = word_count(entry, "en") if entry else 0
        ar = word_count(entry, "ar") if entry else 0
        print(f"{entry_id:<26} {en:>8} {ar:>8}  {'OK' if not issues else 'FAIL'}")
        for issue in issues:
            print(f"    - {issue}")
        failures += bool(issues)

    duplicates = sorted(i for i, n in seen.items() if n > 1)
    missing = sorted(set(topics) - set(seen))
    if only:
        missing = sorted(only - set(seen))
    print(f"\nchecked {checked} entries: {checked - failures} OK, {failures} failed")
    if duplicates:
        print(f"duplicate ids: {duplicates}")
        failures += 1
    if missing:
        print(f"topics without an entry ({len(missing)}): {', '.join(missing)}")
        if args.require_all or only:
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
