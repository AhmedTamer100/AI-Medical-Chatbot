"""Check the eval sets in data/eval/ without any LLM call.

Schema, IDs that exist in the hospital data and the KB, language labels that match the code's
own detection, no duplicates, label balance per route and language, KB coverage, and that
conversations.yaml has the demos and one conversation of 8+ exchanges.

  uv run python scripts/validate_eval.py
"""

import glob
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.domain.hospital import HospitalDataset  # noqa: E402
from app.domain.routing import ActionType, Route, Urgency  # noqa: E402
from app.domain.session import Slots  # noqa: E402
from app.services.language import detect  # noqa: E402

EVAL = Path("data/eval")
KB = Path("data/medical_kb/conditions.jsonl")
HOSPITAL = Path("data/hospital/hospital_group.json")

LANGS = {"ar", "en"}
DIALECTS = {None, "msa", "egyptian", "gulf"}
STATUSES = {None, "ready", "needs_selection", "needs_confirmation", "cancelled", "not_found",
            "not_available_here", "clarify"}  # fmt: skip
ENTITY_FIELDS = {"doctor_id", "specialty_id", "branch_id"}
# Lists of IDs checked in order (see scripts/evaluation/routing_eval.py LIST_FIELDS).
LIST_ID_FIELDS = {
    "doctor_ids": "doctor_id",
    "nearest_ids": "doctor_id",
    "alternative_ids": "doctor_id",
    "first_contact_ids": "doctor_id",
    "specialty_ids": "specialty_id",
}
# Other response fields an item may expect (values, not IDs).
INFO_FIELDS = {"match_source", "location_scope", "country", "no_branch_in_city", "city",
               "doctor_name", "specialty", "branch", "hospital", "specializations",
               "sorted_by", "scope"}  # fmt: skip
ROUTER_ENTITY_FIELDS = {"doctor", "specialty", "location", "symptoms"}
RESPONSE_ACTIONS = {a.value for a in ActionType} | {"select_doctor", "confirm_doctor"}
EXPECT_KEYS = {
    "shape", "action", "status", "path", "paths", "lang", "ids", "json_contains",
    "answer_contains_any", "answer_not_contains", "used_entries_any", "no_entries_used",
    "specialty", "msa", "summary_contains_any", "folded_by_now", "no_specialties",
    "transcript_keeps_dialect", "guide", "word_count_max", *LIST_ID_FIELDS,
}  # fmt: skip
REQUIRED_CONVERSATIONS = {
    "demo_ar_medical_to_booking",
    "demo_en_doctors_and_specializations",
    "demo_ar_doctors_and_specializations",
    "demo_voice",
}


class Checker:
    def __init__(self) -> None:
        self.errors: list[str] = []
        data = HospitalDataset.model_validate_json(HOSPITAL.read_text(encoding="utf-8"))
        self.ids = {
            "doctor_id": {d.id for d in data.doctors},
            "specialty_id": {s.id for s in data.specialties},
            "branch_id": {b.id for b in data.branches},
        }
        self.entries = {
            json.loads(line)["id"] for line in KB.read_text(encoding="utf-8").splitlines() if line
        }

    def err(self, where: str, msg: str) -> None:
        self.errors.append(f"{where}: {msg}")

    def check_ids(self, where: str, ids: dict[str, Any] | None) -> None:
        for key, value in (ids or {}).items():
            if key in LIST_ID_FIELDS:
                kind = LIST_ID_FIELDS[key]
                for v in value:
                    if v not in self.ids[kind]:
                        self.err(where, f"{key}: {v!r} is not in the hospital data")
            elif key in INFO_FIELDS:
                continue
            elif key not in ENTITY_FIELDS:
                self.err(where, f"unknown entity field {key!r}")
            elif value is not None and value not in self.ids[key]:
                self.err(where, f"{key} {value!r} is not in the hospital data")

    def check_lang(self, where: str, text: str, lang: str) -> None:
        if lang not in LANGS:
            self.err(where, f"lang {lang!r}")
        elif detect(text) != lang:
            self.err(where, f"lang is {lang!r} but the code detects {detect(text)!r}")

    def check_context(self, where: str, ctx: dict[str, Any] | None) -> None:
        if not ctx:
            return
        for turn in ctx.get("turns", []):
            if turn.get("role") not in ("user", "assistant") or not turn.get("content"):
                self.err(where, f"bad context turn {turn}")
        slots = ctx.get("slots", {})
        unknown = set(slots) - set(Slots.model_fields)
        if unknown:
            self.err(where, f"unknown slot names {sorted(unknown)}")
        self.check_ids(where, {k: v for k, v in slots.items() if k in ("branch_id", "doctor_id")})
        for sid in slots.get("specialty_ids", []):
            self.check_ids(where, {"specialty_id": sid})
        for doctor in ctx.get("candidates", []):
            if doctor not in self.ids["doctor_id"]:
                self.err(where, f"candidate {doctor!r} is not in the hospital data")

    # --- files -----------------------------------------------------------------------------

    def retrieval(self) -> None:
        rows = _jsonl(EVAL / "retrieval.jsonl")
        self._unique("retrieval", rows, "id")
        self._unique("retrieval", rows, "query")
        covered: set[str] = set()
        for r in rows:
            where = f"retrieval/{r.get('id')}"
            for key in ("query", "query_msa", "query_en"):
                if not r.get(key):
                    self.err(where, f"missing {key}")
            self.check_lang(where, r["query"], r["lang"])
            if r.get("dialect") not in DIALECTS or (r["lang"] == "en") != (r["dialect"] is None):
                self.err(where, f"dialect {r.get('dialect')!r} for lang {r['lang']}")
            if detect(r["query_msa"]) != "ar" or detect(r["query_en"]) != "en":
                self.err(where, "query_msa must be Arabic and query_en English")
            unknown = set(r["expected_entry_ids"]) - self.entries
            if unknown:
                self.err(where, f"unknown KB entries {sorted(unknown)}")
            covered |= set(r["expected_entry_ids"])
        langs = Counter(r["lang"] for r in rows)
        outside = sum(not r["expected_entry_ids"] for r in rows)
        print(f"retrieval.jsonl: {len(rows)} queries {dict(langs)}, {outside} outside the KB")
        print(f"  KB entries covered: {len(covered)}/{len(self.entries)}")
        missing = sorted(self.entries - covered)
        if missing:
            self.err("retrieval", f"KB entries without a query: {missing}")

    def routing(self) -> None:
        rows = _jsonl(EVAL / "routing.jsonl")
        self._unique("routing", rows, "id")
        self._unique("routing", rows, "text")
        routes = {r.value for r in Route}
        for r in rows:
            where = f"routing/{r.get('id')}"
            self.check_lang(where, r["text"], r["lang"])
            if r.get("dialect") not in DIALECTS:
                self.err(where, f"dialect {r.get('dialect')!r}")
            if r["expected_route"] not in routes:
                self.err(where, f"route {r['expected_route']!r}")
            action = r.get("expected_action")
            if (r["expected_route"] == "action") != (action is not None):
                self.err(where, "expected_action must be set exactly when the route is action")
            if action is not None and action not in {a.value for a in ActionType}:
                self.err(where, f"action {action!r}")
            if r.get("expected_urgency") not in {u.value for u in Urgency}:
                self.err(where, f"urgency {r.get('expected_urgency')!r}")
            if r.get("expected_status") not in STATUSES:
                self.err(where, f"status {r.get('expected_status')!r}")
            words = r.get("router_entities")
            if action is not None and words is None:
                self.err(where, "action items need router_entities ({} when none)")
            if words and set(words) - ROUTER_ENTITY_FIELDS:
                self.err(where, f"router_entities keys {sorted(words)}")
            self.check_ids(where, r.get("expected_entities"))
            self.check_context(where, r.get("context"))
        print(f"routing.jsonl: {len(rows)} messages")
        table = Counter((r["expected_route"], r["lang"]) for r in rows)
        for route in sorted(routes):
            print(f"  {route:13} en={table[(route, 'en')]:3} ar={table[(route, 'ar')]:3}")
        actions = Counter(r["expected_action"] for r in rows if r["expected_action"])
        print(f"  actions: {dict(actions)}")
        print(f"  dialects: {dict(Counter(r['dialect'] or 'en' for r in rows))}")
        emergencies = sum(r["expected_urgency"] == "emergency" for r in rows)
        follow_ups = sum(bool(r.get("context")) for r in rows)
        print(f"  emergencies: {emergencies}, follow-ups with context: {follow_ups}")
        for route in routes:
            for lang in LANGS:
                if table[(route, lang)] < 3:
                    self.err("routing", f"fewer than 3 {lang} items for route {route}")

    def conversations(self) -> None:
        data = yaml.safe_load((EVAL / "conversations.yaml").read_text(encoding="utf-8"))
        convs = data["conversations"]
        self._unique("conversations", convs, "id")
        for c in convs:
            where = f"conversations/{c['id']}"
            if not c.get("turns"):
                self.err(where, "no turns")
            for i, turn in enumerate(c.get("turns", []), 1):
                at = f"{where}#{i}"
                if bool(turn.get("user")) == bool(turn.get("audio")):
                    self.err(at, "a turn needs exactly one of user / audio")
                audio = turn.get("audio") or []
                if audio and not any(glob.glob(p) for p in audio):
                    if all("*" in p for p in audio):  # recordings the user adds themselves
                        print(f"  note: {at}: no recording matches {audio} yet; it is skipped")
                    else:
                        self.err(at, "none of the audio files exists")
                expect = turn.get("expect", {})
                if set(expect) - EXPECT_KEYS:
                    self.err(at, f"unknown expect keys {sorted(set(expect) - EXPECT_KEYS)}")
                if expect.get("action") and expect["action"] not in RESPONSE_ACTIONS:
                    self.err(at, f"action {expect['action']!r}")
                if expect.get("status") not in STATUSES:
                    self.err(at, f"status {expect.get('status')!r}")
                self.check_ids(at, expect.get("ids"))
                self.check_ids(at, {k: v for k, v in expect.items() if k in LIST_ID_FIELDS})
                if expect.get("specialty"):
                    self.check_ids(at, {"specialty_id": expect["specialty"]})
                if set(expect.get("used_entries_any", [])) - self.entries:
                    self.err(at, "unknown KB entries in used_entries_any")
                if expect.get("lang") not in (None, *LANGS):
                    self.err(at, f"lang {expect['lang']!r}")
        missing = REQUIRED_CONVERSATIONS - {c["id"] for c in convs}
        if missing:
            self.err("conversations", f"missing demos {sorted(missing)}")
        longest = max(len(c["turns"]) for c in convs)
        if longest < 8:
            self.err("conversations", "needs one conversation with 8+ exchanges")
        turns = sum(len(c["turns"]) for c in convs)
        print(f"conversations.yaml: {len(convs)} conversations, {turns} turns, longest {longest}")

    def _unique(self, name: str, rows: list[dict[str, Any]], key: str) -> None:
        dupes = [v for v, n in Counter(r.get(key) for r in rows).items() if n > 1]
        if dupes:
            self.err(name, f"duplicate {key}: {dupes}")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    checker = Checker()
    checker.retrieval()
    checker.routing()
    checker.conversations()
    if checker.errors:
        print(f"\n❌ {len(checker.errors)} problem(s):")
        print("\n".join(f"  - {e}" for e in checker.errors))
        return 1
    print("\n✅ eval sets are valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
