"""Symptom words → specialty IDs from `data/lexicons/symptom_to_specialty.json` (no LLM).

Used when a user asks for doctors or a booking by symptom ("عايز دكاترة كحة",
"i have a heart disease and need a doctor"). Several symptoms give their specialties in the
order they appear in the text; a child term next to a symptom puts Pediatrics first.

A rule with two specialties (cough → Pulmonology, ENT) carries a "when to choose" hint for
each, so both groups are shown and the user decides. `recommended` marks one of them when
the words say which: a severity word ("شديدة", "severe") → the first; a symptom that points
to the second directly (a sore throat with the cough) → the second.
"""

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.services.actions.lexicon import PhraseIndex
from app.services.language import LEXICON_DIR

MAX_SPECIALTIES = 2
PEDIATRICS = "PED"
OBSTETRICS = "OBGYN"
FIRST_CONTACT = "IM"  # Internal Medicine: where an unclear complaint starts

Hints = dict[str, dict[str, str]]  # specialty ID → {"en": ..., "ar": ...}


@dataclass(frozen=True)
class SymptomMatch:
    specialty_ids: list[str] = field(default_factory=list)  # primary first, at most 2
    terms: list[str] = field(default_factory=list)  # the matched words, as cleaned tokens
    # First specialty of every matched rule: "كحة وحلقي واجعني" → PULM (cough) and ENT
    # (throat), so ENT is wanted directly, not only as the cough's second choice.
    direct: list[str] = field(default_factory=list)
    hints: Hints = field(default_factory=dict)  # "when to choose" per specialty
    severe: bool = False  # a severity word outside the symptom phrases

    @property
    def recommended(self) -> str | None:
        """The specialty the words point to, when they do (else the user decides)."""
        if len(self.specialty_ids) < 2:
            return None
        first, second = self.specialty_ids
        if second in self.direct and first not in self.direct:
            return second
        if self.severe:
            return first
        if second in self.direct:
            return second
        return None


@dataclass(frozen=True)
class _Lexicon:
    symptoms: PhraseIndex[tuple[tuple[str, ...], Hints]]
    child: PhraseIndex[bool]
    pregnancy: PhraseIndex[bool]
    severity: PhraseIndex[bool]


def _terms(data: dict[str, Any], key: str) -> list[tuple[str, bool]]:
    return [(t, True) for t in (*data[key]["ar"], *data[key]["en"])]


@lru_cache
def _lexicon() -> _Lexicon:
    data = json.loads((LEXICON_DIR / "symptom_to_specialty.json").read_text(encoding="utf-8"))
    phrases = [
        (term, (tuple(rule["specialties"]), rule.get("hints", {})))
        for rule in data["rules"]
        for term in (*rule["ar"], *rule["en"])
    ]
    return _Lexicon(
        PhraseIndex(phrases),
        PhraseIndex(_terms(data, "child_terms")),
        PhraseIndex(_terms(data, "pregnancy_terms")),
        PhraseIndex(_terms(data, "severity_terms")),
    )


def lexicon_specialty_ids() -> set[str]:
    """Every specialty ID the lexicon can return (tests check they exist)."""
    ids = {s for _, (specs, _) in _lexicon().symptoms.phrases for s in specs}
    return ids | {PEDIATRICS, OBSTETRICS, FIRST_CONTACT}


def all_hints() -> list[tuple[tuple[str, ...], Hints]]:
    """Every (specialties, hints) pair of a two-specialty rule (tests check them)."""
    return list({specs: h for _, (specs, h) in _lexicon().symptoms.phrases if h}.items())


def is_child(text: str | None) -> bool:
    return bool(text) and bool(_lexicon().child.find_all(text))


def fallback_specialty(text: str | None) -> str:
    """Where a complaint the guide does not cover starts: a child → Pediatrics, pregnancy →
    Obstetrics & Gynecology, anyone else → Internal Medicine."""
    if is_child(text):
        return PEDIATRICS
    if text and _lexicon().pregnancy.find_all(text):
        return OBSTETRICS
    return FIRST_CONTACT


def match_symptoms(text: str | None) -> SymptomMatch:
    if not text:
        return SymptomMatch()
    lex = _lexicon()
    hits = lex.symptoms.find_all(text)
    if not hits:
        return SymptomMatch()
    tokens = lex.symptoms.tokens(text)
    ids = [s for h in hits for s in h.value[0]]
    if is_child(text):
        ids.insert(0, PEDIATRICS)
    ordered = list(dict.fromkeys(ids))[:MAX_SPECIALTIES]
    terms = [" ".join(tokens[h.start : h.start + h.length]) for h in hits]
    direct = list(dict.fromkeys(h.value[0][0] for h in hits))
    hints: Hints = {}
    for h in hits:
        hints = {**h.value[1], **hints}  # the first rule's hints win
    covered = {i for h in hits for i in range(h.start, h.start + h.length)}
    severe = any(
        not covered & set(range(s.start, s.start + s.length)) for s in lex.severity.find_all(text)
    )
    hints = {k: v for k, v in hints.items() if k in ordered}
    return SymptomMatch(ordered, terms, direct, hints, severe)


def hints_for(specialty_ids: list[str]) -> Hints:
    """The hints of the rule with exactly these specialties, in either order."""
    wanted = set(specialty_ids[:MAX_SPECIALTIES])
    return next((h for specs, h in all_hints() if set(specs) == wanted), {})
