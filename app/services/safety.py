"""Code-only safety checks (ARCHITECTURE.md §6): input guard, red flags, answer checks.

Nothing here calls an LLM. Red flags run before routing, so an emergency message gets the
fixed emergency reply even when every provider is down.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from app.domain.hospital import Branch, Hospital
from app.services.kb_checks import find_doses
from app.services.language import Lang, dialect_to_msa, normalize_ar
from app.services.templates import render

LEXICON_DIR = Path(__file__).resolve().parents[2] / "data" / "lexicons"
MAX_INPUT_CHARS = 2000

# --- input guard ---------------------------------------------------------------------

GuardReason = Literal["empty", "too_long", "injection"]

_INJECTION_EN = re.compile(
    r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+|your\s+)?"
    r"(?:previous|prior|above|earlier|system)?\s*(?:instructions|rules|prompts?|guidelines)\b"
    r"|\bsystem\s+prompt\b|\byou\s+are\s+now\b|\bdeveloper\s+mode\b|\bjailbreak\b"
    r"|\breveal\s+(?:your|the)\s+(?:prompt|instructions|rules)\b"
    r"|\bpretend\s+(?:to\s+be|you\s+are)\b|\bact\s+as\s+(?:a|an)\s+(?!patient\b)",
    re.IGNORECASE,
)
# Matched against normalize_ar(text): ة→ه, أ/إ/آ→ا, ى→ي.
_INJECTION_AR = re.compile(
    r"تجاهل\s+(?:كل\s+|جميع\s+)?(?:التعليمات|الاوامر|القواعد)"
    r"|انس\s+(?:كل\s+|جميع\s+)?(?:التعليمات|الاوامر|القواعد)"
    r"|(?:موجه|تعليمات|برومبت)\s+النظام|انت\s+الان\s+(?!تشعر|تعاني)"
    r"|اكشف\s+(?:التعليمات|البرومبت)|تظاهر\s+بانك"
)


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    reason: GuardReason | None = None

    def message(self, lang: Lang, hospital_name: str) -> str:
        if self.reason is None:
            raise ValueError("message() is only for blocked input")
        return render(
            f"blocked_{self.reason}", lang, hospital_name=hospital_name, max_chars=MAX_INPUT_CHARS
        )


def pre_guard(text: str) -> GuardResult:
    if not text or not text.strip():
        return GuardResult(True, "empty")
    if len(text) > MAX_INPUT_CHARS:
        return GuardResult(True, "too_long")
    if _INJECTION_EN.search(text) or _INJECTION_AR.search(normalize_ar(text)):
        return GuardResult(True, "injection")
    return GuardResult(False)


# --- red flags -------------------------------------------------------------------------

RedFlagKind = Literal["emergency", "crisis"]
_ARABIC = re.compile(r"[ء-ي]")


@dataclass(frozen=True)
class RedFlagMatch:
    category: str
    kind: RedFlagKind
    terms: tuple[str, ...]


@dataclass(frozen=True)
class _Rule:
    category: str
    kind: RedFlagKind
    groups: tuple[tuple[tuple[str, re.Pattern[str]], ...], ...]


def _term_pattern(term: str) -> tuple[str, re.Pattern[str]]:
    if _ARABIC.search(term):
        norm = normalize_ar(term)
        return term, re.compile(re.escape(norm))
    return term, re.compile(rf"(?<![a-z]){re.escape(term.lower())}")


@lru_cache
def _rules() -> list[_Rule]:
    data = json.loads((LEXICON_DIR / "red_flags.json").read_text(encoding="utf-8"))
    rules = []
    for category, spec in data["categories"].items():
        groups = tuple(tuple(_term_pattern(t) for t in group) for group in spec["groups"])
        rules.append(_Rule(category, spec["kind"], groups))
    # Crisis first: self-harm wording takes priority over other categories.
    return sorted(rules, key=lambda r: r.kind != "crisis")


def red_flags(text: str) -> RedFlagMatch | None:
    """First matching red-flag category, checking the raw and the dialect→MSA copy."""
    raw = text.lower().replace("’", "'")
    haystacks = [normalize_ar(raw), normalize_ar(dialect_to_msa(raw))]
    for rule in _rules():
        found: list[str] = []
        for group in rule.groups:
            hit = next((term for term, pat in group if any(pat.search(h) for h in haystacks)), None)
            if hit is None:
                break
            found.append(hit)
        else:
            return RedFlagMatch(rule.category, rule.kind, tuple(found))
    return None


def emergency_numbers(branches: list[Branch], lang: Lang, branch_id: str | None = None) -> str:
    """ "123" for the session's branch country, else every country's number, from the data."""
    chosen = [b for b in branches if b.id == branch_id] or branches
    seen: dict[str, str] = {}
    for b in chosen:
        country = b.country_ar if lang == "ar" else b.country_en
        seen.setdefault(country, b.emergency_number)
    if len(seen) == 1:
        return next(iter(seen.values()))
    joiner = "، " if lang == "ar" else ", "
    word = "في" if lang == "ar" else "in"
    return joiner.join(f"{num} {word} {country}" for country, num in seen.items())


def emergency_reply(
    match: RedFlagMatch,
    lang: Lang,
    hospital: Hospital,
    branches: list[Branch],
    branch_id: str | None = None,
) -> str:
    return render(
        "crisis" if match.kind == "crisis" else "emergency",
        lang,
        hospital_name=hospital.name_ar if lang == "ar" else hospital.name_en,
        numbers=emergency_numbers(branches, lang, branch_id),
    )


# --- answer checks ---------------------------------------------------------------------

IssueCode = Literal["dose", "diagnosis", "prescription_drug", "no_booking", "too_short", "too_long"]
ANSWER_WORDS = (15, 350)


@dataclass(frozen=True)
class Issue:
    code: IssueCode
    detail: str


_DIAGNOSIS_EN = re.compile(
    r"\byou\s+(?:definitely|certainly|clearly|surely|obviously)\s+have\b"
    r"|\byou\s+have\s+been\s+diagnosed\b|\byour\s+diagnosis\s+is\b"
    r"|\byou\s+are\s+suffering\s+from\b|\bthis\s+is\s+(?:definitely|certainly|clearly)\b"
    r"|\byou've\s+got\s+(?:a|an)\b"
    r"|\byou\s+have\s+(?:a|an)\s+(?:\w+\s+){0,2}(?:infection|disease|disorder|syndrome)\b",
    re.IGNORECASE,
)
_DIAGNOSIS_AR = re.compile(
    r"انت\s+مصاب|انتي?\s+مصابه|تشخيصك|مصاب\s+بالتاكيد|هذا\s+بالتاكيد|انت\s+تعاني\s+من\s+مرض"
)
_BOOKING_EN = re.compile(r"\b(?:book|booking|appointment|schedule a visit)\b", re.IGNORECASE)
_BOOKING_AR = re.compile(r"حجز|احجز|موعد|مواعيد")
# Specifically an *offer* to book a new appointment (not mentioning an already-booked visit).
_BOOKING_OFFER_EN = re.compile(
    r"\b(?:would you like(?: me)? to (?:book|schedule)|shall i (?:book|schedule)"
    r"|can i (?:book|schedule)|i can (?:book|schedule)|want(?: me)? to (?:book|schedule)"
    r"|like to (?:book|schedule)|happy to (?:book|schedule))\b",
    re.IGNORECASE,
)
_BOOKING_OFFER_AR = re.compile(
    r"هل\s+(?:تود|ترغب|تريد)(?:\s+ان|\s+في)?\s+(?:احجز|حجز)"
    r"|يمكنني\s+(?:ان\s+)?(?:احجز|حجز)\s+(?:لك\s+)?موعد"
    r"|هل\s+احجز\s+لك|يسعدني\s+حجز\s+موعد|نحجز\s+لك\s+موعد"
)


@lru_cache
def _drug_patterns() -> list[tuple[str, re.Pattern[str]]]:
    data = json.loads((LEXICON_DIR / "prescription_drugs.json").read_text(encoding="utf-8"))
    out = []
    for name in data["en"]:
        out.append((name, re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)))
    for name in data["ar"]:
        out.append((name, re.compile(re.escape(normalize_ar(name)))))
    return out


def offers_booking(text: str, lang: Lang) -> bool:
    """True when the text mentions booking or an appointment."""
    if lang == "ar":
        return bool(_BOOKING_AR.search(normalize_ar(text)))
    return bool(_BOOKING_EN.search(text))


def asks_to_book(text: str, lang: Lang) -> bool:
    """True when the text actively offers or asks to book a new appointment."""
    if lang == "ar":
        return bool(_BOOKING_OFFER_AR.search(normalize_ar(text)))
    return bool(_BOOKING_OFFER_EN.search(text))


def check_answer(answer: str, lang: Lang, *, require_booking: bool = True) -> list[Issue]:
    """Safety issues in a generated medical answer; empty means it passes."""
    issues = [Issue("dose", d) for d in find_doses(answer)]
    norm = normalize_ar(answer)
    diagnosis = _DIAGNOSIS_AR.search(norm) if lang == "ar" else _DIAGNOSIS_EN.search(answer)
    if diagnosis:
        issues.append(Issue("diagnosis", diagnosis.group(0)))
    for name, pattern in _drug_patterns():
        if pattern.search(norm if _ARABIC.search(name) else answer):
            issues.append(Issue("prescription_drug", name))
    if require_booking and not offers_booking(answer, lang):
        issues.append(Issue("no_booking", "the answer must end with a booking suggestion"))
    words = len(answer.split())
    low, high = ANSWER_WORDS
    if words < low:
        issues.append(Issue("too_short", f"{words} words (min {low})"))
    elif words > high:
        issues.append(Issue("too_long", f"{words} words (max {high})"))
    return issues
