"""Resolve user-written names (as the router extracted them) to hospital records.

normalize → exact name/alias → rapidfuzz ≥ 85 on English and Arabic forms. Doctors shown in
the previous turn (`candidates`) are tried first, including ordinals such as "the second one".
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from rapidfuzz import fuzz

from app.domain.hospital import Branch, Doctor, Specialty
from app.domain.session import Candidate
from app.infrastructure.db.base import HospitalReader
from app.services.language import normalize_ar

MatchKind = Literal["exact", "fuzzy", "ambiguous", "none"]
THRESHOLD = 85
CLEAR_LEAD = 10  # a fuzzy winner must beat the runner-up by this much

_PUNCT = re.compile(r"[^\w\s]")
_DOCTOR_WORDS = {"dr", "doctor", "doc", "prof", "professor", "د", "دكتور", "دكتوره",
                 "الدكتور", "الدكتوره", "طبيب", "طبيبه", "الطبيب", "الطبيبه", "استشاري",
                 "استشاريه"}  # fmt: skip
_BRANCH_WORDS = {"branch", "the", "in", "at", "city", "dms", "medical", "group", "hospital",
                 "فرع", "في", "مدينه", "مستشفى", "مجموعه", "دي", "ام", "اس"}  # fmt: skip
# Filler around a specialty ("the neurologists", "قسم الباطنة"); dropped from query and keys.
_SPECIALTY_WORDS = {"the", "a", "an", "of", "in", "at", "for", "department", "clinic",
                    "specialty", "speciality", "specialist", "specialists", "doctor", "doctors",
                    "dr", "قسم", "عياده", "تخصص", "دكتور", "دكاتره", "طبيب", "اطباء",
                    "اخصائي", "استشاري"}  # fmt: skip
_ORDINALS = {
    0: {"first", "1st", "الاول", "اول", "الاولى"},
    1: {"second", "2nd", "الثاني", "التاني", "ثاني", "تاني", "الثانيه", "التانيه"},
    2: {"third", "3rd", "الثالث", "التالت", "ثالث", "الثالثه", "التالته"},
    -1: {"last", "الاخير", "الاخيره", "اخر"},
}
# Demonstrative references to the single doctor just shown ("الدكتور ده", "this doctor", "him").
_DEMONSTRATIVES = {
    "this", "that", "the", "one", "him", "her", "them",
    "ده", "دي", "دا", "ديه", "هذا", "هذه", "ذلك", "تلك", "هو", "هي", "معه", "معاه", "معاها",
}  # fmt: skip


@dataclass(frozen=True)
class Match[T]:
    kind: MatchKind
    items: list[T] = field(default_factory=list)

    @property
    def one(self) -> T | None:
        return self.items[0] if self.kind in ("exact", "fuzzy") and self.items else None


def strip_al(token: str) -> str:
    return token[2:] if token.startswith("ال") and len(token) > 3 else token


def clean(text: str, drop: set[str] = frozenset()) -> str:
    text = _PUNCT.sub(" ", normalize_ar(text.lower()))
    tokens = [t for t in text.split() if t not in drop]
    # Arabic prepositions attached to a name: "بالقاهره" → "القاهره".
    tokens = [t[1:] if t[:1] in "بل" and t[1:3] == "ال" and len(t) > 4 else t for t in tokens]
    return " ".join(strip_al(t) for t in tokens)


def _score(query: str, key: str) -> float:
    """Best of whole-string token-set ratio and per-token matching (handles "sara" ≈ "sarah")."""
    if not query or not key:
        return 0.0
    whole = fuzz.token_set_ratio(query, key)
    key_tokens = key.split()
    per_token = sum(max(fuzz.ratio(q, k) for k in key_tokens) for q in query.split())
    return max(whole, per_token / len(query.split()))


def _match[T](
    query: str,
    items: list[T],
    keys_of: Callable[[T], set[str]],
    exact_of: Callable[[T], set[str]] | None = None,
) -> Match[T]:
    if not query or not items:
        return Match("none")
    exact_of = exact_of or keys_of
    exact = [it for it in items if query in exact_of(it)]
    if exact:
        return Match("exact" if len(exact) == 1 else "ambiguous", exact)

    scored = sorted(
        ((max(_score(query, k) for k in keys_of(it)), i) for i, it in enumerate(items)),
        reverse=True,
    )
    good = [(s, i) for s, i in scored if s >= THRESHOLD]
    if not good:
        prefix = [it for it in items if len(query) >= 4 and any(k.startswith(query)
                  for k in keys_of(it))]  # fmt: skip
        return Match("fuzzy", prefix) if len(prefix) == 1 else Match("none")
    if len(good) == 1 or good[0][0] - good[1][0] >= CLEAR_LEAD:
        return Match("fuzzy", [items[good[0][1]]])
    return Match("ambiguous", [items[i] for _, i in good])


def _branch_keys(b: Branch) -> set[str]:
    raw = [b.id, b.city_en, b.city_ar, b.name_en, b.name_ar]
    return {k for k in (clean(r, _BRANCH_WORDS) for r in raw) if k}


def _singular(token: str) -> str:
    """English plural → singular for matching ("neurologists" → "neurologist")."""
    if not token.isascii() or len(token) <= 4 or token.endswith("ss"):
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    return token[:-1] if token.endswith("s") else token


def clean_specialty(text: str) -> str:
    return " ".join(_singular(t) for t in clean(text, _SPECIALTY_WORDS).split())


def _specialty_keys(s: Specialty) -> set[str]:
    raw = [s.id, s.name_en, s.name_ar, *s.aliases_en, *s.aliases_ar]
    return {k for k in (clean_specialty(r) for r in raw) if k}


def _doctor_full(d: Doctor) -> set[str]:
    return {clean(d.name_en, _DOCTOR_WORDS), clean(d.name_ar, _DOCTOR_WORDS)}


def _doctor_exact(d: Doctor) -> set[str]:
    """Full names plus first and family names on their own ("sarah", "حسن")."""
    keys = set(_doctor_full(d))
    for full in list(keys):
        parts = full.split()
        if len(parts) > 1:
            keys.update({parts[0], " ".join(parts[1:])})
    return keys


def _ordinal(text: str) -> int | None:
    tokens = set(clean(text).split()) | set(normalize_ar(text.lower()).split())
    for index, words in _ORDINALS.items():
        if tokens & words:
            return index
    return None


class Resolver:
    def __init__(self, repo: HospitalReader) -> None:
        self.repo = repo

    def resolve_branch(self, text: str | None) -> Match[Branch]:
        query = clean(text or "", _BRANCH_WORDS)
        return _match(query, self.repo.list_branches(), _branch_keys)

    def resolve_specialty(self, text: str | None) -> Match[Specialty]:
        """Searches every specialty; callers check `branch_offers` to explain a mismatch."""
        return _match(clean_specialty(text or ""), self.repo.list_specialties(), _specialty_keys)

    def is_full_name(self, text: str | None, doctor: Doctor) -> bool:
        """The user wrote the doctor's whole name (title words aside), not a part of it."""
        return clean(text or "", _DOCTOR_WORDS) in _doctor_full(doctor)

    def resolve_doctor(
        self,
        text: str | None,
        candidates: list[Candidate] | None = None,
        branch_id: str | None = None,
        specialty_id: str | None = None,
    ) -> Match[Doctor]:
        query = clean(text or "", _DOCTOR_WORDS)
        if candidates:
            shown = [d for c in candidates if (d := self.repo.get_doctor(c.doctor_id))]
            index = _ordinal(text or "")
            if index is not None and shown and -len(shown) <= index < len(shown):
                return Match("exact", [shown[index]])
            if len(shown) == 1 and (not query or set(query.split()) <= _DEMONSTRATIVES):
                return Match("exact", [shown[0]])
            found = _match(query, shown, _doctor_full, _doctor_exact)
            if found.kind != "none":
                return found
        pool = self.repo.list_doctors(branch_id=branch_id, specialty_id=specialty_id)
        return _match(query, pool, _doctor_full, _doctor_exact)
