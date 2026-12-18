"""Resolve a place the user named to branches (`data/lexicons/locations.json`, no LLM).

- a branch city ("القاهرة", "Alex")            → that branch
- a district of a branch city ("مدينة نصر")    → that branch
- a country ("مصر", "KSA")                     → every branch in that country
- a known city without a branch ("أبوظبي")      → its country, flagged `no_branch_in_city`
- a typo of one of these ("الجيرة", "Riyad")   → the place, when exactly one name is one
  letter away; a looser single match is only a suggestion ("هل تقصد الجيزة؟")
- anything else ("Tokyo")                      → None (the caller shows valid options)

Branch and country names shown to the user come from the hospital data.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from app.domain.hospital import Branch
from app.infrastructure.db.base import HospitalReader
from app.services.actions.lexicon import PhraseIndex
from app.services.actions.resolver import Resolver
from app.services.language import LEXICON_DIR

PlaceKind = Literal["branch", "district", "country", "city"]
FUZZY = 88  # rapidfuzz ratio for a misspelt place name ("Riyad", "Jedah")
SUGGEST = 75  # a looser match is only offered as "did you mean …?"
MIN_TYPO_LEN = 4  # words shorter than this are never matched with a typo ("جده" ≠ "جدة")
# Words around a place name: "in Cairo", "فرع القاهرة", "وفي جدة".
_FILLER = frozenset({"in", "at", "the", "branch", "near", "city", "of", "please", "فرع", "في",
                     "وفي", "ففي", "عند", "بفرع", "منطقه", "محافظه", "دوله", "بلد"})  # fmt: skip


@dataclass(frozen=True)
class _Entry:
    kind: PlaceKind
    branch_ids: tuple[str, ...]
    city_en: str | None = None
    city_ar: str | None = None


@dataclass(frozen=True)
class Place:
    kind: PlaceKind
    branches: list[Branch]  # dataset order; one for branch / district
    requested: str  # the user's words (or the branch city for a remembered branch)
    city_en: str | None = None  # a city without a branch
    city_ar: str | None = None

    @property
    def scope(self) -> Literal["branch", "country"]:
        return "branch" if self.kind in ("branch", "district") else "country"

    @property
    def country_en(self) -> str:
        return self.branches[0].country_en

    @property
    def country_ar(self) -> str:
        return self.branches[0].country_ar

    @property
    def no_branch_in_city(self) -> bool:
        return self.kind == "city"

    @property
    def branch(self) -> Branch | None:
        return self.branches[0] if self.scope == "branch" else None


@lru_cache
def _index() -> PhraseIndex[_Entry]:
    data = json.loads((LEXICON_DIR / "locations.json").read_text(encoding="utf-8"))
    phrases: list[tuple[str, _Entry]] = []
    for bid, aliases in data["branches"].items():
        phrases += [(a, _Entry("branch", (bid,))) for a in aliases]
    for bid, aliases in data["districts"].items():
        phrases += [(a, _Entry("district", (bid,))) for a in aliases]
    for country in data["countries"].values():
        ids = tuple(country["branches"])
        phrases += [(a, _Entry("country", ids)) for a in country["aliases"]]
        for city in country["cities"]:
            entry = _Entry("city", ids, city["en"], city["ar"])
            phrases += [(a, entry) for a in city["aliases"]]
    return PhraseIndex(phrases, drop=_FILLER)


def lexicon_branch_ids() -> set[str]:
    """Every branch ID the lexicon refers to (tests check they exist)."""
    return {b for _, e in _index().phrases for b in e.branch_ids}


class PlaceResolver:
    def __init__(self, repo: HospitalReader, resolver: Resolver) -> None:
        self.repo = repo
        self.resolver = resolver

    def resolve(self, text: str | None) -> Place | None:
        """The place the text names; a typo counts only when one place is one letter away."""
        if not text or not text.strip():
            return None
        index = _index()
        hits = index.find_all(text)
        entry = hits[0].value if hits else _typo(text, index, max_edits=1, ratio=FUZZY)
        if entry is not None:
            return self._place(entry, text.strip())
        branch = self.resolver.resolve_branch(text).one  # names in the hospital data
        return Place("branch", [branch], text.strip()) if branch else None

    def mentioned(self, text: str | None) -> str | None:
        """The words of the first place named anywhere in a sentence (fallback router)."""
        index = _index()
        hits = index.find_all(text or "")
        if not hits:
            return None
        tokens = index.tokens(text or "")
        return " ".join(tokens[hits[0].start : hits[0].start + hits[0].length])

    def suggest(self, text: str | None) -> Place | None:
        """A likely place for words that `resolve` rejected, to ask "did you mean …?"."""
        if not text or not text.strip():
            return None
        entry = _typo(text, _index(), max_edits=2, ratio=SUGGEST)
        return self._place(entry, text.strip()) if entry else None

    def for_branch(self, branch_id: str) -> Place | None:
        b = self.repo.get_branch(branch_id)
        return Place("branch", [b], b.city_en) if b else None

    def for_country(self, country_en: str) -> Place | None:
        branches = [b for b in self.repo.list_branches() if b.country_en == country_en]
        return Place("country", branches, country_en) if branches else None

    def _place(self, entry: _Entry, requested: str) -> Place | None:
        wanted = set(entry.branch_ids)
        branches = [b for b in self.repo.list_branches() if b.id in wanted]
        if not branches:
            return None
        return Place(entry.kind, branches, requested, entry.city_en, entry.city_ar)


# Arabic letters that differ only by dots → one shape. A misplaced dot is the commonest
# Arabic typo ("الجيرة" for "الجيزة"), so a word whose dotless shape equals a place name's
# beats other names that are one letter away ("ديرة", "الفجيرة").
_DOTLESS = str.maketrans("جخزذشضظغقبتثنيى", "ححردسصطعفٮٮٮٮٮٮ")
_KIND_ORDER: dict[PlaceKind, int] = {"branch": 0, "country": 1, "district": 2, "city": 3}


def _typo(text: str, index: PhraseIndex[_Entry], max_edits: int, ratio: int) -> _Entry | None:
    """The one place closest to a misspelt word, or None when none or several are closest.

    Cost per place name: 0 when only dots differ, else the letter edit distance (at most
    `max_edits`); a whole-text similarity of `ratio` or more costs 1.
    """
    tokens = [t for t in index.tokens(text) if len(t) >= MIN_TYPO_LEN]
    costs: dict[_Entry, int] = {}

    def offer(entry: _Entry, cost: int) -> None:
        costs[entry] = min(cost, costs.get(entry, cost))

    for phrase, entry in index.phrases:
        name = phrase[0]
        if len(phrase) != 1 or len(name) < MIN_TYPO_LEN:
            continue
        for t in tokens:
            if t.translate(_DOTLESS) == name.translate(_DOTLESS):
                offer(entry, 0)
            elif (d := Levenshtein.distance(t, name)) <= max_edits:
                offer(entry, d)
    query = " ".join(index.tokens(text))
    if len(query) >= MIN_TYPO_LEN:
        for phrase, entry in index.phrases:
            if fuzz.ratio(query, " ".join(phrase)) >= ratio:
                offer(entry, 1)
    if not costs:
        return None
    best = min(costs.values())
    closest = [e for e, c in costs.items() if c == best]
    if len({e.branch_ids for e in closest}) != 1:  # different places are equally close
        return None
    return min(closest, key=lambda e: _KIND_ORDER[e.kind])
