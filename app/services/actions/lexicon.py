"""Whole-word phrase lookup over a lexicon (symptoms, places).

Text and phrases go through the resolver's `clean()` (lowercase, normalize_ar, punctuation
removed, a leading ال dropped). A token may also carry one attached و/ف/ب/ل ("وبكح",
"والقاهرة"). Overlapping matches keep the longest phrase, so "مصر الجديدة" beats "مصر".
"""

from dataclasses import dataclass

from app.services.actions.resolver import clean, strip_al

_ATTACHED = "وفبل"


@dataclass(frozen=True)
class PhraseHit[T]:
    start: int  # token index in the cleaned text
    length: int  # tokens
    value: T


def _forms(token: str) -> set[str]:
    forms = {token}
    if len(token) > 2 and token[0] in _ATTACHED:
        forms.add(strip_al(token[1:]))
    return forms


class PhraseIndex[T]:
    """`drop`: filler words removed from both the phrases and the text ("in", "فرع")."""

    def __init__(self, phrases: list[tuple[str, T]], drop: frozenset[str] = frozenset()) -> None:
        self.drop = drop
        keyed = {tuple(clean(p, drop).split()): v for p, v in phrases}
        keyed.pop((), None)
        # Longest phrases first, so a longer phrase claims its tokens before a shorter one.
        self.phrases = sorted(keyed.items(), key=lambda kv: len(kv[0]), reverse=True)

    def tokens(self, text: str) -> list[str]:
        return clean(text or "", self.drop).split()

    def find_all(self, text: str) -> list[PhraseHit[T]]:
        """Non-overlapping hits, longest phrase first, returned in text order."""
        tokens = [_forms(t) for t in self.tokens(text)]
        used = [False] * len(tokens)
        hits: list[PhraseHit[T]] = []
        for phrase, value in self.phrases:
            n = len(phrase)
            for i in range(len(tokens) - n + 1):
                if any(used[i : i + n]):
                    continue
                if all(phrase[j] in tokens[i + j] for j in range(n)):
                    hits.append(PhraseHit(i, n, value))
                    used[i : i + n] = [True] * n
        return sorted(hits, key=lambda h: h.start)

    def exact(self, text: str) -> T | None:
        """The value whose phrase is the whole (cleaned) text, if any."""
        wanted = tuple(self.tokens(text))
        return next((v for p, v in self.phrases if p == wanted), None)
