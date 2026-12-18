"""Language helpers: detection, Arabic normalization, dialect → MSA, dialect markers.

Detection is code only (Arabic-letter ratio), never an LLM call. Franco-Arabic is not
supported: Latin-letter text is treated as English.
"""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

LEXICON_DIR = Path(__file__).resolve().parents[2] / "data" / "lexicons"

Lang = Literal["ar", "en"]
AR_RATIO_THRESHOLD = 0.3

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ALEF_FORMS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
# A token boundary that treats Arabic letters as word characters (Python's \b does too, but
# Arabic prefixes such as و/ف/ب are attached; we only match whole tokens).
_AR_WORD = r"[ء-ي٠-٩\w]"


def normalize_ar(text: str) -> str:
    """Search copy only (never shown to users): strip diacritics/tatweel, unify letter forms."""
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    return text.translate(_ALEF_FORMS)


@lru_cache
def _marker_patterns() -> list[tuple[str, re.Pattern[str]]]:
    data = json.loads((LEXICON_DIR / "dialect_markers.json").read_text(encoding="utf-8"))
    markers = sorted(
        {normalize_ar(w) for key, words in data.items() if not key.startswith("_") for w in words},
        key=len,
        reverse=True,
    )
    return [(m, re.compile(rf"(?<!{_AR_WORD}){re.escape(m)}(?!{_AR_WORD})")) for m in markers]


def dialect_markers(text: str) -> list[str]:
    """Dialect words found in `text` (normalized forms), in lexicon order, without duplicates."""
    norm = normalize_ar(text)
    return [marker for marker, pattern in _marker_patterns() if pattern.search(norm)]


def is_msa(text: str) -> bool:
    return not dialect_markers(text)


# --- detection -------------------------------------------------------------------------

_AR_LETTER = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u06FA-\u06FF]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")


def arabic_ratio(text: str) -> float:
    """Arabic letters / all letters (Arabic + Latin). 0.0 when there are no letters."""
    ar = len(_AR_LETTER.findall(text))
    total = ar + len(_LATIN_LETTER.findall(text))
    return ar / total if total else 0.0


def detect(text: str, fallback: Lang = "en") -> Lang:
    """`ar` when at least 30% of the letters are Arabic; `fallback` when there are none."""
    if not _AR_LETTER.search(text) and not _LATIN_LETTER.search(text):
        return fallback
    return "ar" if arabic_ratio(text) >= AR_RATIO_THRESHOLD else "en"


_ASK_EN = re.compile(
    r"\b(?:answer|reply|respond|speak|talk|write)(?:\s+to\s+me)?\s+in\s+english\b"
    r"|\bin\s+english\s*,?\s*please\b|\benglish\s+please\b",
    re.IGNORECASE,
)
_ASK_AR_EN = re.compile(
    r"\b(?:answer|reply|respond|speak|talk|write)(?:\s+to\s+me)?\s+in\s+arabic\b"
    r"|\bin\s+arabic\s*,?\s*please\b|\barabic\s+please\b",
    re.IGNORECASE,
)
# Normalized Arabic forms (see normalize_ar): ة→ه, إ/أ→ا.
_ASK_EN_AR = re.compile(r"بالانجليزي|بالانجليزيه|بالانكليزي|باللغه الانجليزيه|بالانجلش|انجلش")
_ASK_AR_AR = re.compile(r"بالعربي|بالعربيه|باللغه العربيه")


def requested_language(text: str) -> Lang | None:
    """An explicit request such as "answer in English" or "رد بالعربي", else None."""
    norm = normalize_ar(text)
    if _ASK_EN.search(text) or _ASK_EN_AR.search(norm):
        return "en"
    if _ASK_AR_EN.search(text) or _ASK_AR_AR.search(norm):
        return "ar"
    return None


# --- dialect → MSA ---------------------------------------------------------------------

_VARIANTS = {"ا": "[اأإآٱ]", "أ": "[اأإآ]", "إ": "[اأإ]", "آ": "[اآ]",
             "ي": "[يى]", "ى": "[يى]", "ه": "[هة]", "ة": "[هة]"}  # fmt: skip
_AR_LETTERS = r"\u0621-\u064A"


def _variant_regex(word: str) -> str:
    return "".join(_VARIANTS.get(ch, re.escape(ch)) for ch in word)


@lru_cache
def _dialect_rules() -> list[tuple[re.Pattern[str], str]]:
    data = json.loads((LEXICON_DIR / "dialect_to_msa.json").read_text(encoding="utf-8"))
    pairs: dict[str, str] = {}
    for key, mapping in data.items():
        if not key.startswith("_"):
            pairs.update(mapping)
    rules = []
    for src in sorted(pairs, key=len, reverse=True):  # longest phrases first
        pattern = rf"(?<![{_AR_LETTERS}\w])([وف]?){_variant_regex(src)}(?![{_AR_LETTERS}\w])"
        rules.append((re.compile(pattern), pairs[src]))
    return rules


def dialect_to_msa(text: str) -> str:
    """Replace known dialect words with MSA equivalents (for routing and retrieval only)."""
    result = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    for pattern, target in _dialect_rules():
        result = pattern.sub(lambda m, t=target: m.group(1) + t, result)
    return re.sub(r"\s{2,}", " ", result).strip()
