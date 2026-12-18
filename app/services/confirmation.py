"""Yes / no answers to the assistant's confirm questions, detected by code (no LLM).

Only a short reply counts ("yes", "أيوه تمام", "no thanks", "لا مش ده"): a longer message
says something new and goes through the router as usual.
"""

import re
from typing import Literal

from app.services.language import normalize_ar

MAX_EXTRA_WORDS = 3  # words allowed after the yes / no ("yes please book it")

_YES = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "correct", "right", "exactly",
    "confirm", "confirmed", "definitely", "absolutely", "y",
    "نعم", "ايوه", "ايوا", "ايو", "اه", "ايه", "اكيد", "تمام", "صح", "صحيح", "موافق",
    "ماشي", "طبعا", "اوكي", "اوك", "بالضبط", "هو", "هي", "يب", "اجل", "بلى", "حسنا",
}  # fmt: skip
_NO = {
    "no", "nope", "nah", "not", "dont", "never", "n",
    "لا", "لاء", "لأ", "مش", "ليس", "لست", "كلا", "غلط", "خطا", "مو", "لسه",
}  # fmt: skip
_PHRASES_NO = ("not him", "not her", "not that", "مش هو", "مش هي", "مش ده", "مش دي", "مش عايز")
_PUNCT = re.compile(r"[^\w\s]")

Answer = Literal["yes", "no"]


def _tokens(text: str) -> list[str]:
    return _PUNCT.sub(" ", normalize_ar(text.lower().replace("'", ""))).split()


def yes_no(text: str) -> Answer | None:
    tokens = _tokens(text)
    if not tokens or len(tokens) > 1 + MAX_EXTRA_WORDS:
        return None
    joined = " ".join(tokens)
    if tokens[0] in _NO or any(p in joined for p in _PHRASES_NO):
        return "no"
    if tokens[0] in _YES:
        return "yes"
    return None
