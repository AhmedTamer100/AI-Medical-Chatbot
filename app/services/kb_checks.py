"""Code checks for generated KB entries (IMPLEMENTATION_PLAN.md §2.2)."""

import re

from app.domain.knowledge import KBContent, KBSection, KBTopic
from app.services.language import dialect_markers

_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
DOSE_PATTERNS = [
    re.compile(r"\d+(?:\.\d+)?\s?(?:mg|mcg|µg|ml|g\b|iu\b|ملغ|مجم|ملجم|مل\b|ملل)", re.IGNORECASE),
    re.compile(
        r"\d+\s?(?:tablets?|pills?|capsules?|drops?|puffs?|حبة|حبات|حبوب|أقراص|قرص|كبسولة|كبسولات|نقط|بخة|بخات)",
        re.IGNORECASE,
    ),
]
_ARABIC_LETTER = re.compile(r"[ء-ي]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")

LIST_FIELDS = ("symptoms", "possible_causes", "self_care", "red_flags")
MIN_ITEMS, MAX_ITEMS = 2, 6
MAX_ITEM_WORDS = 30
WORD_RANGE = {"en": (180, 520), "ar": (140, 520)}


def _texts(section: KBSection) -> list[str]:
    out = [section.title, section.summary, section.when_to_see_doctor]
    for field in LIST_FIELDS:
        out.extend(getattr(section, field))
    return out


def find_doses(text: str) -> list[str]:
    text = text.translate(_ARABIC_INDIC)
    return [m.group(0) for p in DOSE_PATTERNS for m in p.finditer(text)]


def check_kb_content(content: KBContent, topic: KBTopic) -> list[str]:
    """Return a list of human-readable issues; empty means the entry passes."""
    issues: list[str] = []

    extra = sorted(set(content.specialty_ids) - set(topic.specialty_ids))
    if extra:
        issues.append(f"specialty_ids {extra} are not allowed; use only {topic.specialty_ids}")
    if not content.specialty_ids:
        issues.append("specialty_ids is empty")

    for lang in ("en", "ar"):
        section: KBSection = getattr(content, lang)
        texts = _texts(section)

        if not section.red_flags:
            issues.append(f"{lang}.red_flags is empty")
        for field in LIST_FIELDS:
            items = getattr(section, field)
            if not MIN_ITEMS <= len(items) <= MAX_ITEMS:
                issues.append(
                    f"{lang}.{field} has {len(items)} items (need {MIN_ITEMS}-{MAX_ITEMS})"
                )
            long_items = [i for i in items if len(i.split()) > MAX_ITEM_WORDS]
            if long_items:
                issues.append(f"{lang}.{field} has items over {MAX_ITEM_WORDS} words")

        words = sum(len(t.split()) for t in texts)
        lo, hi = WORD_RANGE[lang]
        if not lo <= words <= hi:
            issues.append(f"{lang} has {words} words (need {lo}-{hi})")

        doses = [d for t in texts for d in find_doses(t)]
        if doses:
            issues.append(
                f"{lang} contains dose-like text {doses[:3]}; remove all doses/quantities"
            )

        joined = " ".join(texts)
        if lang == "ar":
            markers = dialect_markers(joined)
            if markers:
                issues.append(f"ar contains dialect words {markers}; use Modern Standard Arabic")
            ar, lat = len(_ARABIC_LETTER.findall(joined)), len(_LATIN_LETTER.findall(joined))
            if ar < 0.9 * (ar + lat):
                issues.append("ar fields contain too much Latin text; write them in Arabic")
        elif _ARABIC_LETTER.search(joined):
            issues.append("en fields contain Arabic text")

    return issues
