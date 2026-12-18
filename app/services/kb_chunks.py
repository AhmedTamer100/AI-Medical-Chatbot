"""Turn KB entries into Markdown chunks for indexing (ARCHITECTURE.md §7).

One chunk per entry and language. An entry over `max_tokens` is split by section: sections
are packed in order into chunks, and every later chunk starts with the entry title plus the
last ~`overlap_tokens` of the previous chunk, so no chunk loses its context.
"""

import hashlib
from collections.abc import Callable

from app.domain.knowledge import KBEntry, KBSection
from app.infrastructure.vectorstore.base import Chunk, Metadata

TokenCounter = Callable[[str], int]

MAX_TOKENS = 600
OVERLAP_TOKENS = 80

HEADINGS: dict[str, dict[str, str]] = {
    "en": {
        "symptoms": "Symptoms",
        "possible_causes": "Possible causes",
        "self_care": "Self-care",
        "red_flags": "Warning signs: seek urgent care",
        "when_to_see_doctor": "When to see a doctor",
    },
    "ar": {
        "symptoms": "الأعراض",
        "possible_causes": "الأسباب المحتملة",
        "self_care": "العناية الذاتية",
        "red_flags": "علامات تستدعي رعاية عاجلة",
        "when_to_see_doctor": "متى تراجع الطبيب",
    },
}


def render_sections(section: KBSection, lang: str) -> list[tuple[str, str]]:
    """(section name, Markdown) pairs in reading order; the first one carries the summary."""
    h = HEADINGS[lang]
    parts = [("summary", section.summary)]
    for name in ("symptoms", "possible_causes", "self_care", "red_flags"):
        items = "\n".join(f"- {item}" for item in getattr(section, name))
        parts.append((name, f"## {h[name]}\n{items}"))
    parts.append(
        ("when_to_see_doctor", f"## {h['when_to_see_doctor']}\n{section.when_to_see_doctor}")
    )
    return parts


def _tail(text: str, max_tokens: int, count: TokenCounter) -> str:
    """The longest word-aligned ending of `text` that fits in `max_tokens`."""
    words = text.split()
    lo, hi = 0, len(words)  # binary search on the start index
    while lo < hi:
        mid = (lo + hi) // 2
        if count(" ".join(words[mid:])) <= max_tokens:
            hi = mid
        else:
            lo = mid + 1
    return " ".join(words[lo:])


def _pack(
    title_line: str,
    parts: list[tuple[str, str]],
    count: TokenCounter,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[list[str], str]]:
    """Group sections into chunks of at most ~max_tokens. Returns (section names, text)."""
    chunks: list[tuple[list[str], str]] = []
    names: list[str] = []
    body: list[str] = []
    prefix = title_line
    for name, md in parts:
        candidate = "\n\n".join([prefix, *body, md])
        if body and count(candidate) > max_tokens:
            text = "\n\n".join([prefix, *body])
            chunks.append((names, text))
            overlap = _tail("\n\n".join(body), overlap_tokens, count)
            prefix = f"{title_line}\n\n…{overlap}" if overlap else title_line
            names, body = [], []
        names.append(name)
        body.append(md)
    chunks.append((names, "\n\n".join([prefix, *body])))
    return chunks


def content_hash(text: str, model_name: str, meta: str = "") -> str:
    """Changes when the chunk text, its metadata (`meta`) or the embedding model changes, so
    an incremental ingest also picks up a metadata-only edit such as new specialty IDs."""
    return hashlib.sha256(f"{model_name}\n{meta}\n{text}".encode()).hexdigest()[:16]


def entry_chunks(
    entry: KBEntry,
    count: TokenCounter,
    model_name: str,
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    out: list[Chunk] = []
    for lang in ("en", "ar"):
        section: KBSection = getattr(entry, lang)
        title_line = f"# {section.title}"
        parts = render_sections(section, lang)
        whole = "\n\n".join([title_line, *(md for _, md in parts)])
        if count(whole) <= max_tokens:
            packed = [(["all"], whole)]
        else:
            packed = _pack(title_line, parts, count, max_tokens, overlap_tokens)
        for n, (names, text) in enumerate(packed):
            meta: Metadata = {
                "entry_id": entry.id,
                "lang": lang,
                "title": section.title,
                "section": ",".join(names),
                "specialty_ids": ",".join(entry.specialty_ids),
                "urgency": entry.urgency,
                "review_status": entry.review_status,
                "source_note": entry.source_note,
            }
            meta["content_hash"] = content_hash(
                text, model_name, "|".join(f"{k}={v}" for k, v in sorted(meta.items()))
            )
            out.append(Chunk(id=f"{entry.id}:{lang}:{n}", text=text, metadata=meta))
    return out
