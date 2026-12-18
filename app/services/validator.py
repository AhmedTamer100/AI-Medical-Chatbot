"""Checks a medical answer before it reaches the user (ARCHITECTURE.md §6, plan §5.3).

`problems()` returns the real failures (language, dialect, safety, a service the hospital
does not offer, an ungrounded answer that runs long) that need one regeneration.
`finalize()` applies the cheap fixes in code: specialty and source IDs limited to what was
retrieved, Markdown removed, the "not in our medical guide" line when nothing was retrieved,
a booking offer naming an offered specialty and the hospital (the model's own wording is kept
when it does; the template is added only when it does not), and the disclaimer on the first
medical answer of a conversation.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.domain.hospital import Hospital, Specialty
from app.domain.medical import MedicalAnswer
from app.domain.responses import ActionResponse, AnswerResponse
from app.infrastructure.db.base import HospitalReader
from app.services.language import Lang, arabic_ratio, dialect_markers, normalize_ar
from app.services.retrieval import RetrievedEntry
from app.services.safety import asks_to_book, check_answer, offers_booking
from app.services.templates import render

UNOFFERED_PATH = Path("data/lexicons/unoffered_services.json")
MIN_AR_RATIO = 0.85  # Arabic answers may keep an English term in brackets
MAX_EN_RATIO = 0.02
TARGET_WORDS = (60, 140)  # what the prompt asks for; check_answer keeps the hard limits
# Longer than this needs a regeneration (the prompt asks for 60-120 words, Arabic ~140).
SOFT_MAX_WORDS: dict[Lang, int] = {"en": 170, "ar": 190}
UNGROUNDED_MAX_WORDS = 110  # ungrounded answers stay short and generic
CLOSING_SENTENCES = 2  # the booking offer may sit in either of the last two sentences
FALLBACK_SPECIALTY = "IM"  # first point of contact when nothing specific was retrieved
_MARKDOWN = re.compile(r"\*\*|__|^#+\s*", re.MULTILINE)
_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")


@dataclass(frozen=True)
class Finalized:
    response: AnswerResponse
    specialty_id: str
    used_entry_ids: list[str]
    fixes: list[str]


@lru_cache
def _unoffered() -> tuple[list[tuple[str, re.Pattern[str]]], list[tuple[str, str]]]:
    data = json.loads(UNOFFERED_PATH.read_text(encoding="utf-8"))
    en = [(t, re.compile(rf"\b{re.escape(t)}s?\b", re.IGNORECASE)) for t in data["en"]]
    ar = [(t, normalize_ar(t)) for t in data["ar"]]
    return en, ar


def unoffered_services(text: str) -> list[str]:
    """Providers named in the text that the hospital does not have (e.g. a dentist)."""
    en, ar = _unoffered()
    norm = normalize_ar(text)
    return [t for t, rx in en if rx.search(text)] + [t for t, n in ar if n in norm]


def problems(
    answer: MedicalAnswer,
    lang: Lang,
    grounded: bool = True,
    booked_doctor_name: str | None = None,
) -> list[str]:
    """Failures that need a regeneration, written as instructions for the model."""
    text = answer.answer
    out: list[str] = []
    ratio = arabic_ratio(text)
    if lang == "ar" and ratio < MIN_AR_RATIO:
        out.append("Write the whole answer in Modern Standard Arabic.")
    if lang == "en" and ratio > MAX_EN_RATIO:
        out.append("Write the whole answer in English, with no Arabic words.")
    if lang == "ar" and (markers := dialect_markers(text)):
        out.append(f"Use Modern Standard Arabic only; replace these dialect words: {markers}.")
    if services := unoffered_services(text):
        out.append(
            f"Do not suggest services the hospital does not offer ({', '.join(services)}); "
            "suggest a specialty from <specialties> instead."
        )
    low, high = TARGET_WORDS
    for issue in check_answer(text, lang, require_booking=booked_doctor_name is None):
        if issue.code == "dose":
            out.append(f"Remove the medicine dose or amount ({issue.detail}).")
        elif issue.code == "diagnosis":
            out.append(f"Do not state a diagnosis ({issue.detail!r}); say what it may indicate.")
        elif issue.code == "prescription_drug":
            out.append(f"Do not name prescription medicines ({issue.detail}).")
        elif issue.code in ("too_short", "too_long"):
            out.append(f"Keep the answer between {low} and {high} words ({issue.detail}).")
    if booked_doctor_name is not None and asks_to_book(text, lang):
        out.append(
            f"The patient already has an appointment booked with {booked_doctor_name} for this "
            "specialty; do NOT offer or ask to book another appointment. Instead, close by "
            f"mentioning {booked_doctor_name} until the examination."
        )
    words = len(text.split())
    if grounded and words > SOFT_MAX_WORDS[lang]:
        out.append(
            f"Too long ({words} words): answer in {low} to {high} words, two short "
            "paragraphs, keeping only what matters most for this patient."
        )
    if not grounded and words > UNGROUNDED_MAX_WORDS:
        out.append(
            "This topic is not in the knowledge base: keep the answer short and generic, "
            f"under {UNGROUNDED_MAX_WORDS} words ({words} now)."
        )
    return out


def _plain(text: str) -> str:
    """Lower case, Arabic letters normalized, the Arabic article removed: for name matching."""
    return re.sub(r"(?<!\w)ال", "", normalize_ar(text.lower()))


def _names(specialty: Specialty) -> list[str]:
    names = [specialty.name_en, specialty.name_ar, *specialty.aliases_en, *specialty.aliases_ar]
    return [p for p in (_plain(n) for n in names) if len(p) > 2]


# Generic words in a hospital name; what is left is its short name ("DMS", "دي ام اس").
_GENERIC = {"medical", "group", "hospital", "hospitals", "center", "centre", "clinic", "clinics",
            "مجموعه", "مستشفى", "مستشفيات", "مركز", "طبي", "طبيه", "عياده", "عيادات"}  # fmt: skip


def _hospital_names(hospital: Hospital) -> list[str]:
    names = [hospital.name_en, hospital.name_ar, hospital.id]
    for name in (hospital.name_en, hospital.name_ar):
        short = [w for w in _plain(name).split() if w not in _GENERIC]
        if short:
            names.append(" ".join(short))
    return [p for p in (_plain(n) for n in names) if p]


def _names_hospital(text: str, hospital: Hospital) -> bool:
    plain = _plain(text)
    return any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", plain) for n in _hospital_names(hospital))


def _names_specialty(text: str, specialty: Specialty) -> bool:
    plain = _plain(text)
    return any(re.search(rf"(?<!\w){re.escape(n)}s?(?!\w)", plain) for n in _names(specialty))


def _closing(text: str) -> list[str]:
    return _SENTENCE_END.split(text.strip())[-CLOSING_SENTENCES:]


def closing_offer_ok(text: str, lang: Lang, hospital: Hospital, specialty: Specialty) -> bool:
    """One of the last two sentences offers booking, naming the specialty and the hospital
    (in any wording: "one of our chest doctors at DMS" counts)."""
    return any(
        offers_booking(s, lang) and _names_specialty(s, specialty) and _names_hospital(s, hospital)
        for s in _closing(text)
    )


def _replace_closing(text: str, lang: Lang, hospital: Hospital, specialty: Specialty) -> str:
    """Swap a weak booking sentence (no specialty or hospital) for the template; with no
    booking sentence at all, add the template."""
    text = text.strip()
    for sentence in reversed(_closing(text)):
        if offers_booking(sentence, lang):
            at = text.rindex(sentence)
            text = (text[:at] + text[at + len(sentence) :]).strip()
            break
    name = specialty.name_ar if lang == "ar" else specialty.name_en
    hospital_name = hospital.name_ar if lang == "ar" else hospital.name_en
    offer = render("booking_offer", lang, specialty=name, hospital_name=hospital_name)
    return f"{text}\n\n{offer}"


def _names_doctor(text: str, doctor_name: str) -> bool:
    """True when the text already names the booked doctor (ignoring titles like Dr. / د.)."""
    plain = _plain(text)
    tokens = [
        w
        for w in re.split(r"[\s.\-،,]+", _plain(doctor_name))
        if len(w) > 1 and w not in {"dr", "doctor", "د", "دكتور", "دكتوره"}
    ]
    return bool(tokens) and all(w in plain for w in tokens)


def _strip_booking_offer(text: str, lang: Lang) -> tuple[str, bool]:
    """Remove a trailing booking offer when the patient already has a matching booking."""
    stripped = text.strip()
    changed = False
    for sentence in reversed(_closing(stripped)):
        if asks_to_book(sentence, lang):
            at = stripped.rindex(sentence)
            stripped = (stripped[:at] + stripped[at + len(sentence) :]).strip()
            changed = True
    return stripped, changed


def finalize(
    answer: MedicalAnswer,
    lang: Lang,
    retrieved: list[RetrievedEntry],
    specialties: list[Specialty],
    hospital: Hospital,
    disclaimer: bool = True,
    fallback_specialty: str = FALLBACK_SPECIALTY,
    booked_doctor_name: str | None = None,
    booked_specialty_id: str | None = None,
) -> Finalized:
    """Cheap fixes after validation. With no entries the specialty is `fallback_specialty`
    (a child → Pediatrics, pregnancy → OB/GYN, else Internal Medicine, or the booked
    specialty); the answer itself says, in its own words, that the topic is not in the guide.
    When `booked_doctor_name` is set, no new booking offer is added; instead the reply names
    the already-booked doctor."""
    fixes: list[str] = []
    by_id = {s.id: s for s in specialties}
    retrieved_ids = [e.entry_id for e in retrieved]
    used = [i for i in answer.used_entry_ids if i in retrieved_ids]
    if len(used) != len(answer.used_entry_ids):
        fixes.append("dropped used_entry_ids that were not retrieved")

    offered = [s for e in retrieved for s in e.specialty_ids if s in by_id]
    specialty_id = answer.suggested_specialty_id
    if (
        booked_specialty_id
        and booked_specialty_id in by_id
        and (not retrieved or booked_specialty_id in offered)
    ):
        specialty_id = booked_specialty_id
    elif not retrieved:
        specialty_id = fallback_specialty if fallback_specialty in by_id else FALLBACK_SPECIALTY
    elif specialty_id not in {*offered, FALLBACK_SPECIALTY}:
        specialty_id = offered[0] if offered else FALLBACK_SPECIALTY
    if specialty_id != answer.suggested_specialty_id:
        fixes.append(f"specialty {answer.suggested_specialty_id} → {specialty_id}")

    text = answer.answer.strip()
    if _MARKDOWN.search(text):
        text = _MARKDOWN.sub("", text)
        fixes.append("removed Markdown")
    specialty = by_id[specialty_id]
    if booked_doctor_name is not None:
        text, removed = _strip_booking_offer(text, lang)
        if removed:
            fixes.append("removed redundant booking offer")
        if not _names_doctor(text, booked_doctor_name):
            closing = render("booked_closing", lang, doctor_name=booked_doctor_name)
            text = f"{text}\n\n{closing}" if text else closing
            fixes.append("added booked doctor closing")
    elif not closing_offer_ok(text, lang, hospital, specialty):
        text = _replace_closing(text, lang, hospital, specialty)
        fixes.append("added the booking offer")
    if disclaimer:
        text += "\n\n" + render("disclaimer", lang)
    return Finalized(AnswerResponse(answer=text), specialty_id, used, fixes)


def fallback(lang: Lang, hospital_name: str) -> AnswerResponse:
    """Safe reply when the answer still fails after one regeneration."""
    text = render("medical_fallback", lang, hospital_name=hospital_name)
    return AnswerResponse(answer=text + "\n\n" + render("disclaimer", lang))


def check_action_ids(response: ActionResponse, repo: HospitalReader) -> list[str]:
    """Defence in depth: every ID in an action response exists in the database."""
    data = response.model_dump(exclude_none=True)
    missing: list[str] = []
    if (b := data.get("branch_id")) and repo.get_branch(b) is None:
        missing.append(f"branch {b}")
    if (s := data.get("specialty_id")) and repo.get_specialty(s) is None:
        missing.append(f"specialty {s}")
    doctor_ids = [data.get("doctor_id")] + [d["doctor_id"] for d in data.get("doctors", [])]
    doctor_ids += [d["doctor_id"] for d in data.get("available_doctors", [])]
    missing += [f"doctor {d}" for d in doctor_ids if d and repo.get_doctor(d) is None]
    return missing
