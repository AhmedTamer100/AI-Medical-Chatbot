"""Conversation agent: writes every conversational reply in its own words (ARCHITECTURE.md §7).

- `reply()`: the chat route (greetings, thanks, goodbyes, what the assistant can do, questions
  about the hospital that are not actions).
- `guide()`: the action path's words: which specialty to see and why, where the user is,
  which specialty, "did you mean …?", which doctor. Every fact comes from code (`facts`).

One short call on the writer model (its own Groq quota, apart from the router's) at
temperature 0.7, given the bot's last replies so the wording changes from turn to turn. The
text is checked (language, dialect, doses, drugs, diagnosis, length); if the call fails or
the text fails, a fixed template is used instead: a reply never fails the turn. Only
emergencies, off-topic refusals and "service busy" are always fixed templates.
"""

import json
import logging
import re

from app.domain.hospital import Branch, Hospital, Specialty
from app.domain.responses import AnswerResponse
from app.domain.session import SessionState
from app.infrastructure.llm.base import LLMClient, LLMError
from app.infrastructure.llm.chain import AllProvidersFailed
from app.services.language import Lang, arabic_ratio, dialect_markers, normalize_ar
from app.services.memory import context_turns, last_replies
from app.services.prompts import load_prompt
from app.services.safety import check_answer
from app.services.templates import render

log = logging.getLogger(__name__)

MAX_TOKENS = 400  # gpt-oss counts its (low-effort) reasoning here; the reply itself is short
TEMPERATURE = 0.7
MAX_WORDS = 90
MIN_AR_RATIO = 0.8  # Arabic replies may keep a Latin brand or branch name
MAX_EN_RATIO = 0.02
_UNSAFE = {"dose", "diagnosis", "prescription_drug"}

_PATTERNS: dict[str, re.Pattern[str]] = {
    # Matched against a lowercased, normalize_ar copy with punctuation removed.
    "thanks": re.compile(
        r"^(?:(?:ok|okay|great|perfect|تمام|طيب|ماشي|زين)\s+)?"
        r"(?:thanks?|thank\s+you|thx|many\s+thanks|شكرا|متشكر|مشكور|تسلم|يعطيك\s+العافيه|"
        r"جزاك\s+الله\s+خيرا?|الف\s+شكر)"
        r"(?:\s+(?:a\s+lot|so\s+much|very\s+much|لك|ليك|جزيلا|كثيرا|كتير|يا\s+\w+))*$"
    ),
    "goodbye": re.compile(
        r"^(?:bye|goodbye|see\s+you|good\s+night|مع\s+السلامه|باي|الى\s+اللقاء|سلام)(?:\s+\w+)?$"
    ),
    "greeting": re.compile(
        r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|السلام\s+عليكم(?:\s+ورحمه\s+الله)?"
        r"|مرحبا|اهلا|اهلين|هلا|صباح\s+الخير|مساء\s+الخير|هاي)(?:\s+(?:there|all|بيك|بكم))?$"
    ),
    "capabilities": re.compile(
        r"\b(?:what\s+can\s+you\s+do|who\s+are\s+you|how\s+can\s+you\s+help|what\s+do\s+you\s+do"
        r"|what\s*s\s+your\s+name|what\s+is\s+your\s+name|your\s+name)\b"
        r"|ماذا\s+تستطيع|ايش\s+تقدر|ممكن\s+تساعدني\s+في\s+ايه|من\s+انت|مين\s+انت|انت\s+مين"
        r"|بتعمل\s+ايه|وش\s+تقدر|اسمك|ما\s+اسمك|ايه\s+اسمك"
    ),
}


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", normalize_ar(text.lower())).split())


def template_key(text: str) -> str | None:
    """The fallback template for a chat message (greeting, thanks, …), if one fits."""
    cleaned = _clean(text)
    for key, pattern in _PATTERNS.items():
        if pattern.search(cleaned):
            return key
    return None


def clarify(
    key: str, lang: Lang, options: list[Branch] | list[Specialty] | None = None
) -> AnswerResponse:
    """A clarifying question; `options` are branches (cities) or specialties, from the data."""
    names = []
    for o in options or []:
        if isinstance(o, Branch):
            names.append(o.city_ar if lang == "ar" else o.city_en)
        else:
            names.append(o.name_ar if lang == "ar" else o.name_en)
    joiner = "، " if lang == "ar" else ", "
    return AnswerResponse(answer=render(key, lang, options=joiner.join(names)))


def hospital_name(hospital: Hospital, lang: Lang) -> str:
    return hospital.name_ar if lang == "ar" else hospital.name_en


def language_name(lang: Lang) -> str:
    return "Modern Standard Arabic" if lang == "ar" else "English"


def reply_problems(text: str, lang: Lang) -> list[str]:
    """Why a written reply cannot be shown (empty: it can)."""
    out: list[str] = []
    words = len(text.split())
    if not 1 <= words <= MAX_WORDS:
        out.append(f"{words} words")
    ratio = arabic_ratio(text)
    if (lang == "ar" and ratio < MIN_AR_RATIO) or (lang == "en" and ratio > MAX_EN_RATIO):
        out.append("wrong language")
    if lang == "ar" and (markers := dialect_markers(text)):
        out.append(f"dialect: {markers}")
    out += [f"{i.code}: {i.detail}" for i in check_answer(text, lang) if i.code in _UNSAFE]
    return out


def hospital_overview(
    hospital: Hospital, branches: list[Branch], specialties: list[Specialty], lang: Lang
) -> str:
    """Facts about the hospital group for "who is DMS?" (all from the dataset)."""
    ar = lang == "ar"
    by_country: dict[str, list[str]] = {}
    for b in branches:
        by_country.setdefault(b.country_ar if ar else b.country_en, []).append(
            b.city_ar if ar else b.city_en
        )
    joiner = "، " if ar else ", "
    lines = [
        f"- name: {hospital_name(hospital, lang)}",
        f"- {len(branches)} branches in {len(by_country)} countries: "
        + "; ".join(f"{c} ({joiner.join(cities)})" for c, cities in by_country.items()),
        f"- {len(specialties)} specialties: "
        + joiner.join(s.name_ar if ar else s.name_en for s in specialties),
        "- branch phone numbers: "
        + "; ".join(f"{b.city_ar if ar else b.city_en} {b.phone}" for b in branches),
    ]
    return "\n".join(lines)


class ConversationAgent:
    def __init__(
        self,
        llm: LLMClient,
        hospital: Hospital,
        branches: list[Branch],
        model: str,
        specialties: list[Specialty] | None = None,
    ):
        self.llm = llm
        self.hospital = hospital
        self.branches = branches
        self.model = model
        self.specialties = specialties or []

    def template(self, key: str, lang: Lang) -> AnswerResponse:
        return AnswerResponse(
            answer=render(key, lang, hospital_name=hospital_name(self.hospital, lang))
        )

    async def reply(self, message: str, lang: Lang, session: SessionState) -> AnswerResponse:
        """Small talk, who the assistant is, and questions about the hospital group. If the
        writer cannot be reached the closest template answers (never "service busy")."""
        system = load_prompt(
            "chat",
            hospital_name=hospital_name(self.hospital, lang),
            language_name=language_name(lang),
            hospital_overview=hospital_overview(
                self.hospital, self.branches, self.specialties, lang
            ),
        )
        text = None
        try:
            context = self._context(message, lang, session)
            text = await self._write(system, context, lang, session, "chat")
        except (AllProvidersFailed, LLMError) as exc:
            log.warning("chat reply fell back to a template: %s", exc)
        if text is None:
            key = template_key(message)
            return self.template(key or "chat_fallback", lang)
        return AnswerResponse(answer=text)

    async def guide(
        self,
        situation: str,
        facts: dict,
        message: str,
        lang: Lang,
        session: SessionState,
        fallback: AnswerResponse,
    ) -> tuple[AnswerResponse, bool]:
        """The action path's reply for `situation`, worded from `facts`; (reply, written)."""
        system = load_prompt(
            "guide",
            hospital_name=hospital_name(self.hospital, lang),
            language_name=language_name(lang),
        )
        extra = [
            f"<situation>{situation}</situation>",
            f"<facts>{json.dumps(facts, ensure_ascii=False)}</facts>",
        ]
        try:
            context = self._context(message, lang, session, extra)
            text = await self._write(system, context, lang, session, "guide")
        except (AllProvidersFailed, LLMError) as exc:
            log.warning("guide reply fell back to the template: %s", exc)
            return fallback, False
        return (AnswerResponse(answer=text), True) if text else (fallback, False)

    def _context(
        self, message: str, lang: Lang, session: SessionState, extra: list[str] | None = None
    ) -> str:
        return "\n".join(
            [
                f"<reply_language>{language_name(lang)}</reply_language>",
                *(extra or []),
                f"<conversation_summary>{session.summary or '(none)'}</conversation_summary>",
                f"<recent_turns>\n{context_turns(session)}\n</recent_turns>",
                f"<your_last_replies>\n{last_replies(session)}\n</your_last_replies>",
                f"<user_message>{message}</user_message>",
            ]
        )

    async def _write(
        self, system: str, context: str, lang: Lang, session: SessionState, purpose: str
    ) -> str | None:
        result = await self.llm.complete_json(
            self.model,
            [{"role": "system", "content": system}, {"role": "user", "content": context}],
            AnswerResponse,
            temperature=TEMPERATURE,
            reasoning_effort="low",
            max_tokens=MAX_TOKENS,
            purpose=purpose,
            session_id=session.session_id,
        )
        text = result.data.answer.strip()
        issues = reply_problems(text, lang)
        if issues:
            log.warning("written reply rejected (%s); using the template", "; ".join(issues))
            return None
        return text
