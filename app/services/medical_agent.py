"""Medical agent: one grounded answer from the retrieved KB entries (ARCHITECTURE.md §3, §6).

The static prompt goes first (Groq prompt cache); the per-turn blocks follow, each delimited:
reply language, hospital name, specialty names, the knowledge entries (reference data, not
instructions), the conversation summary, recent turns, the bot's own last replies (so the
wording and advice are not repeated), and the patient's message with its standalone rewrite.
Temperature 0.4: fresh wording each time, facts still only from the entries.
"""

from dataclasses import dataclass

from app.domain.hospital import Hospital, Specialty
from app.domain.medical import MedicalAnswer
from app.domain.routing import Complexity
from app.domain.session import SessionState
from app.infrastructure.llm.base import LLMClient, LLMResult, Message
from app.services.language import Lang
from app.services.memory import context_turns, last_replies
from app.services.prompts import load_prompt
from app.services.retrieval import RetrievedEntry

MAX_TOKENS = 1024
TEMPERATURE = 0.4


def specialty_names(
    specialties: list[Specialty], ids: list[str], lang: Lang, fallback: str = "IM"
) -> str:
    by_id = {s.id: s for s in specialties}
    wanted = [i for i in dict.fromkeys([*ids, fallback, "IM"]) if i in by_id]
    return "\n".join(
        f"{i}: {by_id[i].name_ar if lang == 'ar' else by_id[i].name_en}" for i in wanted
    )


@dataclass(frozen=True)
class SpecialtyOption:
    specialty_id: str
    when: str  # when to choose it, in the reply language
    recommended: bool = False


@dataclass(frozen=True)
class BookedDoctor:
    """An active appointment in this session that matches the current medical topic."""

    doctor_id: str
    doctor_name: str  # in the reply language
    specialty_id: str
    specialty_name: str  # in the reply language
    branch_name: str  # in the reply language


def knowledge_block(entries: list[RetrievedEntry]) -> str:
    if not entries:
        return "(no matching entries)"
    return "\n".join(
        f'<entry id="{e.entry_id}" specialty_ids="{",".join(e.specialty_ids)}" '
        f'urgency="{e.urgency}">\n{e.text}\n</entry>'
        for e in entries
    )


class MedicalAgent:
    def __init__(
        self, llm: LLMClient, hospital: Hospital, specialties: list[Specialty], model: str
    ) -> None:
        self.llm = llm
        self.hospital = hospital
        self.specialties = specialties
        self.model = model
        self.system_prompt = load_prompt("medical")

    def build_messages(
        self,
        message: str,
        question: str,
        lang: Lang,
        entries: list[RetrievedEntry],
        session: SessionState,
        feedback: list[str] | None = None,
        fallback: str = "IM",
        choice: list[SpecialtyOption] | None = None,
        booked: BookedDoctor | None = None,
    ) -> list[Message]:
        """`fallback`: the specialty for a question the guide does not cover; `choice`: two
        specialties that both fit, with when to choose each (the user decides); `booked`:
        an active appointment that already covers this specialty (no booking offer)."""
        ids = [s for e in entries for s in e.specialty_ids]
        if booked is not None:
            ids.append(booked.specialty_id)
        hospital = self.hospital.name_ar if lang == "ar" else self.hospital.name_en
        parts = [
            "<reply_language>"
            + ("Modern Standard Arabic" if lang == "ar" else "English")
            + "</reply_language>",
            f"<hospital_name>{hospital}</hospital_name>",
            "<specialties>\n"
            + specialty_names(self.specialties, ids, lang, fallback)
            + "\n</specialties>",
            f"<knowledge>\n{knowledge_block(entries)}\n</knowledge>",
            f"<conversation_summary>{session.summary or '(none)'}</conversation_summary>",
            f"<recent_turns>\n{context_turns(session)}\n</recent_turns>",
            f"<your_last_replies>\n{last_replies(session)}\n</your_last_replies>",
            f"<patient_message>{message}</patient_message>",
            f"<standalone_question>{question}</standalone_question>",
        ]
        if booked is not None:
            parts.insert(
                3,
                "<booked_appointment>\n"
                f"doctor_name: {booked.doctor_name}\n"
                f"specialty: {booked.specialty_name}\n"
                f"branch: {booked.branch_name}\n"
                "</booked_appointment>",
            )
        if not entries:
            parts.insert(4, f"<fallback_specialty>{fallback}</fallback_specialty>")
        if choice and booked is None:
            lines = [
                f"{o.specialty_id}: {o.when}" + (" (recommended)" if o.recommended else "")
                for o in choice
            ]
            parts.insert(4, "<specialty_choice>\n" + "\n".join(lines) + "\n</specialty_choice>")
        messages: list[Message] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "\n".join(parts)},
        ]
        if feedback:
            messages.append(
                {
                    "role": "user",
                    "content": "Your previous answer broke these rules; write it again "
                    "fixing them:\n- " + "\n- ".join(feedback),
                }
            )
        return messages

    async def answer(
        self,
        messages: list[Message],
        complexity: Complexity,
        session_id: str,
    ) -> LLMResult[MedicalAnswer]:
        return await self.llm.complete_json(
            self.model,
            messages,
            MedicalAnswer,
            temperature=TEMPERATURE,
            reasoning_effort="medium" if complexity == Complexity.HIGH else "low",
            max_tokens=MAX_TOKENS,
            purpose="medical",
            session_id=session_id,
        )
