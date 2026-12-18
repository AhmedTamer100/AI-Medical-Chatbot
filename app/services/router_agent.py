"""Router agent: one structured LLM call that classifies the message (ARCHITECTURE.md §3.1).

Input is the message (original + dialect→MSA copy), the detected language, session slots,
the doctors last shown, the conversation summary, recent turns and the valid action types;
never the hospital data.
Below the confidence threshold the same prompt is re-run once on the answer model and the
more confident decision wins.
"""

import json
from dataclasses import dataclass

from app.domain.routing import ActionType, RouterDecision
from app.domain.session import SessionState
from app.infrastructure.llm.base import LLMClient, LLMResult, Message
from app.services.language import Lang
from app.services.memory import context_turns
from app.services.prompts import load_prompt

MAX_TOKENS = 400


@dataclass(frozen=True)
class RouterResult:
    decision: RouterDecision
    calls: list[LLMResult]  # one, or two when escalated


def build_context(
    message: str,
    message_msa: str,
    lang: Lang,
    session: SessionState,
    active_bookings: list[dict[str, str]] | None = None,
) -> str:
    candidates = [f"{c.name_en} ({c.name_ar})" for c in session.last_candidates]
    slots = session.slots.model_dump(exclude_defaults=True)
    parts = [
        "<context>",
        f"detected_language: {lang}",
        f"session_slots: {json.dumps(slots, ensure_ascii=False)}",
        f"doctors_last_shown: {json.dumps(candidates, ensure_ascii=False)}",
    ]
    if active_bookings:
        parts.append(f"active_bookings: {json.dumps(active_bookings, ensure_ascii=False)}")
    parts += [
        f"conversation_summary: {session.summary or '(none)'}",
        f"recent_turns:\n{context_turns(session)}",
        "</context>",
        f"<message>{message}</message>",
    ]
    if message_msa != message:
        parts.append(f"<message_msa>{message_msa}</message_msa>")
    return "\n".join(parts)


class RouterAgent:
    def __init__(
        self,
        llm: LLMClient,
        hospital_name: str,
        model: str,
        escalation_model: str,
        confidence_threshold: float,
    ) -> None:
        self.llm = llm
        self.model = model
        self.escalation_model = escalation_model
        self.threshold = confidence_threshold
        self.system_prompt = load_prompt(
            "router",
            hospital_name=hospital_name,
            action_types=", ".join(a.value for a in ActionType),
        )

    async def route(
        self,
        message: str,
        message_msa: str,
        lang: Lang,
        session: SessionState,
        active_bookings: list[dict[str, str]] | None = None,
    ) -> RouterResult:
        messages: list[Message] = [
            {"role": "system", "content": self.system_prompt},  # static first: prompt cache
            {
                "role": "user",
                "content": build_context(message, message_msa, lang, session, active_bookings),
            },
        ]
        first = await self._call(self.model, messages, session.session_id)
        if first.data.confidence >= self.threshold or self.escalation_model == self.model:
            return RouterResult(first.data, [first])
        second = await self._call(self.escalation_model, messages, session.session_id)
        best = max((first, second), key=lambda r: r.data.confidence)
        return RouterResult(best.data, [first, second])

    async def _call(
        self, model: str, messages: list[Message], session_id: str
    ) -> LLMResult[RouterDecision]:
        return await self.llm.complete_json(
            model,
            messages,
            RouterDecision,
            temperature=0.0,
            reasoning_effort="low",
            max_tokens=MAX_TOKENS,
            purpose="router",
            session_id=session_id,
        )
