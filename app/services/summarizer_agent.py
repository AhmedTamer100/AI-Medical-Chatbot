"""Summarizer agent: folds messages leaving the window into the summary (ARCHITECTURE.md §10)."""

import json

from pydantic import BaseModel, ConfigDict

from app.domain.session import SessionState
from app.infrastructure.llm.base import LLMClient, Message
from app.services.memory import format_turns, to_fold
from app.services.prompts import load_prompt

MAX_TOKENS = 400


class ConversationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str


class SummarizerAgent:
    def __init__(self, llm: LLMClient, model: str) -> None:
        self.llm = llm
        self.model = model
        self.system_prompt = load_prompt("summarizer")

    def build_messages(self, session: SessionState) -> list[Message]:
        slots = session.slots.model_dump(exclude_defaults=True)
        user = "\n".join(
            [
                f"<current_summary>{session.summary or '(none)'}</current_summary>",
                f"<slots>{json.dumps(slots, ensure_ascii=False)}</slots>",
                f"<older_messages>\n{format_turns(to_fold(session))}\n</older_messages>",
            ]
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user},
        ]

    async def summarize(self, session: SessionState) -> str:
        result = await self.llm.complete_json(
            self.model,
            self.build_messages(session),
            ConversationSummary,
            temperature=0.0,
            reasoning_effort="low",
            max_tokens=MAX_TOKENS,
            purpose="summary",
            session_id=session.session_id,
        )
        return result.data.summary
