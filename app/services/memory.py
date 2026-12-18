"""Conversation memory rules (ARCHITECTURE.md §10, plan Phase 6).

`recent_turns` holds every message not yet folded into `summary`, and prompts see all of
them next to the summary, so no message is ever outside both. To stay within
`CONTEXT_TOKENS`, long messages are clipped (assistant replies first, then user messages,
down to `MIN_CHARS`); no message is dropped. When `FOLD_AT` unfolded messages exist, the
summarizer folds all but the last `KEEP_AFTER_FOLD` into the summary: one summary call per
four exchanges. Slots, summary and messages live in SQLite, so a restart keeps them.
"""

import math

from app.domain.session import SessionState, Turn
from app.services.language import arabic_ratio

CONTEXT_TOKENS = 1200
FOLD_AT = 12  # unfolded messages that trigger a fold
KEEP_AFTER_FOLD = 4  # newest messages kept verbatim after a fold
MAX_STORED = 24  # hard cap if folding keeps failing (LLM unavailable)
TURN_CHARS = 400  # longest form of one message in a prompt
MIN_CHARS = 120  # shortest form; still holds the topic label and the start of a message
# (user chars, assistant chars) tried in order until the messages fit CONTEXT_TOKENS.
_CLIP_STEPS = [(400, 400), (400, 300), (400, 200), (400, MIN_CHARS), (250, MIN_CHARS)]
_CLIP_STEPS.append((MIN_CHARS, MIN_CHARS))
MAX_SYMPTOMS = 8
LAST_REPLIES = 3  # the bot's own recent wording, shown to the writers so they vary it
LAST_REPLY_CHARS = 450
_NOTE_PREFIX = "[medical answer about:"


def estimate_tokens(text: str) -> int:
    """Rough token count without a tokenizer: Arabic needs about one token per 2.5 chars."""
    chars_per_token = 2.5 if arabic_ratio(text) > 0.5 else 4.0
    return math.ceil(len(text) / chars_per_token)


def clip(text: str, limit: int = TURN_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def format_turns(
    turns: list[Turn], user_chars: int = TURN_CHARS, bot_chars: int = TURN_CHARS
) -> str:
    lines = [
        f"{t.role}: {clip(t.content, user_chars if t.role == 'user' else bot_chars)}" for t in turns
    ]
    return "\n".join(lines) or "(none)"


def context_turns(session: SessionState) -> str:
    """Every unfolded message, clipped just enough to fit about CONTEXT_TOKENS."""
    turns = session.recent_turns
    text = "(none)"
    for user_chars, bot_chars in _CLIP_STEPS:
        text = format_turns(turns, user_chars, bot_chars)
        if sum(estimate_tokens(line) for line in text.splitlines()) <= CONTEXT_TOKENS:
            break
    return text


def last_replies(session: SessionState, n: int = LAST_REPLIES) -> str:
    """The bot's last `n` written replies (newest last), so a prompt can avoid repeating
    their openings and phrasing. Action results (stored as "[list_doctors] …") are skipped."""
    texts: list[str] = []
    for t in session.recent_turns:
        if t.role != "assistant":
            continue
        text = t.content
        if text.startswith(_NOTE_PREFIX) and "] " in text:
            text = text.split("] ", 1)[1]
        elif text.startswith("["):
            continue
        texts.append(clip(text.strip(), LAST_REPLY_CHARS))
    return "\n".join(f"{i}. {t}" for i, t in enumerate(texts[-n:], 1)) or "(none)"


def remember(session: SessionState, user: str, assistant: str) -> None:
    session.turn_count += 1
    session.recent_turns.append(Turn(role="user", content=user))
    session.recent_turns.append(Turn(role="assistant", content=assistant))
    session.recent_turns = session.recent_turns[-MAX_STORED:]


def needs_fold(session: SessionState) -> bool:
    return len(session.recent_turns) >= FOLD_AT


def to_fold(session: SessionState) -> list[Turn]:
    """The messages the next summary absorbs: all but the newest KEEP_AFTER_FOLD."""
    return session.recent_turns[:-KEEP_AFTER_FOLD]


def apply_fold(session: SessionState, summary: str) -> None:
    session.summary = summary.strip()
    session.recent_turns = session.recent_turns[-KEEP_AFTER_FOLD:]


def merge_symptoms(old: list[str], new: list[str]) -> list[str]:
    """Union of symptom phrases, case-insensitive, newest kept when over the cap."""
    seen: dict[str, str] = {}
    for s in [*old, *new]:
        s = s.strip()
        if s:
            seen.pop(s.lower(), None)
            seen[s.lower()] = s
    return list(seen.values())[-MAX_SYMPTOMS:]
