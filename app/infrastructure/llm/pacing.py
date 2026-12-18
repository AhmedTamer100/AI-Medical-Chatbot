"""Pacing guard: keep each Groq model under its tokens-per-minute limit (free tier: 8K TPM).

Groq counts a request as prompt tokens + `max_completion_tokens` against the minute ("Used
6469, Requested 3658"). Before a call the pacer reserves that estimate in a sliding 60 s
window; if the window would go over the limit it sleeps until enough older calls have aged
out (at most `max_wait` seconds), so the call goes through instead of getting a 429. After the
call the reservation is replaced by the real usage; the limit is read from the
`x-ratelimit-limit-tokens` header when Groq sends it.
"""

import asyncio
import math
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from app.infrastructure.llm.base import Message

DEFAULT_TPM = 8000
SAFETY = 0.92  # stay a little under the limit: our estimate is not Groq's tokenizer
_ARABIC = re.compile(r"[؀-ۿ]")


def estimate_tokens(messages: list[Message]) -> int:
    """Rough prompt size without a tokenizer: ~3.8 chars per token for English text, ~2.3
    for Arabic (calibrated on Groq's counts for the router and medical prompts)."""
    total = 0
    for m in messages:
        text = m.get("content", "")
        arabic = len(_ARABIC.findall(text)) / max(len(text), 1)
        total += math.ceil(len(text) / (3.8 - 1.5 * arabic)) + 4
    return total


@dataclass(eq=False)  # compared by identity: two calls can share a time and size
class _Use:
    at: float
    tokens: int


class TokenPacer:
    def __init__(
        self,
        default_limit: int = DEFAULT_TPM,
        window: float = 60.0,
        max_wait: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.default_limit = default_limit
        self.window = window
        self.max_wait = max_wait
        self._clock = clock
        self._sleep = sleep
        self._uses: dict[str, deque[_Use]] = {}
        self._limits: dict[str, int] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _used(self, model: str) -> int:
        uses = self._uses.setdefault(model, deque())
        cutoff = self._clock() - self.window
        while uses and uses[0].at <= cutoff:
            uses.popleft()
        return sum(u.tokens for u in uses)

    def wait_needed(self, model: str, tokens: int) -> float:
        """Seconds until `tokens` more fit in the model's minute (0 if they fit now)."""
        limit = int(self._limits.get(model, self.default_limit) * SAFETY)
        used = self._used(model)
        if used + tokens <= limit:
            return 0.0
        freed = 0
        for use in self._uses[model]:
            freed += use.tokens
            if used - freed + tokens <= limit:
                return max(0.0, use.at + self.window - self._clock())
        return self.window  # larger than the whole limit: wait for an empty window

    async def acquire(self, model: str, tokens: int) -> tuple[_Use, float]:
        """Reserve `tokens` for a call, sleeping first if needed. Returns (reservation, waited)."""
        lock = self._locks.setdefault(model, asyncio.Lock())
        async with lock:
            wait = min(self.wait_needed(model, tokens), self.max_wait)
            if wait > 0:
                await self._sleep(wait)
            use = _Use(self._clock(), tokens)
            self._uses.setdefault(model, deque()).append(use)
            return use, wait

    def settle(self, model: str, use: _Use, tokens: int | None, limit: str | None = None) -> None:
        """Replace a reservation with the real usage (None = the call failed: drop it)."""
        if limit and limit.isdigit():
            self._limits[model] = int(limit)
        uses = self._uses.get(model)
        if uses is None or use not in uses:
            return
        if tokens is None:
            uses.remove(use)
        else:
            use.tokens = tokens
