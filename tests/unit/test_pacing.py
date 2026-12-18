"""Token pacer (Checkpoint 8c §4f): delay a Groq call rather than hit the 8K TPM limit."""

from app.infrastructure.llm.base import limit_kind, try_again_seconds
from app.infrastructure.llm.pacing import SAFETY, TokenPacer, estimate_tokens


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def pacer(clock: Clock) -> TokenPacer:
    return TokenPacer(default_limit=8000, clock=clock, sleep=clock.sleep)


async def test_calls_under_the_limit_do_not_wait() -> None:
    clock = Clock()
    p = pacer(clock)
    for _ in range(2):
        _, waited = await p.acquire("m", 3000)
        assert waited == 0
    assert clock.slept == []


async def test_a_call_over_the_limit_waits_until_the_oldest_ages_out() -> None:
    """The live failure: 6469 used + 3658 requested > 8000 → wait, then go (no 429)."""
    clock = Clock()
    p = pacer(clock)
    await p.acquire("m", 3300)
    clock.now += 10
    await p.acquire("m", 3200)
    clock.now += 5
    assert p.wait_needed("m", 3658) == 45.0  # until the first call leaves the window
    _, waited = await p.acquire("m", 3658)
    assert waited == p.max_wait == 20.0 and clock.slept == [20.0]  # capped


async def test_models_are_paced_separately() -> None:
    clock = Clock()
    p = pacer(clock)
    await p.acquire("router", 7000)
    _, waited = await p.acquire("writer", 7000)
    assert waited == 0


async def test_settle_replaces_the_estimate_and_drops_failures() -> None:
    clock = Clock()
    p = pacer(clock)
    use, _ = await p.acquire("m", 7000)
    p.settle("m", use, 1500)  # the real usage was smaller
    assert p.wait_needed("m", 5000) == 0
    failed, _ = await p.acquire("m", 5000)
    p.settle("m", failed, None)  # a failed call frees its reservation
    assert p.wait_needed("m", int(8000 * SAFETY) - 1500) == 0


async def test_limit_header_updates_the_model_limit() -> None:
    clock = Clock()
    p = pacer(clock)
    use, _ = await p.acquire("m", 1000)
    p.settle("m", use, 1000, limit="30000")
    assert p.wait_needed("m", 20000) == 0


def test_estimate_counts_arabic_denser_than_english() -> None:
    en = estimate_tokens([{"role": "user", "content": "a" * 380}])
    ar = estimate_tokens([{"role": "user", "content": "ب" * 380}])
    assert 100 <= en <= 110 and ar > en


def test_groq_429_message_parsing() -> None:
    text = (
        "Rate limit reached for model `openai/gpt-oss-20b` on tokens per minute (TPM): "
        "Limit 8000, Used 6469, Requested 3658. Please try again in 15.95s."
    )
    assert limit_kind(text) == "TPM" and try_again_seconds(text) == 15.95
    daily = "... on requests per day (RPD): Limit 100, Used 100. Please try again in 2m3.5s."
    assert limit_kind(daily) == "RPD" and try_again_seconds(daily) == 123.5


def test_error_text_drops_the_account_id() -> None:
    from app.infrastructure.llm.base import LLMError

    err = LLMError(
        "rate_limited",
        "Rate limit reached for model `m` in organization `org_01abc` on tokens per minute",
        provider="groq",
        model="m",
        reason="in organization `org_01abc` service tier",
    )
    assert "org_01abc" not in str(err) and "org_01abc" not in (err.reason or "")
