"""Provider chain over the real SDK clients with HTTP mocked (Phase 3.5). No network.

Groq's SDK sends requests with httpx (mocked by RESPX); the openai SDK v3 used for
OpenRouter sends them with httpx2, so its provider gets an httpx2 MockTransport client.
"""

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import httpx2
import pytest
import respx

from app.domain.routing import RouterDecision
from app.infrastructure.audit import AuditLog
from app.infrastructure.llm.chain import AllProvidersFailed, LLMChain, Step
from app.infrastructure.llm.gemini_provider import GeminiProvider
from app.infrastructure.llm.groq_provider import GroqProvider
from app.infrastructure.llm.openrouter_provider import OpenRouterProvider

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent"
)
MESSAGES = [{"role": "user", "content": "Who are the cardiologists in Riyadh?"}]
DECISION = {
    "route": "action",
    "action": "list_doctors",
    "entities": {"doctor": None, "specialty": "cardiologists", "location": "Riyadh"},
    "uses_context": False,
    "urgency": "routine",
    "complexity": "low",
    "query_msa": None,
    "query_en": "cardiologists at the Riyadh branch",
    "confidence": 0.95,
}


Reply = tuple[int, dict, dict[str, str]]


def completion_reply(content: str, model: str = "m") -> Reply:
    return (
        200,
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
        },
        {"x-ratelimit-remaining-requests": "97", "x-ratelimit-remaining-tokens": "7800"},
    )


def rate_limited_reply(retry_after: str | None = "3600") -> Reply:
    headers = {"retry-after": retry_after} if retry_after else {}
    return 429, {"error": {"code": 429, "message": "Rate limit exceeded"}}, headers


def completion(content: str) -> httpx.Response:
    status, body, headers = completion_reply(content)
    return httpx.Response(status, json=body, headers=headers)


def rate_limited(retry_after: str | None = "3600") -> httpx.Response:
    status, body, headers = rate_limited_reply(retry_after)
    return httpx.Response(status, json=body, headers=headers)


class OpenRouterMock:
    """httpx2 transport for the openai SDK: records request bodies, answers via `handler`."""

    def __init__(self, handler: Callable[[dict], Reply] | None = None) -> None:
        self.bodies: list[dict] = []
        self.handler = handler

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        assert self.handler is not None, "OpenRouter should not have been called"
        status, data, headers = self.handler(body)
        return httpx2.Response(status, json=data, headers=headers)

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self))


async def no_sleep(_: float) -> None:
    return None


@pytest.fixture
def audit(tmp_path: Path) -> AuditLog:
    return AuditLog(tmp_path / "audit.jsonl")


def make_chain(
    audit: AuditLog, openrouter: OpenRouterMock | None = None, with_openrouter: bool = True
) -> LLMChain:
    steps = [Step(GroqProvider("test-groq-key"))]
    if with_openrouter:
        mock = openrouter or OpenRouterMock()
        router = OpenRouterProvider("test-openrouter-key", http_client=mock.client())
        steps += [
            Step(router, "openai/gpt-oss-120b:free"),
            Step(router, "google/gemma-4-31b-it:free"),
        ]
    return LLMChain(steps, audit=audit, max_retries=2, sleep=no_sleep)


async def run(chain: LLMChain):
    return await chain.complete_json(
        "openai/gpt-oss-20b", MESSAGES, RouterDecision, purpose="router", session_id="s1"
    )


@respx.mock
async def test_groq_success_uses_strict_schema(audit: AuditLog) -> None:
    route = respx.post(GROQ_URL).mock(return_value=completion(json.dumps(DECISION)))
    result = await run(make_chain(audit))

    assert result.provider == "groq" and result.data.entities.location == "Riyadh"
    assert (result.input_tokens, result.output_tokens) == (120, 40)
    assert result.rate_limits["x-ratelimit-remaining-requests"] == "97"
    body = json.loads(route.calls[0].request.content)
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["reasoning_effort"] == "low" and body["include_reasoning"] is False
    assert "max_completion_tokens" in body and "max_tokens" not in body
    [entry] = audit.read("s1")
    assert entry["provider"] == "groq" and entry["outcome"] == "ok"
    assert "test-groq-key" not in audit.path.read_text(encoding="utf-8")


@respx.mock
async def test_groq_429_falls_back_to_openrouter_120b(audit: AuditLog) -> None:
    respx.post(GROQ_URL).mock(return_value=rate_limited("3600"))  # daily limit: don't wait
    openrouter = OpenRouterMock(lambda body: completion_reply(json.dumps(DECISION)))
    result = await run(make_chain(audit, openrouter))

    assert (result.provider, result.model) == ("openrouter", "openai/gpt-oss-120b:free")
    body = openrouter.bodies[0]
    assert body["model"] == "openai/gpt-oss-120b:free"
    assert body["provider"] == {"require_parameters": True}
    assert body["reasoning"] == {"effort": "low", "exclude": True}
    assert body["response_format"]["type"] == "json_schema"
    assert [e["outcome"] for e in audit.read("s1")] == ["rate_limited", "ok"]


@respx.mock
async def test_short_retry_after_retries_same_provider(audit: AuditLog) -> None:
    respx.post(GROQ_URL).mock(side_effect=[rate_limited("1"), completion(json.dumps(DECISION))])
    result = await run(make_chain(audit))
    assert result.provider == "groq"
    assert [e["outcome"] for e in audit.read("s1")] == ["rate_limited", "ok"]


@respx.mock
async def test_openrouter_429_falls_back_to_gemma_json_object(audit: AuditLog) -> None:
    respx.post(GROQ_URL).mock(return_value=httpx.Response(503, json={"error": "down"}))

    def answer(body: dict) -> Reply:
        if body["model"].startswith("openai/"):
            return rate_limited_reply(None)
        assert body["response_format"] == {"type": "json_object"}
        assert "reasoning" not in body
        assert "JSON schema" in body["messages"][0]["content"]
        return completion_reply("```json\n" + json.dumps(DECISION) + "\n```")

    result = await run(make_chain(audit, OpenRouterMock(answer)))

    assert result.model == "google/gemma-4-31b-it:free"
    outcomes = [(e["provider"], e["outcome"]) for e in audit.read("s1")]
    # Groq 503 retried twice, OpenRouter 120b 429 retried twice, then Gemma succeeds.
    assert outcomes == [("groq", "unavailable")] * 3 + [("openrouter", "rate_limited")] * 3 + [
        ("openrouter", "ok")
    ]


@respx.mock
async def test_invalid_json_is_repaired_once(audit: AuditLog) -> None:
    bad = dict(DECISION, route="weather")  # not a valid Route
    route = respx.post(GROQ_URL).mock(
        side_effect=[completion(json.dumps(bad)), completion(json.dumps(DECISION))]
    )
    result = await run(make_chain(audit))

    assert result.provider == "groq" and result.data.route == "action"
    repair = json.loads(route.calls[1].request.content)["messages"]
    assert repair[-2]["role"] == "assistant" and "weather" in repair[-2]["content"]
    assert "not valid for the required JSON schema" in repair[-1]["content"]
    assert [e["repair_attempt"] for e in audit.read("s1")] == [False, True]


@respx.mock
async def test_groq_schema_rejection_400_is_repaired(audit: AuditLog) -> None:
    rejected = httpx.Response(
        400,
        json={
            "error": {"message": "Generated JSON does not match", "code": "json_validate_failed"}
        },
    )
    route = respx.post(GROQ_URL).mock(side_effect=[rejected, completion(json.dumps(DECISION))])
    assert (await run(make_chain(audit))).provider == "groq"
    failed = audit.read("s1")[0]
    assert failed["reason"] == "json_validate_failed: Generated JSON does not match"
    assert failed["truncated"] is False
    assert (
        "json_validate_failed"
        in json.loads(route.calls[1].request.content)["messages"][-1]["content"]
    )


@respx.mock
async def test_groq_truncated_output_is_logged_with_failed_generation(audit: AuditLog) -> None:
    truncated = httpx.Response(
        400,
        json={
            "error": {
                "message": "max completion tokens reached before generating a valid document",
                "type": "invalid_request_error",
                "code": "json_validate_failed",
                "failed_generation": '{"route":"medical","query_msa":"...',
            }
        },
    )
    route = respx.post(GROQ_URL).mock(side_effect=[truncated, completion(json.dumps(DECISION))])
    await run(make_chain(audit))
    failed = audit.read("s1")[0]
    assert failed["truncated"] is True and failed["reason"].startswith("truncated: ")
    assert failed["failed_output_chars"] > 0
    repair = json.loads(route.calls[1].request.content)["messages"]
    assert repair[-2] == {"role": "assistant", "content": '{"route":"medical","query_msa":"...'}


@respx.mock
async def test_no_openrouter_key_surfaces_clean_error(audit: AuditLog) -> None:
    respx.post(GROQ_URL).mock(return_value=rate_limited("3600"))
    with pytest.raises(AllProvidersFailed) as exc:
        await run(make_chain(audit, with_openrouter=False))
    assert exc.value.status_code == 503
    assert "groq/openai/gpt-oss-20b: rate_limited" in str(exc.value)
    assert "test-groq-key" not in str(exc.value)


async def test_no_providers_configured() -> None:
    with pytest.raises(AllProvidersFailed):
        await LLMChain([]).complete_json("m", MESSAGES, RouterDecision)


# --- Checkpoint 8c: waits, gone models, pacing -------------------------------------------


def groq_tpm_429(seconds: str = "15.95") -> httpx.Response:
    """Groq's real per-minute 429: no Retry-After header, the wait is in the message."""
    message = (
        "Rate limit reached for model `openai/gpt-oss-20b` on tokens per minute (TPM): "
        f"Limit 8000, Used 6469, Requested 3658. Please try again in {seconds}s."
    )
    return httpx.Response(429, json={"error": {"message": message, "code": "rate_limit_exceeded"}})


class Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@respx.mock
async def test_tpm_429_waits_the_named_time_and_retries_groq(audit: AuditLog) -> None:
    respx.post(GROQ_URL).mock(side_effect=[groq_tpm_429(), completion(json.dumps(DECISION))])
    sleeps = Sleeps()
    chain = LLMChain([Step(GroqProvider("k"))], audit=audit, max_retries=2, sleep=sleeps)
    result = await run(chain)
    assert result.provider == "groq"
    assert any(abs(s - 16.2) < 0.01 for s in sleeps.calls)  # 15.95 s + a margin
    first = audit.read("s1")[0]
    assert (first["outcome"], first["limit"], first["retry_after"]) == (
        "rate_limited",
        "TPM",
        15.95,
    )


@respx.mock
async def test_long_wait_moves_to_the_next_provider(audit: AuditLog) -> None:
    respx.post(GROQ_URL).mock(return_value=groq_tpm_429("2m10"))
    openrouter = OpenRouterMock(lambda body: completion_reply(json.dumps(DECISION)))
    result = await run(make_chain(audit, openrouter))
    assert result.provider == "openrouter"


@respx.mock
async def test_gone_openrouter_model_is_not_retried(audit: AuditLog) -> None:
    respx.post(GROQ_URL).mock(return_value=rate_limited("3600"))

    def answer(body: dict) -> Reply:
        if body["model"].startswith("openai/"):
            return 404, {"error": {"code": 404, "message": "This model is unavailable"}}, {}
        return completion_reply(json.dumps(DECISION))

    openrouter = OpenRouterMock(answer)
    result = await run(make_chain(audit, openrouter))
    assert result.model == "google/gemma-4-31b-it:free"
    assert [b["model"] for b in openrouter.bodies].count("openai/gpt-oss-120b:free") == 1
    assert ("openrouter", "gone") in [(e["provider"], e["outcome"]) for e in audit.read("s1")]
    assert all(b["max_tokens"] >= 2000 for b in openrouter.bodies)  # reasoning models need room


@respx.mock
async def test_pacer_delays_a_groq_call_instead_of_a_429(audit: AuditLog) -> None:
    from app.infrastructure.llm.pacing import TokenPacer

    respx.post(GROQ_URL).mock(return_value=completion(json.dumps(DECISION)))
    now = [0.0]
    sleeps = Sleeps()

    async def sleep(seconds: float) -> None:
        sleeps.calls.append(seconds)
        now[0] += seconds

    pacer = TokenPacer(default_limit=500, clock=lambda: now[0], sleep=sleep)  # 160 used per call
    chain = LLMChain([Step(GroqProvider("k"))], audit=audit, sleep=sleep, pacer=pacer)
    await chain.complete_json("m", MESSAGES, RouterDecision, max_tokens=400, session_id="s1")
    await chain.complete_json("m", MESSAGES, RouterDecision, max_tokens=400, session_id="s1")
    await chain.complete_json("m", MESSAGES, RouterDecision, max_tokens=400, session_id="s1")
    assert sleeps.calls and sleeps.calls[0] > 0
    assert any(e.get("paced_ms") for e in audit.read("s1"))


def gemini_reply(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": content}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 95,
                "candidatesTokenCount": 35,
                "thoughtsTokenCount": 4,
            },
        },
    )


@respx.mock
async def test_gemini_provider_strict_schema_and_fallback_to_groq(audit: AuditLog) -> None:
    route = respx.post(GEMINI_URL).mock(return_value=gemini_reply(json.dumps(DECISION)))
    chain = LLMChain(
        [
            Step(GeminiProvider("test-gemini-key")),
            Step(GroqProvider("test-groq-key"), "openai/gpt-oss-120b"),
        ],
        audit=audit,
        sleep=no_sleep,
    )
    result = await chain.complete_json(
        "gemini-3.1-flash-lite",
        [{"role": "system", "content": "Route."}, *MESSAGES],
        RouterDecision,
        purpose="router",
        session_id="g1",
    )
    assert result.provider == "gemini" and result.data.entities.location == "Riyadh"
    assert (result.input_tokens, result.output_tokens, result.reasoning_tokens) == (95, 35, 4)
    req = route.calls[0].request
    assert req.headers["x-goog-api-key"] == "test-gemini-key"
    assert "test-gemini-key" not in str(req.url)
    body = json.loads(req.content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert "responseJsonSchema" in body["generationConfig"]
    assert body["systemInstruction"]["parts"][0]["text"] == "Route."

    # On Gemini 429 (quota spent), chain falls back to Groq with the Groq fallback model.
    respx.post(GEMINI_URL).mock(
        return_value=httpx.Response(
            429,
            json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}},
            headers={"retry-after": "3600"},
        )
    )
    groq_route = respx.post(GROQ_URL).mock(return_value=completion(json.dumps(DECISION)))
    fb = await chain.complete_json(
        "gemini-3.1-flash-lite", MESSAGES, RouterDecision, purpose="router", session_id="g2"
    )
    assert fb.provider == "groq" and fb.model == "openai/gpt-oss-120b"
    assert json.loads(groq_route.calls[0].request.content)["model"] == "openai/gpt-oss-120b"
