"""Show what is left today on each provider before a live job. Never prints key values.

Groq: one tiny chat request per model (counts as 1 request each) to read the
x-ratelimit-* headers. OpenRouter: GET /api/v1/key (free, no model request).

  uv run python scripts/check_quota.py                 # ROUTER, ANSWER and WRITER models
  uv run python scripts/check_quota.py --skip-groq     # OpenRouter only
"""

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
)


def groq(model: str, key: str) -> None:
    r = httpx.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Reply with: ok"}],
            "max_completion_tokens": 16,
            "reasoning_effort": "low",
            "include_reasoning": False,
        },
        timeout=20,
    )
    print(f"groq {model}: HTTP {r.status_code}")
    for h in HEADERS:
        if h in r.headers:
            print(f"  {h}: {r.headers[h]}")
    if r.status_code == 429 and "retry-after" in r.headers:
        print(f"  retry-after: {r.headers['retry-after']}s")


def openrouter(key: str) -> None:
    r = httpx.get(
        "https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}, timeout=20
    )
    if r.status_code != 200:
        print(f"openrouter: HTTP {r.status_code}")
        return
    free = r.json().get("data", {}).get("free_model_daily_requests", {})
    print(f"openrouter free requests today: {free.get('remaining')} of {free.get('limit')} left")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-groq", action="store_true")
    args = parser.parse_args()
    s = get_settings()
    if not args.skip_groq and s.has_key("groq"):
        for model in dict.fromkeys([s.ROUTER_MODEL, s.ANSWER_MODEL, s.WRITER_MODEL]):
            groq(model, s.GROQ_API_KEY.get_secret_value())
    if s.has_key("openrouter"):
        openrouter(s.OPENROUTER_API_KEY.get_secret_value())
    return 0


if __name__ == "__main__":
    sys.exit(main())
