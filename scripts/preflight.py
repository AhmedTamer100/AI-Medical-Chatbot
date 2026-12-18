"""Preflight: check each API key with the cheapest authenticated request.

Prints ✅/❌ and a reason per provider. Never prints key values.
Run: uv run python scripts/preflight.py
"""

import io
import sys
import wave
from collections.abc import Callable
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings, get_settings  # noqa: E402

TIMEOUT = httpx.Timeout(20.0)
REQUIRED_GROQ_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")

CheckResult = tuple[bool, str]


def _detail(resp: httpx.Response) -> str:
    """Short error reason from a response body (provider messages, not our keys)."""
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:200]
    err = body.get("error") or body.get("detail") or body
    if isinstance(err, dict):
        return str(err.get("message") or err.get("status") or err)[:200]
    return str(err)[:200]


def check_gemini(settings: Settings) -> CheckResult:
    key = settings.GEMINI_API_KEY.get_secret_value()
    if not key:
        return False, "GEMINI_API_KEY is empty"
    resp = httpx.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": key},
        params={"pageSize": 100},
        timeout=TIMEOUT,
    )
    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code}: {_detail(resp)}"
    ids = {
        m.get("name", "").removeprefix("models/")
        for m in resp.json().get("models", [])
        if isinstance(m, dict)
    }
    wanted = {
        m.removeprefix("models/")
        for m in (
            settings.ROUTER_MODEL,
            settings.ANSWER_MODEL,
            settings.SUMMARY_MODEL,
            settings.WRITER_MODEL,
        )
        if m.startswith(("gemini-", "models/gemini-"))
    }
    missing = sorted(wanted - ids)
    if missing:
        return False, f"key OK, but models not available: {', '.join(missing)}"
    shown = ", ".join(sorted(wanted)) if wanted else "key verified"
    return True, f"key OK; {len(ids)} models; found {shown}"


def check_groq(settings: Settings) -> CheckResult:
    key = settings.GROQ_API_KEY.get_secret_value()
    if not key:
        return False, "GROQ_API_KEY is empty"
    resp = httpx.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {key}"},
        timeout=TIMEOUT,
    )
    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code}: {_detail(resp)}"
    ids = {m.get("id") for m in resp.json().get("data", [])}
    wanted = {
        *REQUIRED_GROQ_MODELS,
        settings.GROQ_FALLBACK_MODEL,
        settings.STT_FALLBACK_MODEL,
    }
    if settings.LLM_PRIMARY == "groq":
        wanted |= {settings.ROUTER_MODEL, settings.ANSWER_MODEL, settings.WRITER_MODEL}
    missing = sorted(wanted - ids)
    if missing:
        return False, f"key OK, but models not available: {', '.join(missing)}"
    return True, f"key OK; {len(ids)} models; found {', '.join(sorted(wanted))}"


def check_openrouter(settings: Settings) -> CheckResult:
    key = settings.OPENROUTER_API_KEY.get_secret_value()
    if not key:
        return False, "OPENROUTER_API_KEY is empty (optional: app runs without fallback)"
    resp = httpx.get(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {key}"},
        timeout=TIMEOUT,
    )
    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code}: {_detail(resp)}"
    data = resp.json().get("data", {})
    parts = ["key OK"]
    free = data.get("free_model_daily_requests")
    if isinstance(free, dict):
        parts.append(
            f"free-model requests today: {free.get('remaining')} remaining "
            f"of {free.get('limit')} (used {free.get('used')})"
        )
    if data.get("limit_remaining") is not None:
        parts.append(f"credit limit remaining: {data['limit_remaining']}")
    return True, "; ".join(parts)


def _silent_wav(seconds: float = 1.0, rate: int = 16_000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def check_elevenlabs(settings: Settings) -> CheckResult:
    key = settings.ELEVENLABS_API_KEY.get_secret_value()
    if not key:
        return False, "ELEVENLABS_API_KEY is empty"
    headers = {"xi-api-key": key}
    resp = httpx.get("https://api.elevenlabs.io/v1/user", headers=headers, timeout=TIMEOUT)
    if resp.status_code == 200:
        tier = (resp.json().get("subscription") or {}).get("tier", "unknown")
        return True, f"key OK (GET /v1/user); subscription tier: {tier}"

    # Restricted keys may lack user_read; prove STT access directly with 1 s of silence.
    user_reason = f"/v1/user refused (HTTP {resp.status_code}: {_detail(resp)})"
    resp = httpx.post(
        "https://api.elevenlabs.io/v1/speech-to-text",
        headers=headers,
        data={"model_id": settings.STT_MODEL, "tag_audio_events": "false"},
        files={"file": ("silence.wav", _silent_wav(), "audio/wav")},
        timeout=httpx.Timeout(60.0),
    )
    if resp.status_code == 200:
        return True, f"{user_reason}; speech-to-text with {settings.STT_MODEL} OK"
    return False, f"{user_reason}; speech-to-text HTTP {resp.status_code}: {_detail(resp)}"


def _scrub(text: str, settings: Settings) -> str:
    """Belt and braces: never let a key value reach stdout."""
    for secret in (
        settings.GEMINI_API_KEY,
        settings.GROQ_API_KEY,
        settings.OPENROUTER_API_KEY,
        settings.ELEVENLABS_API_KEY,
    ):
        value = secret.get_secret_value()
        if value:
            text = text.replace(value, "***")
    return text


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    checks: list[tuple[str, Callable[[Settings], CheckResult]]] = [
        ("Gemini", check_gemini),
        ("Groq", check_groq),
        ("OpenRouter", check_openrouter),
        ("ElevenLabs", check_elevenlabs),
    ]
    print("DMS Medical Assistant — preflight")
    print("=" * 40)
    all_ok = True
    for name, check in checks:
        try:
            ok, reason = check(settings)
        except httpx.HTTPError as exc:
            ok, reason = False, f"network error: {type(exc).__name__}"
        all_ok &= ok
        print(f"{'✅' if ok else '❌'} {name:<11} {_scrub(reason, settings)}")
    print("=" * 40)
    print("All checks passed." if all_ok else "Some checks failed; see reasons above.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
