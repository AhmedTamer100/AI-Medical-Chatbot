"""Compare speech-to-text configs on real Egyptian recordings (one pass per config per clip).

    uv run python scripts/compare_stt.py [--clips "tests/fixtures/audio/egyptian_*.m4a"]
                                         [--configs a b c d e]

Configs:
  a  Scribe v3, default (language auto-detected)        ← the app's current setting
  b  Scribe v3, language_code="ar"
  c  Scribe v3, language_code="arz" (Egyptian Arabic, ISO-639-3; skipped if rejected)
  d  Scribe v3, temperature=0, no_verbatim=false
  e  Groq whisper-large-v3-turbo, language="ar", Egyptian-dialect prompt

Writes docs/notes/stt_comparison.md (table) and logs/stt_comparison.jsonl (raw results).
A quota or credit error stops the run (CLAUDE.md key rules); finished results are kept and
a re-run skips them. Keys are read from .env and never printed.
"""

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.infrastructure.stt.chain import strip_bidi_controls  # noqa: E402
from app.services.language import dialect_markers, normalize_ar  # noqa: E402

SCRIBE_URL = "https://api.elevenlabs.io/v1/speech-to-text"
WHISPER_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
EGYPTIAN_PROMPT = "انا عايز أحجز مع دكتور، عندي كحة جامدة من امبارح"
CONFIGS: dict[str, dict] = {
    "a": {"provider": "scribe", "label": "Scribe v3 default", "fields": {}},
    "b": {"provider": "scribe", "label": "Scribe v3 + ar", "fields": {"language_code": "ar"}},
    "c": {"provider": "scribe", "label": "Scribe v3 + arz", "fields": {"language_code": "arz"}},
    "d": {
        "provider": "scribe",
        "label": "Scribe v3, temp 0, verbatim",
        "fields": {"temperature": "0", "no_verbatim": "false"},
    },
    "e": {
        "provider": "whisper",
        "label": "Whisper turbo + ar + prompt",
        "fields": {"language": "ar", "prompt": EGYPTIAN_PROMPT},
    },
}
# Egyptian words the user listed, plus the dialect-marker lexicon the app already uses.
EGYPTIAN_WORDS = ["عايز", "عاوز", "جامد", "جامدة", "امبارح", "إمبارح", "بقالي", "بقاله", "ازاي",
                  "دلوقتي", "كده", "مش", "اوي", "أوي", "بتاع", "فين", "ايه", "إيه"]  # fmt: skip
MIME = {".m4a": "audio/mp4", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".webm": "audio/webm",
        ".ogg": "audio/ogg"}  # fmt: skip
OUT_JSONL = ROOT / "logs" / "stt_comparison.jsonl"
OUT_MD = ROOT / "docs" / "notes" / "stt_comparison.md"


class QuotaStop(Exception):
    pass


def egyptian_words(text: str) -> list[str]:
    norm = f" {normalize_ar(text)} "
    found = [normalize_ar(w) for w in EGYPTIAN_WORDS if f" {normalize_ar(w)} " in norm]
    return list(dict.fromkeys([*found, *dialect_markers(text)]))  # one entry per word


def scribe(client: httpx.Client, key: str, model: str, audio: Path, fields: dict) -> dict:
    data = {"model_id": model, "tag_audio_events": "false", **fields}
    files = {"file": (audio.name, audio.read_bytes(), MIME.get(audio.suffix, "audio/mp4"))}
    resp = client.post(SCRIBE_URL, headers={"xi-api-key": key}, data=data, files=files)
    if resp.status_code == 402 or "quota" in resp.text.lower() or "credit" in resp.text.lower():
        raise QuotaStop(f"ElevenLabs quota/credits: HTTP {resp.status_code}")
    if resp.status_code != 200:
        return {"error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
    body = resp.json()
    return {"text": body.get("text", ""), "language": body.get("language_code"),
            "duration_s": body.get("audio_duration_secs")}  # fmt: skip


def whisper(client: httpx.Client, key: str, model: str, audio: Path, fields: dict) -> dict:
    files = {"file": (audio.name, audio.read_bytes(), MIME.get(audio.suffix, "audio/mp4"))}
    data = {"model": model, "response_format": "verbose_json", "temperature": "0", **fields}
    resp = client.post(
        WHISPER_URL, headers={"Authorization": f"Bearer {key}"}, data=data, files=files
    )
    if resp.status_code == 429:
        raise QuotaStop(f"Groq rate limit on {model}: {resp.headers.get('retry-after', '?')} s")
    if resp.status_code != 200:
        return {"error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
    body = resp.json()
    return {"text": body.get("text", ""), "language": body.get("language"),
            "duration_s": body.get("duration")}  # fmt: skip


def load_done() -> dict[tuple[str, str], dict]:
    if not OUT_JSONL.exists():
        return {}
    rows = [json.loads(line) for line in OUT_JSONL.read_text(encoding="utf-8").splitlines()]
    return {(r["clip"], r["config"]): r for r in rows}


def write_report(rows: dict[tuple[str, str], dict], clips: list[Path], configs: list[str]) -> None:
    lines = [
        "# Speech-to-text comparison on Egyptian recordings",
        "",
        "One pass per config per clip (`scripts/compare_stt.py`). ✅ = keeps Egyptian words "
        "(listed after the transcript); ❌ = none kept (rewritten to MSA or lost).",
        "",
        "| Clip | " + " | ".join(f"{c}) {CONFIGS[c]['label']}" for c in configs) + " |",
        "|---|" + "---|" * len(configs),
    ]
    totals = dict.fromkeys(configs, 0)
    for clip in clips:
        cells = []
        for c in configs:
            r = rows.get((clip.name, c))
            if r is None:
                cells.append("—")
            elif "error" in r:
                cells.append(f"skipped: {r['error'][:60]}")
            else:
                words = r["egyptian_words"]
                totals[c] += len(words)
                mark = "✅" if words else "❌"
                cells.append(f"{mark} {r['text']}<br>*{', '.join(words) or 'none'}*")
        lines.append(f"| {clip.name} | " + " | ".join(cells) + " |")
    lines += ["", "Egyptian words kept, all clips: "
              + ", ".join(f"{c}) {totals[c]}" for c in configs)]  # fmt: skip
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", default="tests/fixtures/audio/egyptian_*.m4a")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    args = parser.parse_args()

    clips = sorted(Path(p) for p in glob.glob(str(ROOT / args.clips)))
    if not clips:
        print(f"no clips match {args.clips}")
        return 1
    s = get_settings()
    keys = {"scribe": s.ELEVENLABS_API_KEY.get_secret_value(),
            "whisper": s.GROQ_API_KEY.get_secret_value()}  # fmt: skip
    models = {"scribe": s.STT_MODEL, "whisper": s.STT_FALLBACK_MODEL}
    done = load_done()
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=120) as client, OUT_JSONL.open("a", encoding="utf-8") as out:
        for clip in clips:
            for c in args.configs:
                if (clip.name, c) in done:
                    continue
                cfg = CONFIGS[c]
                call = scribe if cfg["provider"] == "scribe" else whisper
                started = time.perf_counter()
                try:
                    result = call(
                        client, keys[cfg["provider"]], models[cfg["provider"]], clip, cfg["fields"]
                    )
                except QuotaStop as stop:
                    print(f"STOP: {stop}. Finished results are kept; re-run to continue.")
                    write_report(done, clips, args.configs)
                    return 2
                if "text" in result:
                    result["text"] = strip_bidi_controls(result["text"])
                    result["egyptian_words"] = egyptian_words(result["text"])
                row = {"clip": clip.name, "config": c, **result,
                       "latency_ms": int((time.perf_counter() - started) * 1000)}  # fmt: skip
                done[(clip.name, c)] = row
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{clip.name} {c}: {result.get('text', result.get('error'))}")
    write_report(done, clips, args.configs)
    print(f"table: {OUT_MD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
