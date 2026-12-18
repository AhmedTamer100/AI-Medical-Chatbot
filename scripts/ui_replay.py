"""Screenshot recorded conversations in the real chat page, with no LLM calls.

Starts the app, opens the page in headless Edge and types each user message of a saved
conversation (docs/eval_runs/conversations.jsonl, written by the live eval run). Playwright
answers POST /api/v1/chat with the JSON the live API returned for that turn, so the page
renders the exact real responses; everything else (static files, /api/v1/hospital) is the
running app. Playwright is not a project dependency:

  uv run --with playwright python scripts/ui_replay.py CONVERSATION_ID [...] [--runs FILE]

Screenshots go to docs/screenshots/<conversation id>.png.
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Route, sync_playwright

RUNS = Path("docs/eval_runs/conversations.jsonl")
SHOTS = Path("docs/screenshots")
URL = "http://127.0.0.1:8766"


def latest(conv_id: str, runs: Path = RUNS) -> dict:
    rows = [json.loads(line) for line in runs.read_text(encoding="utf-8").splitlines()]
    found = [r for r in rows if r["id"] == conv_id]
    if not found:
        raise SystemExit(f"{conv_id} is not in {runs}; run the live eval first")
    return found[-1]


def main(ids: list[str], runs: Path = RUNS, shots: Path = SHOTS) -> None:
    command = [sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8766"]
    server = subprocess.Popen([*command, "--log-level", "warning"])
    try:
        for _ in range(90):
            try:
                urllib.request.urlopen(f"{URL}/health", timeout=1)
                break
            except Exception:
                time.sleep(1)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            for conv_id in ids:
                conv = latest(conv_id, runs)
                replies = [t["response"] for t in conv["turns"]]

                def fulfil(route: Route, _request: object, replies: list[dict] = replies) -> None:
                    route.fulfill(status=200, json=replies.pop(0))

                page = browser.new_page(viewport={"width": 900, "height": 1400})
                page.route("**/api/v1/chat", fulfil)
                page.goto(URL)
                page.evaluate("localStorage.clear()")
                page.reload()
                page.wait_for_function(
                    "document.getElementById('hospital-name').textContent !== 'Medical Assistant'"
                )
                for i, turn in enumerate(conv["turns"]):
                    page.fill("#input", turn["user"])
                    page.click("#send")
                    page.wait_for_function(
                        "n => document.querySelectorAll('.msg.bot').length > n"
                        " && !document.querySelector('.bubble.typing')",
                        arg=i + 1,
                    )
                page.wait_for_timeout(300)
                height = page.evaluate("document.getElementById('chat').scrollHeight")
                page.set_viewport_size({"width": 900, "height": min(max(900, height + 260), 4000)})
                shots.mkdir(parents=True, exist_ok=True)
                out = shots / f"{conv_id}.png"
                page.screenshot(path=str(out), full_page=True)
                print(f"saved {out}")
                page.close()
            browser.close()
    finally:
        server.terminate()


if __name__ == "__main__":
    args = sys.argv[1:]
    runs, shots = RUNS, SHOTS
    if "--runs" in args:
        i = args.index("--runs")
        runs, shots = Path(args[i + 1]), Path(args[i + 1]).parent
        del args[i : i + 2]
    main(args, runs, shots)
