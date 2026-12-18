"""Live UI demo: start the app, drive the chat page in headless Edge, save screenshots.

The Arabic clip is fed to the browser's fake microphone, so the voice turn uses the real mic
button → /api/v1/voice/transcribe → auto-send path. Uses live providers (ElevenLabs + about
5 Groq requests for "all", 2 for "booking"). Playwright is not a project dependency:

  uv run --with playwright python scripts/ui_demo.py [CLIP.wav] [all|booking]

CLIP defaults to tests/fixtures/audio/arabic_cough.wav ("عندي كحة ناشفة بقالها تلات أسابيع،
أعمل إيه؟", Windows TTS voice Microsoft Hoda, ar-EG). Screenshots go to docs/screenshots/.
"""

import contextlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

CLIP = str(
    Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/audio/arabic_cough.wav").resolve()
)
SHOTS = Path("docs/screenshots")
URL = "http://127.0.0.1:8765"

server = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8765", "--log-level", "warning"]
)
try:
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{URL}/health", timeout=1)
            break
        except Exception:
            time.sleep(1)
    print("server up")
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=True,
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={CLIP}%noloop",
            ],
        )
        ctx = browser.new_context(
            viewport={"width": 900, "height": 1150}, permissions=["microphone"]
        )
        page = ctx.new_page()
        log = []

        def on_response(resp):
            if "/api/v1/" in resp.url and resp.request.method == "POST":
                with contextlib.suppress(Exception):  # non-JSON bodies are skipped
                    log.append((resp.url.split("/api/v1/")[1], resp.json()))

        page.on("response", on_response)
        page.goto(URL)
        page.evaluate("localStorage.clear()")
        page.reload()
        page.wait_for_function(
            "document.getElementById('hospital-name').textContent !== 'Medical Assistant'"
        )

        def bots():
            return page.locator(".msg.bot").count()

        def wait_reply(n):
            page.wait_for_function(
                "n => document.querySelectorAll('.msg.bot').length > n"
                " && !document.querySelector('.bubble.typing')",
                arg=n,
                timeout=180_000,
            )
            page.wait_for_timeout(300)

        def shot(name):
            page.locator(".app").screenshot(path=str(SHOTS / name))
            print("saved", name)

        def say(text):
            n = bots()
            page.fill("#input", text)
            page.press("#input", "Enter")
            wait_reply(n)

        MODE = sys.argv[2] if len(sys.argv) > 2 else "all"
        if MODE == "all":
            # 1. voice: Arabic clip through the mic button, auto-sent, medical answer
            n = bots()
            page.click("#mic")
            page.wait_for_timeout(6500)
            page.click("#mic")
            wait_reply(n)
            shot("1_voice_medical_answer.png")

            # 2. list_doctors cards
            say("Who are the neurologists at the Cairo branch?")
            shot("2_list_doctors.png")

        # 3. select_doctor cards
        say("I want to book with Dr. Sarah in Cairo")
        shot("3_select_doctor.png")

        # 4. click a doctor card → booking card
        n = bots()
        page.locator(".msg.bot").last.locator("button.card", has_text="Sarah Hassan").click()
        wait_reply(n)
        shot("4_booking_card.png")

        # 5. show JSON on the booking reply
        page.locator(".msg.bot").last.locator(".json-toggle").click()
        page.locator(".chat").evaluate("c => c.scrollTop = c.scrollHeight")
        page.wait_for_timeout(200)
        shot("5_show_json.png")

        Path(f"docs/screenshots/demo_log_{MODE}.json").write_text(
            json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        session = page.evaluate("localStorage.getItem('dms_session_id')")
        print("session", session)
        browser.close()
finally:
    server.terminate()
    server.wait(timeout=15)
    print("server stopped")
