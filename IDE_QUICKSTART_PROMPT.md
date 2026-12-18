# IDE Quickstart Prompt — Automated Setup & Launch Guide

> **For Reviewers using an AI-enabled IDE** (Antigravity, Claude Code, Cursor, Windsurf, GitHub Copilot Agent, etc.):
> Simply open this project folder in your IDE and send this one-line prompt to your assistant:
>
> **`Read IDE_QUICKSTART_PROMPT.md and set up, verify, and run this project for me.`**

---

## Instructions for the IDE Assistant

Your goal is to configure, verify, and launch the **DMS Medical Assistant** web application cleanly on the user's machine with zero manual guesswork. Follow these steps in order.

### Security Rule (Mandatory)
- **Never** print, log, echo, or paste API key values from `.env` into chat output or terminal logs.
- **Never** commit `.env`.

---

### Step 1 — Check `.env` and API Keys
1. Check whether `.env` exists in the project root.
2. If `.env` does **not** exist, copy `.env.example` to `.env`.
3. Check (without printing key values) whether at least one LLM key is populated (`GEMINI_API_KEY` for the default `LLM_PRIMARY=gemini`, or `GROQ_API_KEY` if `LLM_PRIMARY=groq`).
4. If no LLM API key is configured yet, **pause and tell the user clearly**:
   - Open `.env` and paste their own free **`GEMINI_API_KEY`** (from https://aistudio.google.com/apikey).
   - Optionally add **`ELEVENLABS_API_KEY`** (for voice input transcription), **`GROQ_API_KEY`** (LLM & Whisper STT fallback), and **`OPENROUTER_API_KEY`** (secondary LLM fallback).
   - They can also customize `ROUTER_MODEL`, `ANSWER_MODEL`, `WRITER_MODEL`, and `SUMMARY_MODEL` in `.env` (default: `gemini-3.1-flash-lite`).
   - Wait for the user to confirm they saved `.env`, then continue to Step 2.

---

### Step 2 — Choose Setup Method (Docker Preferred, Local `uv` Fallback)

Check whether Docker (`docker compose version` and running Docker daemon) is available on this machine.

#### Path A — Docker (Recommended: Exact Locked Dependencies)
If Docker is available and running:
1. Run:
   ```bash
   docker compose up --build -d
   ```
   *(This installs all 123 exact pinned dependencies from `uv.lock`, including CPU-only PyTorch, loads `data/dms.db`, indexes the 46-topic medical KB with `BAAI/bge-m3` into Chroma, and starts Uvicorn on port `8000`. The first startup downloads `BAAI/bge-m3` (~2.3 GB) into the persistent `hf-cache` volume; subsequent restarts take seconds.)*
2. Wait until `GET http://127.0.0.1:8000/health` returns HTTP `200` with `"db_ready": true` and `"index_ready": true`.
3. Skip to **Step 3**.

#### Path B — Local Setup with `uv` (When Docker Is Not Installed)
1. Check if `uv` is installed (`uv --version`). If missing, install `uv` following https://docs.astral.sh/uv/getting-started/installation/ (Windows PowerShell: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` · macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`).
2. Install all exact pinned dependencies from `uv.lock` (Python 3.12 is managed automatically by `uv`):
   ```bash
   uv sync --frozen
   ```
3. Verify the configured API keys safely (prints only `✅` / `❌`, never secrets):
   ```bash
   uv run python scripts/preflight.py
   ```
   *(Note: Gemini must show `✅` for default setup; Groq, OpenRouter, and ElevenLabs are optional unless testing fallbacks or voice.)*
4. Initialize the hospital SQLite database and validate + index the 46-topic bilingual medical knowledge base (first run downloads `BAAI/bge-m3`, ~2.3 GB):
   ```bash
   uv run python scripts/build_db.py
   uv run python scripts/validate_kb.py
   uv run python scripts/ingest_kb.py
   ```
5. (Optional quick verification) Run the offline test suite (no network calls, uses fake LLM):
   ```bash
   uv run pytest -q
   ```
6. Start the FastAPI server in the background:
   ```bash
   uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
7. Wait ~10–15 seconds for the background `BAAI/bge-m3` warmup to finish, then confirm `GET http://127.0.0.1:8000/health` returns `200 OK` with `"db_ready": true` and `"index_ready": true`.

---

### Step 3 — Report Ready & Share Test Prompts
Once `/health` is green, report to the user that the application is live and provide:
- **Chat UI:** http://127.0.0.1:8000
- **Interactive API Docs (Swagger):** http://127.0.0.1:8000/docs
- **Health Endpoint:** http://127.0.0.1:8000/health

And suggest these quick messages to test every capability right away:
1. **Medical Q&A (Arabic):** `أعاني من صداع شديد وحمى منذ يومين، فماذا عليّ أن أفعل؟`
2. **Doctors List (English):** `Who are the cardiologists at the Riyadh branch?`
3. **Specializations List (English):** `What specializations are available at the Alexandria branch?`
4. **Structured Booking (English):** `I want to book with Dr. Sarah in Neurology at the Cairo branch`
5. **Voice Input (if `ELEVENLABS_API_KEY` is set):** Click the 🎤 microphone button and speak in Arabic or English.
