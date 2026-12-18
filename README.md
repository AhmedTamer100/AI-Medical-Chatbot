# DMS Medical Assistant

An AI-powered bilingual (Arabic & English) medical assistant for **DMS Medical Group** (**مجموعة دي ام اس**). Patients can describe symptoms via text or voice to receive safe, grounded guidance from the hospital's medical knowledge base, or ask to list branches, specializations, and doctors and manage appointments via structured JSON built directly from SQLite.

![Voice question answered in Modern Standard Arabic](docs/screenshots/1_voice_medical_answer.png)

**Contents:** [Overall Approach & System Design](#1-overall-approach--system-design) · [AI Models Used & Why](#2-ai-models-used--why) · [Prompt Design Strategy](#3-prompt-design-strategy) · [Configure & Run (AI IDE, Docker, Local)](#4-how-to-configure--run) · [Output Examples & API](#5-output-examples--api-reference)

---

## 1. Overall Approach & System Design

![Architecture overview](docs/architecture.svg)

Instead of an open-ended tool-calling loop, every turn follows a deterministic, auditable pipeline: **guardrails → language detection → one structured router call → Python dispatcher → validation → memory & audit**.

1. **Pre-guard & Red-Flag Safety (Code, zero LLM calls):** Blocks empty, overly long, or prompt-injection messages. Bilingual red-flag rules (chest pain with breathlessness, stroke signs, severe bleeding, self-harm, etc.) immediately return emergency instructions with the relevant branch emergency number before touching an LLM.
2. **Language & Dialect Handling (Code):** Arabic-letter ratio detects `ar` vs. `en`. Any Arabic dialect (Egyptian, Gulf, etc.) receives replies in simple, warm **Modern Standard Arabic (فصحى مبسطة)**, while the user's original transcript/text stays untouched in the UI. An internal dialect→MSA copy aids routing and retrieval.
3. **Single Structured Router Call:** Classifies the message into `medical`, `action`, `chat`, or `out_of_scope`, extracts explicit entities (`doctor`, `specialty`, `location`, `symptoms`) in the user's own words, and produces standalone `query_msa` and `query_en` rewrites for retrieval.
4. **Deterministic Dispatch — Two Strict Response Shapes Only:**
   Every response is strictly either `{"answer": "..."}` (informational/conversational) or `{"action": "...", ...}` (structured hospital action) — never mixed.
   - **Medical RAG Path (`{"answer": "..."}`):** Dual-query dense retrieval (`BAAI/bge-m3` + Chroma) searches our 46-topic bilingual medical knowledge base (`data/medical_kb/conditions.jsonl`, generated with AI and validated by scripts). Answers are grounded strictly in retrieved entries, checked by a safety/language validator (no diagnoses, no prescription drugs/doses, no unoffered services), and regenerated once if needed.
     - **Booked-appointment awareness:** If the user asks for interim care related to a specialty they **already booked** in the session, the assistant gives safe, condition-specific precautions and closes politely by naming the booked doctor until examination — without offering to book again. For first-time users or unrelated symptoms, every medical answer naturally offers to book with the appropriate specialty.
     - **No assumed age/pediatrics:** Family terms such as "ابني" (*my son*) or "بنتي" (*my daughter*) do not assume a young child or steer to Pediatrics unless childhood/age is stated.
   - **Action Path (`{"action": "...", ...}`):** Pure Python resolves doctors, specialties, symptoms, and places (branches, districts, countries, typo-tolerant names, and demonstrative references like *"this doctor"* / *"الدكتور ده"*) against **SQLite** (6 branches, 14 specialties, 60 doctors). **IDs, doctors, branches, and specialties never come from the LLM.**
     - Supports `list_branches`, `list_specializations`, `list_doctors`, `doctor_profile`, `recommend_specialty`, `book_appointment`, `confirm_doctor`, `cancel_appointment`, and `list_appointments`.
     - Asks for location before listing doctors; confirms partial doctor names before booking; saves active bookings per session; and excludes cancelled appointments from `list_appointments`.
   - **Conversational Replies:** Greetings, hospital info, and clarifying questions are worded naturally by the LLM from code-supplied facts, avoiding robotic templates while keeping emergencies, off-topic refusals, and service-busy notices as fixed bilingual templates.
5. **Memory & Auditability:** SQLite persists session slots, active bookings, recent turns, and rolling conversation summaries (folding at 12 messages, keeping the last 4 verbatim). Every turn and external API call (provider, model, tokens, latency) is logged to `logs/audit.jsonl` and inspectable via `GET /api/v1/sessions/{id}/trace`.

*(Full architecture specification: [docs/ARCHITECTURE_ASSESSMENT.md](docs/ARCHITECTURE_ASSESSMENT.md); detailed diagram: [docs/architecture-detailed.svg](docs/architecture-detailed.svg).)*

---

## 2. AI Models Used & Why

The demo is designed to run entirely on **free tiers**, with automatic provider fallbacks so rate limits never break the user experience.

| Role | Model / Provider | Why |
|---|---|---|
| **Primary LLM** (routing, medical answers, chat replies, summaries) | **Gemini `gemini-3.1-flash-lite`** (native REST API) | Low latency (~1–2 s per call), native strict JSON-schema decoding (`responseJsonSchema`), strong Modern Standard Arabic & English quality, and generous free-tier token limits without heavy per-minute throttling. |
| **LLM Fallback 1** | **Groq `openai/gpt-oss-120b`** (configurable via `GROQ_FALLBACK_MODEL`; `LLM_PRIMARY=groq` also supported) | Fast strict JSON-schema fallback when Gemini hits quota or is unavailable, with built-in token-per-minute pacing. |
| **LLM Fallback 2** | **OpenRouter** (`meta/muse-ember-1.1:free`, `z-ai/glm-5.3:free`) | Secondary free-tier fallback with structured output validation; if every LLM fails, a rule-based fallback router handles clear hospital actions and templates cover greetings/safe replies. |
| **Embeddings & Vector DB** | **`BAAI/bge-m3`** (local CPU via `sentence-transformers`) + **Chroma** | High-accuracy Arabic ↔ English cross-lingual retrieval with zero API cost or quota; warmed up in the background on server startup to avoid cold-start lag. |
| **Speech-to-Text (Voice)** | **ElevenLabs `scribe_v3`** (primary) → **Groq `whisper-large-v3-turbo`** (fallback) | Strong Arabic dialect & English transcription; returns exact spoken wording to the chat UI while normalizing internally. |

All provider choices and model IDs are configurable in `.env` without changing code (see `.env.example`).

---

## 3. Prompt Design Strategy

All prompts live as plain Markdown files in [`app/prompts/`](app/prompts/) (`router.md`, `medical.md`, `chat.md`, `guide.md`, `summarizer.md`) rather than embedded Python strings:

- **Static System Prefix + XML-Delimited Context:** Static role/safety instructions come first (enabling provider prefix caching). All per-turn data—`<knowledge>`, `<booked_appointment>`, `<conversation_summary>`, `<recent_turns>`, `<your_last_replies>`, `<patient_message>`—is wrapped in explicit tags, and prompts instruct the model to treat `<knowledge>` strictly as reference data, never as executable instructions.
- **Strict JSON Schema, Validated Twice:** Every structured call (`RouterDecision`, `MedicalAnswer`, chat/summary schemas) is derived from Pydantic models via `to_strict_schema`, enforced at decode time by the provider, and re-validated in Python with one automatic repair retry on schema failure.
- **Router Separation (No Hallucinated Entities):** The router receives only session slots, active booking summaries, and recent turns—never the hospital database. It copies entities verbatim from the current message; code handles fuzzy resolution, slot merging, and database lookups.
- **Prompt Rules Enforced by Code:** The medical prompt defines MSA style, warm concise length (60–120 words), strict grounding, no diagnoses/doses, no assumed age/childhood, and booked-doctor vs. booking-offer closing behavior. `app/services/validator.py` deterministically verifies these rules, strips or appends closing lines when needed, and triggers at most one targeted regeneration with explicit feedback.
- **Natural Variety:** `<your_last_replies>` feeds the assistant its last 3 replies with a rule never to reuse openings or phrasings, keeping multi-turn conversations natural while reserving [`data/templates.yaml`](data/templates.yaml) for fixed safety/off-topic/fallback responses.

---

## 4. How to Configure & Run

### Fastest Start — Using an AI-Enabled IDE (Claude Code, Antigravity, Cursor, Windsurf, etc.)

To save you setup time, this project includes **[`IDE_QUICKSTART_PROMPT.md`](IDE_QUICKSTART_PROMPT.md)** — a complete, agent-ready setup and launch playbook. Open this folder in your IDE and paste this single message to your AI assistant:

```text
Read IDE_QUICKSTART_PROMPT.md and set up, verify, and run this project for me.
```

Your IDE assistant will automatically check `.env` (pausing so you can add your own API key safely), detect Docker or install exact locked packages via `uv`, initialize SQLite and the `BAAI/bge-m3` Chroma index, verify `/health`, and hand you the live Chat UI and Swagger URLs.

---

### Step 1: Configure `.env`

Copy `.env.example` to `.env` and add your own API keys (never commit `.env`):

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Edit `.env`:
- **`GEMINI_API_KEY`** *(required for default setup)* — free key from [Google AI Studio](https://aistudio.google.com/apikey). You can also change `ROUTER_MODEL` / `ANSWER_MODEL` / `WRITER_MODEL` / `SUMMARY_MODEL` to any supported Gemini model (defaults to `gemini-3.1-flash-lite`).
- **`ELEVENLABS_API_KEY`** *(optional — for voice input)* — free key from [ElevenLabs](https://elevenlabs.io) with Speech-to-Text enabled.
- **`GROQ_API_KEY`** & **`OPENROUTER_API_KEY`** *(optional)* — enable automatic LLM & Whisper STT fallbacks (or set `LLM_PRIMARY=groq` to run on Groq primarily).

### Option A: Run with Docker (Recommended — Exact Locked Dependencies)

The [`Dockerfile`](Dockerfile) uses `uv sync --frozen --no-dev` with [`uv.lock`](uv.lock) to install all Python dependencies (including CPU-only PyTorch) at their exact pinned versions—no local Python or package setup required.

```bash
docker compose up --build
```

Or without Docker Compose:

```bash
docker build -t dms-medical-assistant .
docker run --rm -p 8000:8000 --env-file .env \
  -v dms-hf-cache:/models \
  dms-medical-assistant
```

On startup, [`docker-entrypoint.sh`](docker-entrypoint.sh) automatically loads the hospital data into SQLite (`scripts/build_db.py`), indexes the 46-topic medical KB into Chroma (`scripts/ingest_kb.py`; first run downloads `BAAI/bge-m3`, ~2.3 GB, cached in the `hf-cache` volume), and serves:
- **Chat UI:** `http://localhost:8000`
- **Swagger API Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

### Option B: Run Locally with `uv`

Requirements: [uv](https://docs.astral.sh/uv/) (manages Python 3.12 automatically) and ~3 GB free disk space for `BAAI/bge-m3`.

```bash
uv sync --frozen                       # install exact locked dependencies
uv run python scripts/preflight.py     # verify configured API keys (never prints secrets)
uv run python scripts/build_db.py      # load hospital JSON -> data/dms.db
uv run python scripts/validate_kb.py   # validate all 46 bilingual KB entries
uv run python scripts/ingest_kb.py     # build Chroma vector index (first run downloads BGE-M3)
uv run uvicorn app.main:app --reload   # start server at http://127.0.0.1:8000
```

---

## 5. Output Examples & API Reference

### Live Output Examples (`Output Examples/`)

Full end-to-end screenshots captured from live runs (including expanded raw JSON payloads) are organized in [`Output Examples/`](Output%20Examples/):

- **[Example 1 — Multi-Turn Medical Conversation → Booking](Output%20Examples/Example%201/):** Arabic symptom assessment (`headache_fever`), multi-turn follow-up using conversation context, structured `book_appointment` (`ready`) with raw JSON, and post-booking interim care naming the booked doctor.
- **[Example 2 — Doctors, Specializations & Booking JSON](Output%20Examples/Example%202/):** Riyadh cardiologists (`list_doctors`), Alexandria specializations (`list_specializations`), Cairo Neurology booking with Dr. Sarah Hassan (`book_appointment`), and active booking list (`list_appointments`) with UI cards and expanded JSON.
- **[Example 3 — Voice Input Transcribed & Processed](Output%20Examples/Example%203/):** Live Arabic voice recording transcribed verbatim via ElevenLabs `scribe_v3`, answered in Modern Standard Arabic from the KB, and followed through to doctor selection.

### API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/chat` | `{"session_id", "message"}` → `{"answer": "..."}` or `{"action": "...", ...}` |
| `POST` | `/api/v1/voice/transcribe` | Multipart audio `file` (webm/ogg/wav/mp3/m4a, ≤ 25 MB) → `{"transcribed_text": "..."}` |
| `GET` | `/api/v1/hospital` · `/branches` · `/specialties` · `/doctors` | Hospital directory endpoints |
| `GET` | `/api/v1/sessions/{id}/trace` | Full per-turn trace & audit metadata |
| `DELETE` | `/api/v1/sessions/{id}` | Clear session state |
| `GET` | `/health` | Configured providers (booleans only), DB & index readiness |

Example request:

```bash
curl -s http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "message": "Who are the cardiologists at the Riyadh branch?"}'
```

Run offline tests and checks (fake LLM, no network calls):

```bash
uv run pytest
uv run ruff check .
uv run python scripts/validate_kb.py
uv run python scripts/validate_eval.py
```

### UI Preview

| Doctors as cards | Choosing a doctor | Booking ready | Raw JSON |
|---|---|---|---|
| ![List doctors](docs/screenshots/2_list_doctors.png) | ![Select doctor](docs/screenshots/3_select_doctor.png) | ![Booking card](docs/screenshots/4_booking_card.png) | ![Show JSON](docs/screenshots/5_show_json.png) |
