# DMS Medical Assistant — System Architecture & Design

A bilingual (Arabic & English) AI medical assistant for **DMS Medical Group** (**مجموعة دي ام اس**). Patients describe symptoms by text or voice to receive safe, knowledge-grounded medical guidance, or request hospital information and appointments backed by deterministic SQLite lookups and strict JSON response schemas.

### Architecture Overview
![Architecture overview](architecture.svg)

### Detailed Component Flow
![Architecture detailed](architecture-detailed.svg)

---

## 1. System Overview & Key Design Decisions

Every user turn passes through two zero-token deterministic checks (**pre-guard / red-flag safety** and **language detection**), followed by **one structured router call** (`gemini-3.1-flash-lite`, strict JSON schema) and a plain Python orchestrator (`ChatManager`).

- **Medical questions** take the **RAG path**: local `BAAI/bge-m3` embeddings search a 46-topic bilingual medical knowledge base in Chroma, and `gemini-3.1-flash-lite` writes a concise, empathetic, grounded response.
- **Action requests** (listing branches, specializations, doctors, doctor profiles, booking, confirming, cancelling, or viewing active appointments) take a **deterministic path**: the LLM only extracts entity strings, while Python resolves them against SQLite and builds the JSON payload so IDs and doctors are never hallucinated.
- **Every response** is validated against Pydantic contracts, language rules, and medical safety checks, and recorded in a structured JSONL audit log.

| Decision | Choice | Rationale |
|---|---|---|
| **Backend stack** | Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2.0, `uv` | Async HTTP, automatic OpenAPI docs, type-safe validation, reproducible lockfile |
| **Control flow** | Single structured router call → explicit Python dispatcher (no open agent loop) | Deterministic branching, predictable latency, lower token usage, zero hallucinated tool calls |
| **Action integrity** | Structured JSON built purely in Python from SQLite rows | Guarantees every branch, specialty, doctor, and appointment ID exists in the database |
| **Primary LLM** | Gemini `gemini-3.1-flash-lite` (native REST `responseJsonSchema`) | Fast (~1–2 s), strong Arabic MSA & English quality, native strict JSON decoding, high free-tier headroom |
| **Provider resilience** | Chain of Responsibility: Gemini → Groq (`openai/gpt-oss-120b`) → OpenRouter (`meta/muse-ember-1.1:free`, `z-ai/glm-5.3:free`) → rule-based fallback router + templates | Graceful handling of 429 rate limits, timeouts, and provider outages on free tiers |
| **Embeddings & vector DB** | Local `BAAI/bge-m3` (`sentence-transformers`) + persistent Chroma | Strong Arabic ↔ English cross-lingual retrieval with zero external embedding cost or quota; preloaded in the background on startup |
| **Persistence** | SQLite (hospital directory, sessions, rolling summaries, active/cancelled appointments) | Zero external DB setup; ORM-ready for future PostgreSQL migration |
| **Language policy** | Code-based Arabic-letter ratio detection; Arabic dialects → Modern Standard Arabic; English → English | Instant, zero-token detection; natural MSA responses while preserving original user input in the UI |
| **Voice input** | ElevenLabs `scribe_v3` primary, Groq `whisper-large-v3-turbo` fallback | Accurate Arabic dialect & English transcription with automatic fallback |
| **Web UI** | Lightweight HTML/CSS/JS served by FastAPI | Full RTL/LTR support, clickable doctor/booking cards, raw JSON inspector, and browser microphone capture in one service |

---

## 2. Requirements Traceability

| Assessment Requirement | Implementation |
|---|---|
| Context-aware multi-turn conversation (Arabic & English) | Persistent SQLite `SessionState` (slots, active bookings, unfolded turns, rolling summary) + router standalone query rewriting (§8) |
| Empathetic symptom assessment + booking suggestion | Medical RAG pipeline + context-aware closing rule (booking offer when unbooked; booked-doctor care closing when already booked) (§5, §6) |
| Grounded in the hospital's own medical dataset | 46-topic bilingual KB in Chroma (`data/medical_kb/conditions.jsonl`); strict prompt grounding + safety/length validator (§6, §7) |
| Clear separation between medical Q&A and structured actions | Discriminated Pydantic union `AnswerResponse \| ActionResponse` — never mixed (§4) |
| Hospital data (branches, specializations, doctors) | Seeded synthetic dataset (`data/hospital/hospital_group.json`) loaded into SQLite: 6 branches, 14 specialties, 60 doctors (§7) |
| Intelligent booking flow with verified hospital data | Multi-turn slot filling, fuzzy AR/EN resolver, partial-name confirmation, active booking persistence, and cancellation (§8) |
| Voice input (optional) | `POST /api/v1/voice/transcribe` → `{"transcribed_text": "..."}` fed directly into `/api/v1/chat` (§4) |
| Reproducible setup & documentation | `Dockerfile` (`uv sync --frozen` from `uv.lock`), `docker-compose.yml`, `.env.example`, `README.md`, and automated test suite (§9) |

---

## 3. End-to-End Request Pipeline

| Stage | Responsibility | LLM Calls |
|---|---|---|
| **0 · Voice (optional)** | Browser captures audio → `POST /api/v1/voice/transcribe` → ElevenLabs `scribe_v3` (fallback Groq Whisper) → returns verbatim `{"transcribed_text": "..."}`. | 0 |
| **1 · Pre-guard & Red Flags** | Blocks empty, oversized (>2,000 chars), or prompt-injection inputs. Scans raw + normalized text against a bilingual red-flag lexicon (chest pain with breathlessness, stroke signs, severe bleeding, self-harm, etc.) and immediately returns emergency instructions with branch emergency numbers. | 0 |
| **2 · Language & Normalization** | Detects `ar` vs. `en` via Arabic-letter ratio (respecting explicit user overrides like *"answer in English"*). Produces an internal dialect→MSA normalized copy for routing and retrieval while keeping the user's raw text intact in the chat. | 0 |
| **3 · Direct Interactions** | Handles doctor card clicks (`doctor_id`), appointment cancel clicks (`appointment_id`), and `Yes`/`No` confirmations for pending booking or cancellation prompts directly in code. | 0 |
| **4 · Router Agent** | Single `gemini-3.1-flash-lite` structured call returning `route` (`medical \| action \| chat \| out_of_scope`), `action`, verbatim `entities` (`doctor`, `specialty`, `location`, `symptoms`), `uses_context`, `urgency`, `complexity`, standalone `query_msa` / `query_en`, and `confidence`. Sees session slots, active bookings, summary, and recent turns — never the hospital DB. | 1 |
| **5A · Medical RAG Path** | Embeds `query_en` + `query_msa` with `BAAI/bge-m3` → Chroma top-10 → deduplicates bilingual pairs → top-4 above similarity threshold `0.59` (with automatic context-rescue retry from recent user turns if a follow-up omits the condition). Generates a grounded `MedicalAnswer`, passing `<booked_appointment>` if an active booking already covers the specialty. | 1 |
| **5B · Action Path** | Resolves specialties (explicit → symptom lexicon → KB fallback → session slot), places (branches, districts, countries, typo-tolerant cities), and doctors (exact, fuzzy, ordinals like *"the second one"*, and single-candidate demonstratives like *"this doctor"* / *"الدكتور ده"*). Builds structured JSON directly from SQLite; uses `WRITER_MODEL` for clarifying questions from code-supplied facts. | 0–1 |
| **5C · Conversation Path** | Handles greetings, thanks, hospital overview questions, and unoffered-service explanations via fresh LLM replies grounded in hospital metadata (avoiding repetition via `<your_last_replies>`). Off-topic messages return a fixed bilingual refusal template. | 0–1 |
| **6 · Validation Layer** | Verifies Pydantic schemas, confirms every returned DB ID exists in SQLite, checks language/MSA purity, enforces safety rules (no diagnosis, dosing, prescription drugs, or unoffered services), and verifies the closing rule (booking offer vs. booked doctor). Regenerates once with targeted feedback on real failures, falling back safely if still invalid. | 0 (1 on retry) |
| **7 · Memory & Audit** | Persists updated slots, active bookings, and turns to SQLite (folding older turns into a concise summary at 12 messages, keeping the last 4 verbatim). Writes a full JSONL trace entry to `logs/audit.jsonl`. | 0 (1 every ~4 exchanges for summary) |

---

## 4. API & Response Contract

All endpoints are served under `/api/v1` with interactive OpenAPI documentation at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/chat` | Main chat endpoint (`{"session_id", "message", ...}`) |
| `POST` | `/api/v1/voice/transcribe` | Audio upload (webm/ogg/wav/mp3/m4a, ≤ 25 MB) → `{"transcribed_text"}` |
| `GET` | `/api/v1/hospital` · `/branches` · `/specialties` · `/doctors` | Hospital directory queries |
| `GET` | `/api/v1/sessions/{id}/trace` | Per-turn execution trace and audit metadata |
| `DELETE` | `/api/v1/sessions/{id}` | Reset a conversation session |
| `GET` | `/health` | Provider configuration status (booleans only), DB and vector index readiness |

### Strict Dual Response Shape
`ChatResponse` is a Pydantic discriminated union (`AnswerResponse | ActionResponse`), making mixed responses structurally impossible:

1. **Medical / Conversational Answer:**
   ```json
   { "answer": "..." }
   ```
2. **Structured Action Response:**
   - Actions: `list_branches`, `list_specializations`, `list_doctors`, `doctor_profile`, `select_doctor`, `confirm_doctor`, `book_appointment`, `cancel_appointment`, `list_appointments`.
   - Statuses: `ready`, `needs_selection`, `needs_confirmation`, `cancelled`, `not_found`, `not_available_here`.
   - Structured UI metadata (no prose inside JSON): `*_ar` localized names, `specialties` (with `hint`, `hint_ar`, `recommended`), `match_source` (`explicit | symptoms | context`), `location_scope` (`branch | country`), `no_branch_in_city`, `available_doctors`, `alternative_specialty` / `alternative_doctors`, `first_contact_doctors`, and `sorted_by: "years_experience"`.

```json
{
  "action": "book_appointment",
  "status": "ready",
  "hospital_id": "DMS",
  "hospital": "DMS Medical Group - Cairo Branch",
  "hospital_ar": "مجموعة دي ام اس - فرع القاهرة",
  "branch_id": "CAI",
  "branch": "Cairo",
  "branch_ar": "القاهرة",
  "specialty_id": "NEURO",
  "specialty": "Neurology",
  "specialty_ar": "الأمراض العصبية",
  "doctor_id": "D-CAI-NEURO-01",
  "doctor_name": "Dr. Sarah Hassan",
  "doctor_name_ar": "د. سارة حسن"
}
```

---

## 5. LLM Configuration & Resilience

### Models (Configurable via `.env`)

| Role | Default Model | Configuration |
|---|---|---|
| Router (`ROUTER_MODEL`) | `gemini-3.1-flash-lite` | Strict JSON schema, temp `0.0`, minimal thinking |
| Medical Answer (`ANSWER_MODEL`) | `gemini-3.1-flash-lite` | Strict JSON schema, temp `0.4`, minimal thinking (`low` thinking + 2,048 output headroom for high-complexity cases) |
| Chat & Clarifications (`WRITER_MODEL`) | `gemini-3.1-flash-lite` | Strict JSON schema, temp `0.7`, minimal thinking, ≤ 60 words |
| Memory Summarizer (`SUMMARY_MODEL`) | `gemini-3.1-flash-lite` | Strict JSON schema, ≤ 120-word rolling summary |

### Fallback Chain & Graceful Degradation

```text
1. Gemini (gemini-3.1-flash-lite, native REST + x-goog-api-key header)
      ↓  (on 429 daily quota, 5xx, timeout, or failed JSON repair)
2. Groq (openai/gpt-oss-120b, strict JSON schema + sliding-window TPM pacer)
      ↓
3. OpenRouter (meta/muse-ember-1.1:free → z-ai/glm-5.3:free)
      ↓
4. Rule-based fallback router (for clear actions) & safe bilingual templates
```

- Short rate-limit waits (`Retry-After` / `retryDelay` ≤ 20 s) retry the same provider; longer waits (exhausted daily quota) fail over immediately.
- Invalid JSON outputs trigger one automatic repair prompt before failing over.
- Every LLM and STT attempt records provider, model, token counts, latency, and outcome to `logs/audit.jsonl`.

---

## 6. Language, Safety & Prompt Engineering

### Language Policy
- **Arabic (any dialect — Egyptian, Gulf, Levantine, MSA)** → simple, warm **Modern Standard Arabic (فصحى مبسطة)**, enforced by Arabic-letter ratio and dialect-marker scanning in the validator.
- **English** → plain, everyday English.
- Explicit requests (*"answer in English"*, *"رد بالعربي"*) override session language.

### Medical Safety & Grounding Controls
- **Zero-LLM Emergency Fast Path:** Red-flag symptoms bypass the LLM completely and return emergency guidance with local emergency numbers (`123` Egypt, `997` Saudi Arabia, `998` UAE), reinforced by a secondary `urgency == "emergency"` check from the router and medical agent.
- **Strict Grounding:** Medical replies draw only from retrieved KB entries. Topics outside the KB receive explicit uncertainty, brief universal care guidance, and a safe fallback specialty (explicit child terms → `PED`, pregnancy → `OBGYN`, otherwise `IM`).
- **No Diagnosis or Dosing:** Regex and lexicon validators block definitive diagnoses, medicine doses (`mg`, `ملغ`, schedules), prescription drug names, and unoffered services (e.g., dentists, physiotherapists).
- **Booked-Appointment Awareness:**
  - When no active booking matches the medical topic (first-time visit, cancelled booking, or an unrelated condition), the answer ends with a natural booking offer naming the suggested specialty and hospital.
  - When an active booking already covers the specialty/condition, `<booked_appointment>` is supplied: the assistant gives safe interim care, closes politely by naming the booked doctor until examination, and never asks to book again.
- **No Assumed Age or Childhood:** Family terms such as `"ابني"` (*my son*) or `"بنتي"` (*my daughter*) are addressed faithfully (`"ابنك"` / `"your son"`) and never assumed to be a young child (`"طفلك"`) or routed to Pediatrics unless childhood/age is stated.
- **Prompt Isolation:** External Markdown prompts (`app/prompts/*.md`) place static instructions first and wrap untrusted/dynamic content in XML tags (`<knowledge>`, `<patient_message>`, `<recent_turns>`, `<booked_appointment>`), instructing the model to treat knowledge entries strictly as reference data.

---

## 7. RAG Pipeline & Synthetic Dataset

### Retrieval Architecture
- **Embeddings:** `BAAI/bge-m3` (1024-dim normalized vectors, cosine similarity) running locally on CPU and preloaded asynchronously on server startup (`PRELOAD_EMBEDDINGS=true`) so the first medical query experiences no cold-start delay.
- **Chunking & Indexing:** Section-aware chunks (1 chunk per entry per language for standard entries; recursive section split with 80-token overlap if >600 tokens). `scripts/ingest_kb.py` hashes text + metadata so re-runs only embed changed entries.
- **Dual-Query Search + Context Rescue:** Searches Chroma with both `query_en` and `query_msa`, deduplicates language copies, keeps the top 4 above `0.59`, and retries against recent symptom-bearing user turns when a follow-up question omits the condition.

### Datasets (`data/`)
All synthetic datasets are validated automatically by scripts and unit tests:
- **Hospital Directory (`data/hospital/hospital_group.json` → SQLite):** 1 hospital group (DMS Medical Group), 6 branches (Cairo, Alexandria, Giza, Riyadh, Jeddah, Dubai), 14 specialties with AR/EN aliases, and 60 doctors with experience, languages, and working days.
- **Medical Knowledge Base (`data/medical_kb/conditions.jsonl`):** 46 approved bilingual topics (including `suspected_fracture`, `headache_fever`, `persistent_cough`, `chest_pain`, etc.), each validated by `scripts/validate_kb.py` for schema, word count, MSA purity, red flags, and zero doses/drugs.
- **Lexicons (`data/lexicons/`):** `red_flags.json`, `dialect_to_msa.json`, `dialect_markers.json`, `prescription_drugs.json`, `unoffered_services.json`, `symptom_to_specialty.json` (including two-specialty "when to choose" hints such as `PULM` vs. `ENT` for cough), and `locations.json` (branches, districts, countries, and cities without a branch).
- **Evaluation Sets (`data/eval/`):** `routing.jsonl` (122 messages), `retrieval.jsonl` (65 queries covering all 46 topics + out-of-KB negatives), and `conversations.yaml` (29 multi-turn scenarios).

---

## 8. Doctor Matching, Booking & Session Memory

### Resolution Rules
1. **Specialty:** Explicit specialty → symptom lexicon → KB retrieval on symptom-only queries → session active specialty slot → ask user.
2. **Location:** Branch city or district → that branch; country → all its branches; city without a branch → its country (`no_branch_in_city`); single close typo → auto-resolved (e.g., `"الجيرة"` → الجيزة) or confirmed (*"Did you mean…?"*). Doctors are never listed before a location is known.
3. **Doctor Selection & Confirmation:**
   - Doctors are ordered by `years_experience` within each branch (honestly noting we do not rank doctors when asked for the "best").
   - When two specialties fit (e.g., cough → Pulmonology & ENT), both groups are shown with "when to choose" hints; severity or direct symptom terms mark the primary as `recommended`.
   - Direct `ready` booking occurs only for an exact full name, a pick from the last shown list (including ordinals or single-candidate demonstratives), a partial name paired with specialty/branch, or a UI card click. Ambiguous or partial names trigger `select_doctor` or `confirm_doctor` (`Yes`/`No`).
4. **Appointments Lifecycle:** Every `ready` booking is persisted in SQLite (`appointments`). `cancel_appointment` requires confirmation before marking `cancelled`, and `list_appointments` returns **only active (`booked`) appointments** (excluding cancelled ones).

### Conversation Memory
`SessionState` persists in SQLite (`session_id`, `language`, `recent_turns`, `summary`, `slots`, `last_candidates`, `pending`, `disclaimer_shown`):
- Prompts receive `summary` plus all unfolded messages (clipped smoothly to stay within ~1,200 tokens; never dropping recent turns).
- At 12 unfolded messages, `SUMMARY_MODEL` folds older turns into `summary`, keeping the latest 4 messages verbatim.
- Medical turns store an internal topic prefix (never shown to the user) so follow-ups like *"is it contagious?"* resolve cleanly.

---

## 9. Project Structure & Packaging

```text
dms-medical-chatbot/
├── Dockerfile · docker-compose.yml · docker-entrypoint.sh · .dockerignore
├── pyproject.toml · uv.lock · .env.example · README.md
├── app/
│   ├── main.py                   FastAPI app factory, exception handlers, static UI, BGE-M3 warmup
│   ├── core/                     config.py (pydantic-settings), logging.py, exceptions.py, dependencies.py
│   ├── api/v1/                   chat.py, voice.py, hospital.py, sessions.py, health.py
│   ├── domain/                   Pydantic contracts: responses, routing, medical, hospital, appointments, session
│   ├── services/                 chat_manager, router/medical/summarizer/conversation agents, retrieval,
│   │                             language, safety, validator, memory, confirmation, fallback_router, actions/
│   ├── infrastructure/           llm/ (gemini, groq, openrouter, chain, pacing, schema),
│   │                             embeddings/ (bge_m3), vectorstore/ (chroma), db/ (SQLAlchemy), stt/, audit
│   └── prompts/                  router.md, medical.md, chat.md, guide.md, summarizer.md
├── data/                         hospital/, medical_kb/, lexicons/, eval/, templates.yaml
├── scripts/                      preflight, build_db, validate_kb, ingest_kb, run_eval, check_quota
├── static/                       index.html, app.js, style.css
├── tests/                        unit/ & integration/ (370 offline tests with fake LLM & mocked transports)
└── docs/                         ARCHITECTURE_ASSESSMENT.md, architecture(-detailed).svg, screenshots/
```

**Dependency direction:** `api/v1 → services → domain`; `infrastructure` implements service-facing protocols (`base.py`) wired via FastAPI dependency injection (`app/core/dependencies.py`). Services never import provider SDKs directly, enabling fast, zero-network unit and integration tests.

**Docker packaging:** `Dockerfile` installs all locked dependencies via `uv sync --frozen --no-dev` from `uv.lock` (CPU-only PyTorch on Linux), mounts `data/`, `logs/`, and a persistent Hugging Face cache volume, initializes SQLite and Chroma idempotently on startup, and injects API keys strictly at runtime via `.env`.
