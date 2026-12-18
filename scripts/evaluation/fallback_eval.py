"""Fallback part: provider failures simulated in process (no network, no quota).

1. Groq's daily limit is used up (429, long Retry-After) → the OpenRouter step answers.
2. Invalid JSON from the model → one repair request → valid.
3. Every LLM provider fails → the rule-based router still answers clear requests (a doctor
   list), a health question gets the safe medical fallback, a greeting its template, and
   only a message nothing can answer gets the bilingual "service busy" template.
4. ElevenLabs Scribe is out of credits → Groq Whisper transcribes.
"""

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.domain.hospital import HospitalDataset
from app.infrastructure.audit import AuditLog
from app.infrastructure.db.engine import init_db, make_engine, make_session_factory
from app.infrastructure.db.repositories import (
    HospitalRepository,
    SessionRepository,
    load_hospital_dataset,
)
from app.infrastructure.llm.base import LLMError, LLMResult
from app.infrastructure.llm.chain import LLMChain, Step
from app.infrastructure.stt.base import STTError, Transcript
from app.infrastructure.stt.chain import STTChain
from app.services.chat_manager import ChatManager
from app.services.conversation import ConversationAgent
from app.services.medical_agent import MedicalAgent
from app.services.router_agent import RouterAgent
from app.services.summarizer_agent import SummarizerAgent
from app.services.templates import render
from scripts.evaluation.common import ROOT


class Probe(BaseModel):
    ok: bool


class FailingLLM:
    def __init__(self, name: str, kind: str = "rate_limited", retry_after: float = 3600) -> None:
        self.name, self.kind, self.retry_after = name, kind, retry_after

    async def complete_json(self, model, messages, schema, **kwargs):  # noqa: ANN001, ANN003
        raise LLMError(
            self.kind,  # type: ignore[arg-type]
            "simulated: daily request limit reached",
            provider=self.name,
            model=model,
            status=429,
            retry_after=self.retry_after,
            reason="requests per day",
        )


class ScriptedLLM:
    """Returns invalid output `bad` times, then a valid Probe."""

    def __init__(self, name: str, bad: int = 0) -> None:
        self.name, self.bad, self.calls = name, bad, 0

    async def complete_json(self, model, messages, schema, **kwargs):  # noqa: ANN001, ANN003
        self.calls += 1
        if self.calls <= self.bad:
            raise LLMError(
                "invalid_output", "not JSON", provider=self.name, model=model, raw_output="{ok:"
            )
        return LLMResult(data=schema(ok=True), provider=self.name, model=model)


class FakeSTT:
    def __init__(self, name: str, fail: bool) -> None:
        self.name, self.model, self.fail = name, f"{name}-model", fail

    async def transcribe(self, audio: bytes, filename: str, content_type: str) -> Transcript:
        if self.fail:
            raise STTError("quota", "simulated: credits used up", provider=self.name, status=402)
        return Transcript(text="عندي كحة", provider=self.name, model=self.model, language="ar")


def _manager(tmp: Path, llm: LLMChain, audit: AuditLog) -> ChatManager:
    engine = make_engine(f"sqlite:///{(tmp / 'fallback.db').as_posix()}")
    init_db(engine)
    dataset = HospitalDataset.model_validate_json(
        (ROOT / "data/hospital/hospital_group.json").read_text(encoding="utf-8")
    )
    load_hospital_dataset(engine, dataset)
    factory = make_session_factory(engine)
    repo = HospitalRepository(factory)
    hospital = repo.get_hospital()
    return ChatManager(
        repo,
        SessionRepository(factory),
        RouterAgent(llm, hospital.name_en, "router-model", "answer-model", 0.7),
        ConversationAgent(llm, hospital, repo.list_branches(), "summary-model"),
        MedicalAgent(llm, hospital, repo.list_specialties(), "answer-model"),
        retriever=_NoEntries(),  # type: ignore[arg-type]
        summarizer=SummarizerAgent(llm, "summary-model"),
        audit=audit,
    )


class _NoEntries:
    """Retrieval stand-in (no model download): the medical model fails before it matters."""

    def retrieve(self, queries: list[str], lang: str) -> list:  # noqa: ARG002
        return []


async def _run() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    async def no_sleep(_: float) -> None:
        return None

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        tmp = Path(d)
        audit = AuditLog(tmp / "audit.jsonl")

        chain = LLMChain(
            [Step(FailingLLM("groq")), Step(ScriptedLLM("openrouter"), "meta/muse-ember-1.1:free")],
            audit=audit,
            sleep=no_sleep,
        )
        r = await chain.complete_json("openai/gpt-oss-20b", [], Probe, purpose="router")
        out.append(
            {
                "name": "Groq daily limit reached → OpenRouter answers",
                "ok": r.provider == "openrouter",
                "detail": f"answered by {r.provider}/{r.model}",
            }
        )

        scripted = ScriptedLLM("groq", bad=1)
        chain = LLMChain([Step(scripted)], audit=audit, sleep=no_sleep)
        r = await chain.complete_json("openai/gpt-oss-20b", [], Probe, purpose="router")
        out.append(
            {
                "name": "Invalid JSON → one repair request → valid",
                "ok": r.data.ok and scripted.calls == 2,
                "detail": f"{scripted.calls} requests",
            }
        )

        dead = LLMChain(
            [Step(FailingLLM("groq")), Step(FailingLLM("openrouter"), "m:free")],
            audit=audit,
            sleep=no_sleep,
        )
        manager = _manager(tmp, dead, audit)
        cases = [
            ("ar", "من هم أطباء طب العيون في فرع الجيزة؟", "list_doctors", "doctor list"),
            (
                "en",
                "Who are the cardiologists at the Riyadh branch?",
                "list_doctors",
                "doctor list",
            ),
            ("en", "I have a headache", "medical_fallback", "safe medical reply"),
            ("ar", "مرحبا", "greeting", "greeting template"),
            ("en", "tell me something interesting", "service_busy", "service busy"),
        ]
        for i, (lang, text, expected, label) in enumerate(cases):
            response = await manager.run(f"fallback-{i}", text)
            got = getattr(response, "action", None) or _template_of(response, lang, manager)
            out.append(
                {
                    "name": f"Every LLM provider fails → {label} ({lang}: {text[:30]})",
                    "ok": got == expected,
                    "detail": f"{got}: " + str(getattr(response, "answer", ""))[:70],
                }
            )

        stt = STTChain([FakeSTT("elevenlabs", fail=True), FakeSTT("groq", fail=False)], audit)
        t = await stt.transcribe(b"RIFF", "a.wav", "audio/wav")
        out.append(
            {
                "name": "ElevenLabs out of credits → Groq Whisper transcribes",
                "ok": t.provider == "groq" and bool(t.text),
                "detail": f"transcribed by {t.provider}",
            }
        )
    return out


def _template_of(response: Any, lang: str, manager: ChatManager) -> str:
    """Which fixed reply an answer is (or "written")."""
    answer = getattr(response, "answer", "")
    name = manager.hospital.name_ar if lang == "ar" else manager.hospital.name_en
    if answer == render("service_busy", lang):
        return "service_busy"
    if answer.startswith(render("medical_fallback", lang, hospital_name=name)):
        return "medical_fallback"
    if answer == render("greeting", lang, hospital_name=name):
        return "greeting"
    return "written"


def run(path: Path) -> list[dict[str, Any]]:
    rows = asyncio.run(_run())
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows
