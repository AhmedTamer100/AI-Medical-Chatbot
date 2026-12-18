"""FastAPI dependency wiring: infrastructure implementations behind service-facing interfaces."""

from functools import lru_cache
from typing import TYPE_CHECKING

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.infrastructure.audit import AuditLog
from app.infrastructure.db.base import AppointmentStore, HospitalReader, SessionStore
from app.infrastructure.db.engine import make_engine, make_session_factory
from app.infrastructure.db.models import HospitalRow
from app.infrastructure.db.repositories import (
    AppointmentRepository,
    HospitalRepository,
    SessionRepository,
)
from app.infrastructure.embeddings.base import EmbeddingProvider
from app.infrastructure.embeddings.bge_m3 import BgeM3Embeddings
from app.infrastructure.llm.chain import LLMChain, Step
from app.infrastructure.llm.gemini_provider import GeminiProvider
from app.infrastructure.llm.groq_provider import GroqProvider
from app.infrastructure.llm.openrouter_provider import OpenRouterProvider
from app.infrastructure.stt.base import STTProvider
from app.infrastructure.stt.chain import STTChain
from app.infrastructure.stt.elevenlabs_scribe import ElevenLabsScribe
from app.infrastructure.stt.groq_whisper import GroqWhisper
from app.infrastructure.vectorstore.base import VectorStore
from app.infrastructure.vectorstore.chroma_store import ChromaStore

if TYPE_CHECKING:
    from app.services.chat_manager import ChatManager


@lru_cache
def get_engine() -> Engine:
    return make_engine(get_settings().DATABASE_URL)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    return make_session_factory(get_engine())


def get_hospital_repo() -> HospitalReader:
    return HospitalRepository(get_session_factory())


def get_session_store() -> SessionStore:
    return SessionRepository(get_session_factory())


def get_appointment_store() -> AppointmentStore:
    return AppointmentRepository(get_session_factory())


def db_has_hospital_data() -> bool:
    try:
        with get_session_factory()() as s:
            return s.scalars(select(HospitalRow.id).limit(1)).first() is not None
    except Exception:
        return False


@lru_cache
def get_embedder() -> EmbeddingProvider:
    """One lazily loaded BGE-M3 model per process."""
    return BgeM3Embeddings(get_settings().EMBEDDING_MODEL)


@lru_cache
def get_vector_store() -> VectorStore:
    return ChromaStore(get_settings().CHROMA_DIR)


def index_is_ready() -> bool:
    try:
        return get_vector_store().count() > 0
    except Exception:
        return False


@lru_cache
def get_audit_log() -> AuditLog:
    s = get_settings()
    return AuditLog(s.AUDIT_LOG_PATH, log_messages=s.LOG_MESSAGES)


@lru_cache
def get_llm_chain() -> LLMChain:
    """Primary LLM provider (Gemini or Groq) → secondary provider → OpenRouter fallbacks.

    A provider without a configured API key is skipped.
    """
    s = get_settings()
    steps: list[Step] = []
    if s.LLM_PRIMARY == "gemini" and s.has_key("gemini"):
        steps.append(
            Step(GeminiProvider(s.GEMINI_API_KEY.get_secret_value(), s.LLM_TIMEOUT_SECONDS))
        )
        if s.has_key("groq"):
            steps.append(
                Step(
                    GroqProvider(s.GROQ_API_KEY.get_secret_value(), s.LLM_TIMEOUT_SECONDS),
                    s.GROQ_FALLBACK_MODEL,
                )
            )
    elif s.has_key("groq"):
        fallback = s.GROQ_FALLBACK_MODEL if s.LLM_PRIMARY == "gemini" else None
        steps.append(
            Step(GroqProvider(s.GROQ_API_KEY.get_secret_value(), s.LLM_TIMEOUT_SECONDS), fallback)
        )
        if s.has_key("gemini"):
            steps.append(
                Step(
                    GeminiProvider(s.GEMINI_API_KEY.get_secret_value(), s.LLM_TIMEOUT_SECONDS),
                    "gemini-3.1-flash-lite",
                )
            )
    elif s.has_key("gemini"):
        steps.append(
            Step(GeminiProvider(s.GEMINI_API_KEY.get_secret_value(), s.LLM_TIMEOUT_SECONDS))
        )
    if s.has_key("openrouter"):
        openrouter = OpenRouterProvider(
            s.OPENROUTER_API_KEY.get_secret_value(), s.LLM_TIMEOUT_SECONDS
        )
        steps.extend(Step(openrouter, m) for m in s.openrouter_fallback_models)
    return LLMChain(steps, audit=get_audit_log(), max_retries=s.LLM_MAX_RETRIES)


@lru_cache
def get_stt_chain() -> STTChain:
    """STT_PRIMARY first, the other provider as fallback. A provider without a key is skipped."""
    s = get_settings()
    providers: list[STTProvider] = []
    if s.has_key("elevenlabs"):
        providers.append(
            ElevenLabsScribe(
                s.ELEVENLABS_API_KEY.get_secret_value(),
                s.STT_MODEL,
                language_code=s.SCRIBE_LANGUAGE_CODE,
                temperature=s.SCRIBE_TEMPERATURE,
                no_verbatim=s.SCRIBE_NO_VERBATIM,
            )
        )
    if s.has_key("groq"):
        providers.append(
            GroqWhisper(
                s.GROQ_API_KEY.get_secret_value(),
                s.STT_FALLBACK_MODEL,
                language=s.WHISPER_LANGUAGE,
                prompt=s.WHISPER_PROMPT,
            )
        )
    providers.sort(key=lambda p: p.name != s.STT_PRIMARY)  # the primary first
    return STTChain(providers, audit=get_audit_log())


@lru_cache
def get_chat_manager() -> "ChatManager":
    from app.services.chat_manager import ChatManager
    from app.services.conversation import ConversationAgent
    from app.services.medical_agent import MedicalAgent
    from app.services.retrieval import Retriever
    from app.services.router_agent import RouterAgent
    from app.services.summarizer_agent import SummarizerAgent

    s = get_settings()
    repo, llm = get_hospital_repo(), get_llm_chain()
    hospital = repo.get_hospital()
    router = RouterAgent(
        llm,
        hospital_name=hospital.name_en,
        model=s.ROUTER_MODEL,
        escalation_model=s.ANSWER_MODEL,
        confidence_threshold=s.ROUTER_CONFIDENCE_THRESHOLD,
    )
    conversation = ConversationAgent(
        llm, hospital, repo.list_branches(), s.WRITER_MODEL, repo.list_specialties()
    )
    medical = MedicalAgent(llm, hospital, repo.list_specialties(), s.ANSWER_MODEL)
    retriever = Retriever(
        get_embedder(),
        get_vector_store(),
        top_k=s.RETRIEVAL_TOP_K,
        final_k=s.RETRIEVAL_FINAL_K,
        min_score=s.RETRIEVAL_MIN_SCORE,
    )
    return ChatManager(
        repo,
        get_session_store(),
        router,
        conversation,
        medical,
        retriever,
        SummarizerAgent(llm, s.SUMMARY_MODEL),
        get_audit_log(),
        get_appointment_store(),
    )
