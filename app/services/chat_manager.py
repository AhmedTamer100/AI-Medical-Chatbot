"""The orchestrator: one chat turn, top to bottom (ARCHITECTURE.md §2).

pre_guard → red flags → language → session → route → dispatch (action | chat | medical)
→ validate → remember (fold old turns into the summary when due) → save → audit → return.
One router call, then plain Python.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import TypeAdapter

from app.domain.appointments import Appointment
from app.domain.hospital import Doctor
from app.domain.responses import (
    AnswerResponse,
    BookAppointment,
    CancelAppointment,
    ChatResponse,
    ConfirmDoctor,
    SelectDoctor,
    dump_response,
)
from app.domain.routing import Entities, Route, RouterDecision, Urgency
from app.domain.session import Pending, SessionState
from app.infrastructure.audit import AuditLog
from app.infrastructure.db.base import AppointmentStore, HospitalReader, SessionStore
from app.infrastructure.llm.base import LLMError
from app.infrastructure.llm.chain import AllProvidersFailed
from app.services import memory
from app.services.actions.appointments import cancelled, confirm_cancel
from app.services.actions.booking import ready
from app.services.actions.common import (
    ActionContext,
    ActionOutcome,
    GuideRequest,
    explicit_entities,
)
from app.services.actions.dispatcher import dispatch
from app.services.actions.matching import recommended_first
from app.services.actions.places import PlaceResolver
from app.services.actions.resolver import Resolver
from app.services.actions.symptoms import (
    SymptomMatch,
    fallback_specialty,
    hints_for,
    is_child,
    match_symptoms,
)
from app.services.confirmation import yes_no
from app.services.conversation import ConversationAgent, hospital_name
from app.services.fallback_router import FallbackRouter
from app.services.language import Lang, detect, dialect_to_msa, requested_language
from app.services.medical_agent import BookedDoctor, MedicalAgent, SpecialtyOption
from app.services.retrieval import RetrievedEntry, Retriever
from app.services.router_agent import RouterAgent
from app.services.safety import RedFlagMatch, emergency_reply, pre_guard, red_flags
from app.services.summarizer_agent import SummarizerAgent
from app.services.templates import render
from app.services.validator import check_action_ids, fallback, finalize, problems

log = logging.getLogger(__name__)
_VALIDATE = TypeAdapter(ChatResponse)


@dataclass
class TurnTrace:
    """What happened in this turn, for the audit log and /sessions/{id}/trace."""

    lang: Lang
    path: str = ""
    decision: RouterDecision | None = None
    red_flag: RedFlagMatch | None = None
    error: str | None = None
    medical: dict[str, Any] = field(default_factory=dict)  # retrieval, issues, fixes, sources
    dropped_entities: list[str] = field(default_factory=list)  # copied from context, not said
    memory_note: str = ""  # prefix for the stored assistant turn, e.g. the topic answered
    guide: dict[str, Any] | None = None  # an LLM-worded action reply: situation, written
    fallback_router: bool = False  # the LLM router was unreachable; rules decided
    folded: bool = False


class ChatManager:
    def __init__(
        self,
        repo: HospitalReader,
        sessions: SessionStore,
        router: RouterAgent,
        conversation: ConversationAgent,
        medical: MedicalAgent,
        retriever: Retriever,
        summarizer: SummarizerAgent,
        audit: AuditLog,
        appointments: AppointmentStore | None = None,
    ) -> None:
        self.repo = repo
        self.sessions = sessions
        self.router = router
        self.conversation = conversation
        self.medical = medical
        self.retriever = retriever
        self.summarizer = summarizer
        self.audit = audit
        self.resolver = Resolver(repo)
        self.places = PlaceResolver(repo, self.resolver)
        self.hospital = repo.get_hospital()
        self.appointments = appointments
        self.fallback_router = FallbackRouter(repo, self.places)

    async def run(
        self,
        session_id: str,
        message: str,
        doctor_id: str | None = None,
        appointment_id: int | None = None,
    ) -> ChatResponse:
        """One turn. `doctor_id` / `appointment_id`: the user clicked a doctor card (book it)
        or a booking (cancel it, after a yes); the message is then only shown in the chat."""
        started = time.perf_counter()
        session = self.sessions.load(session_id) or SessionState(session_id=session_id)
        lang = self._language(message, session)
        trace = TurnTrace(lang=lang)
        pending, session.pending = session.pending, None  # a yes / no counts once

        response = self._guard(message, lang, session, trace)
        if response is None:
            response = await self._direct(
                message, lang, session, trace, pending, doctor_id, appointment_id
            )
        if response is None:
            response = await self._route_and_dispatch(message, lang, session, trace)
        response = _VALIDATE.validate_python(response)
        self._after(session, response)

        session.language = lang
        memory.remember(session, message, trace.memory_note + describe(response))
        await self._fold(session, trace)
        self.sessions.save(session)
        self._audit(session_id, message, response, trace, started)
        return response

    # --- steps ---------------------------------------------------------------------------

    def _language(self, message: str, session: SessionState) -> Lang:
        requested = requested_language(message)
        if requested:
            session.language_override = requested
        return session.language_override or detect(message, fallback=session.language)

    def _guard(
        self, message: str, lang: Lang, session: SessionState, trace: TurnTrace
    ) -> ChatResponse | None:
        guard = pre_guard(message)
        if guard.blocked:
            trace.path = f"blocked:{guard.reason}"
            return AnswerResponse(answer=guard.message(lang, hospital_name(self.hospital, lang)))
        flag = red_flags(message)
        if flag:
            trace.path, trace.red_flag = f"red_flag:{flag.category}", flag
            return AnswerResponse(answer=self._emergency(flag, lang, session))
        return None

    async def _direct(
        self,
        message: str,
        lang: Lang,
        session: SessionState,
        trace: TurnTrace,
        pending: Pending | None,
        doctor_id: str | None,
        appointment_id: int | None,
    ) -> ChatResponse | None:
        """Turns that need no router: a card click, or yes / no to the last question."""
        ctx = self._context(message, Entities(), lang, session)
        if doctor_id and (d := self.repo.get_doctor(doctor_id)):
            trace.path = "click:book"
            return await self._finish(ready(ctx, d), message, lang, session, trace)
        if appointment_id is not None and (a := self._booked(appointment_id, session)):
            trace.path = "click:cancel"
            return await self._finish(confirm_cancel(ctx, a), message, lang, session, trace)
        answer = yes_no(message) if pending else None
        if pending is None or answer is None:
            return None
        trace.path = f"confirm:{pending.kind}:{answer}"
        if pending.kind == "book":
            d = self.repo.get_doctor(pending.doctor_id or "")
            if d is None:
                return None
            if answer == "yes":
                return await self._finish(ready(ctx, d), message, lang, session, trace)
            outcome = ActionOutcome(
                AnswerResponse(answer=render("declined_doctor", lang)),
                candidates=[],
                guide=GuideRequest("declined_doctor", self._doctor_facts(d, lang)),
            )
            return await self._finish(outcome, message, lang, session, trace)
        a = self._booked(pending.appointment_id, session)
        if a is None or self.appointments is None:
            return None
        if answer == "yes":
            done = self.appointments.set_status(a.id, "cancelled") or a
            return await self._finish(cancelled(ctx, done), message, lang, session, trace)
        d = self.repo.get_doctor(a.doctor_id)
        outcome = ActionOutcome(
            AnswerResponse(answer=render("kept_booking", lang)),
            guide=GuideRequest("kept_booking", self._doctor_facts(d, lang) if d else {}),
        )
        return await self._finish(outcome, message, lang, session, trace)

    def _booked(self, appointment_id: int | None, session: SessionState) -> Appointment | None:
        """A booking of this session that is still active."""
        if appointment_id is None or self.appointments is None:
            return None
        a = self.appointments.get(appointment_id)
        ok = a is not None and a.session_id == session.session_id and a.status == "booked"
        return a if ok else None

    def _doctor_facts(self, d: Doctor, lang: Lang) -> dict[str, Any]:
        ar = lang == "ar"
        s, b = self.repo.get_specialty(d.specialty_id), self.repo.get_branch(d.branch_id)
        return {
            "doctor": d.name_ar if ar else d.name_en,
            "specialty": (s.name_ar if ar else s.name_en) if s else None,
            "branch": (b.city_ar if ar else b.city_en) if b else None,
        }

    def _after(self, session: SessionState, response: ChatResponse) -> None:
        """Save a ready booking (once per doctor) and remember a yes / no question."""
        store = self.appointments
        if isinstance(response, BookAppointment) and response.status == "ready" and store:
            booked = store.for_session(session.session_id, "booked")
            if response.doctor_id and all(a.doctor_id != response.doctor_id for a in booked):
                store.add(
                    session.session_id,
                    response.doctor_id,
                    response.branch_id or "",
                    response.specialty_id or "",
                )
        if isinstance(response, ConfirmDoctor):
            session.pending = Pending(kind="book", doctor_id=response.doctor_id)
        elif isinstance(response, CancelAppointment) and response.status == "needs_confirmation":
            assert response.appointment is not None
            session.pending = Pending(
                kind="cancel", appointment_id=response.appointment.appointment_id
            )

    def _active_bookings(self, session: SessionState) -> list[Appointment]:
        """Active (non-cancelled) bookings of this session, newest first."""
        if self.appointments is None:
            return []
        return list(reversed(self.appointments.for_session(session.session_id, "booked")))

    def _router_bookings(self, session: SessionState) -> list[dict[str, str]]:
        """Compact active-booking summary for the router prompt."""
        out: list[dict[str, str]] = []
        for a in self._active_bookings(session):
            d = self.repo.get_doctor(a.doctor_id)
            s = self.repo.get_specialty(a.specialty_id)
            b = self.repo.get_branch(a.branch_id)
            if d and s and b:
                out.append({"doctor": d.name_en, "specialty": s.name_en, "branch": b.city_en})
        return out

    def _booked_doctor(self, a: Appointment, lang: Lang) -> BookedDoctor | None:
        d = self.repo.get_doctor(a.doctor_id)
        s = self.repo.get_specialty(a.specialty_id)
        b = self.repo.get_branch(a.branch_id)
        if not (d and s and b):
            return None
        ar = lang == "ar"
        return BookedDoctor(
            doctor_id=d.id,
            doctor_name=d.name_ar if ar else d.name_en,
            specialty_id=s.id,
            specialty_name=s.name_ar if ar else s.name_en,
            branch_name=b.city_ar if ar else b.city_en,
        )

    def _matching_booking(
        self,
        active: list[Appointment],
        entries: list[RetrievedEntry],
        sym_hit: SymptomMatch,
        decision: RouterDecision,
        session: SessionState,
        message: str,
        lang: Lang,
    ) -> BookedDoctor | None:
        """The active booking covering this medical question, if any.

        Returns None when the user has no active booking or is asking about a different
        specialty/condition than what they booked.
        """
        if not active:
            return None
        topic_specs: set[str] = set(sym_hit.specialty_ids)
        if entries:
            topic_specs.update(entries[0].specialty_ids)
        if decision.entities.specialty:
            spec = self.resolver.resolve_specialty(decision.entities.specialty).one
            if spec is not None:
                topic_specs.add(spec.id)
        if topic_specs:
            for a in active:
                if a.specialty_id in topic_specs:
                    return self._booked_doctor(a, lang)
            return None
        # No new condition/specialty in this turn (e.g. "what should I do until I see the doctor?"):
        # match an active booking that aligns with the session's active specialty.
        if is_child(message) and not any(a.specialty_id == "PED" for a in active):
            return None
        if session.slots.specialty_ids:
            for a in active:
                if a.specialty_id in session.slots.specialty_ids:
                    return self._booked_doctor(a, lang)
        if decision.uses_context:
            return self._booked_doctor(active[0], lang)
        return None

    async def _decide(
        self, message: str, lang: Lang, session: SessionState, trace: TurnTrace
    ) -> RouterDecision | None:
        """The router's decision; if no LLM can be reached, the rule-based fallback's."""
        try:
            routed = await self.router.route(
                message,
                dialect_to_msa(message),
                lang,
                session,
                active_bookings=self._router_bookings(session),
            )
            return routed.decision
        except AllProvidersFailed as exc:
            trace.error = f"router: {exc}"
            trace.fallback_router = True
            return self.fallback_router.route(message)

    async def _route_and_dispatch(
        self, message: str, lang: Lang, session: SessionState, trace: TurnTrace
    ) -> ChatResponse:
        decision = trace.decision = await self._decide(message, lang, session, trace)
        if decision is None:
            trace.path = "service_busy"
            return AnswerResponse(answer=render("service_busy", lang))
        if decision.urgency == Urgency.EMERGENCY:
            trace.path = "router_emergency"
            flag = RedFlagMatch("router", "emergency", ())
            return AnswerResponse(answer=self._emergency(flag, lang, session))
        if decision.route == Route.OUT_OF_SCOPE:
            trace.path = "out_of_scope"
            return self.conversation.template("out_of_scope", lang)
        if decision.route == Route.ACTION and decision.action is not None:
            trace.path = f"action:{decision.action.value}"
            return await self._action(message, decision, lang, session, trace)
        if decision.route == Route.MEDICAL:
            trace.path = "medical"
            try:
                return await self._medical(message, lang, session, decision, trace)
            except AllProvidersFailed as exc:  # the medical model is down too: a safe reply
                trace.path, trace.error = "medical_fallback", f"medical: {exc}"
                return fallback(lang, hospital_name(self.hospital, lang))
        trace.path = "chat"
        return await self.conversation.reply(message, lang, session)

    def _context(
        self,
        message: str,
        entities: Entities,
        lang: Lang,
        session: SessionState,
        decision: RouterDecision | None = None,
    ) -> ActionContext:
        queries = [q for q in (decision.query_en, decision.query_msa) if q] if decision else []
        return ActionContext(
            repo=self.repo,
            resolver=self.resolver,
            hospital=self.hospital,
            session=session,
            entities=entities,
            lang=lang,
            places=self.places,
            message=message,
            queries=queries,
            uses_context=decision.uses_context if decision else False,
            find_conditions=lambda queries: self.retriever.retrieve(queries, lang),
            appointments=self.appointments,
        )

    async def _action(
        self,
        message: str,
        decision: RouterDecision,
        lang: Lang,
        session: SessionState,
        trace: TurnTrace,
        word: bool = True,
    ) -> ChatResponse:
        """Run the action. `word=False` keeps a question's template instead of having the LLM
        word it (the routing eval checks the action, not the wording, and must stay offline)."""
        entities, trace.dropped_entities = explicit_entities(
            decision.entities, message, session, self.resolver, self.places
        )
        ctx = self._context(message, entities, lang, session, decision)
        # In a worker thread: a symptom the lexicon does not know is searched in the KB.
        outcome = await asyncio.to_thread(dispatch, decision.action, ctx)
        return await self._finish(outcome, message, lang, session, trace, word)

    async def _finish(
        self,
        outcome: ActionOutcome,
        message: str,
        lang: Lang,
        session: SessionState,
        trace: TurnTrace,
        word: bool = True,
    ) -> ChatResponse:
        """Check the IDs, update the session, and have the LLM word a question or advice
        from code's facts (the template stays as the fallback)."""
        if not isinstance(outcome.response, AnswerResponse):
            missing = check_action_ids(outcome.response, self.repo)
            if missing:  # never expected: actions are built from the database
                trace.error = f"unknown ids in action: {missing}"
                return AnswerResponse(answer=render("service_busy", lang))
        session.slots = session.slots.model_copy(update=outcome.slots)
        if outcome.candidates is not None:
            session.last_candidates = outcome.candidates
        if outcome.guide is None or not word:
            return outcome.response
        g = outcome.guide
        assert isinstance(outcome.response, AnswerResponse)
        response, written = await self.conversation.guide(
            g.situation, g.facts, message, lang, session, outcome.response
        )
        trace.guide = {"situation": g.situation, "written": written}
        return response

    async def _medical(
        self,
        message: str,
        lang: Lang,
        session: SessionState,
        decision: RouterDecision,
        trace: TurnTrace,
    ) -> ChatResponse:
        """Retrieve → answer → validate (one regeneration) → cheap fixes → reply."""
        queries = [q for q in (decision.query_en, decision.query_msa) if q]
        queries = queries or [message, dialect_to_msa(message)]
        entries = await asyncio.to_thread(self.retriever.retrieve, queries, lang)
        symptoms = decision.entities.symptoms
        if not entries and symptoms:  # the rewritten question still carried other words
            queries = [symptoms, dialect_to_msa(symptoms)]
            entries = await asyncio.to_thread(self.retriever.retrieve, queries, lang)
            trace.medical["retried_with_symptoms"] = True
        about = f"{message} {symptoms or ''}"
        hit = match_symptoms(about)
        if not entries and not hit.specialty_ids and not symptoms:
            # Follow-up like "what should I do until I see the doctor?" without repeating the
            # condition: rescue retrieval from the latest recent user turn that named a symptom.
            prior = next(
                (
                    t.content
                    for t in reversed(session.recent_turns)
                    if t.role == "user" and match_symptoms(t.content).specialty_ids
                ),
                None,
            )
            if prior:
                entries = await asyncio.to_thread(
                    self.retriever.retrieve, [prior, dialect_to_msa(prior)], lang
                )
                if entries:
                    trace.medical["retried_with_context"] = True
        trace.medical["retrieved"] = {e.entry_id: round(e.score, 3) for e in entries}
        question = (decision.query_msa if lang == "ar" else decision.query_en) or message
        active_bookings = self._active_bookings(session)
        booked = self._matching_booking(
            active_bookings, entries, hit, decision, session, message, lang
        )
        if booked is not None:
            fallback_id = booked.specialty_id
            trace.medical["booked_doctor_id"] = booked.doctor_id
        elif hit.specialty_ids:
            fallback_id = hit.specialty_ids[0]
        else:
            fallback_id = fallback_specialty(about)
        choice = None if booked is not None else self._specialty_choice(entries, about, lang)
        booked_name = booked.doctor_name if booked is not None else None

        feedback: list[str] | None = None
        for attempt in range(2):
            messages = self.medical.build_messages(
                message,
                question,
                lang,
                entries,
                session,
                feedback,
                fallback_id,
                choice,
                booked=booked,
            )
            result = await self.medical.answer(messages, decision.complexity, session.session_id)
            feedback = problems(
                result.data, lang, grounded=bool(entries), booked_doctor_name=booked_name
            )
            if not feedback:
                break
            trace.medical[f"issues_{attempt + 1}"] = feedback
        name = hospital_name(self.hospital, lang)
        if feedback:
            trace.path = "medical_fallback"
            return fallback(lang, name)

        if result.data.urgency == "emergency":
            trace.path = "medical_emergency"
            flag = RedFlagMatch("medical", "emergency", ())
            return AnswerResponse(answer=self._emergency(flag, lang, session))

        done = finalize(
            result.data,
            lang,
            entries,
            self.medical.specialties,
            self.hospital,
            disclaimer=not session.disclaimer_shown,
            fallback_specialty=fallback_id,
            booked_doctor_name=booked_name,
            booked_specialty_id=booked.specialty_id if booked is not None else None,
        )
        session.disclaimer_shown = True
        trace.medical.update(
            used_entry_ids=done.used_entry_ids, specialty_id=done.specialty_id, fixes=done.fixes
        )
        active = _active_specialties(done.specialty_id, entries, done.used_entry_ids)
        active, recommended = recommended_first(active, hit.recommended)
        session.slots = session.slots.model_copy(
            update={
                "specialty_ids": active,
                "specialty_origin": "symptoms",
                "matched_condition": done.used_entry_ids[0] if done.used_entry_ids else None,
                "recommended": recommended,
            }
        )
        session.slots.symptoms = memory.merge_symptoms(session.slots.symptoms, result.data.symptoms)
        trace.memory_note = self._medical_note(entries, done.used_entry_ids, done.specialty_id)
        return done.response

    def _specialty_choice(
        self, entries: list[RetrievedEntry], about: str, lang: Lang
    ) -> list[SpecialtyOption] | None:
        """The top entry's two specialties with when to choose each (cough → Pulmonology,
        ENT), the one the patient's words point to first."""
        if not entries or len(entries[0].specialty_ids) < 2:
            return None
        hit = match_symptoms(about)
        ids, recommended = recommended_first(entries[0].specialty_ids[:2], hit.recommended)
        hints = hints_for(ids)
        if not hints:
            return None
        return [
            SpecialtyOption(i, hints[i][lang], recommended and n == 0)
            for n, i in enumerate(ids)
            if i in hints
        ]

    def _medical_note(
        self, entries: list[RetrievedEntry], used: list[str], specialty_id: str
    ) -> str:
        """Topic of a medical answer, kept with the turn so follow-ups resolve "it"."""
        titles = [e.title for e in entries if e.entry_id in used] or ["topic not in the guide"]
        specialty = next(s.name_en for s in self.medical.specialties if s.id == specialty_id)
        return f"[medical answer about: {'; '.join(titles)}; suggested specialty: {specialty}] "

    def _emergency(self, flag: RedFlagMatch, lang: Lang, session: SessionState) -> str:
        branches = self.repo.list_branches()
        return emergency_reply(flag, lang, self.hospital, branches, session.slots.branch_id)

    async def _fold(self, session: SessionState, trace: TurnTrace) -> None:
        """Fold messages older than the window into the summary; on failure keep them."""
        if not memory.needs_fold(session):
            return
        try:
            memory.apply_fold(session, await self.summarizer.summarize(session))
            trace.folded = True
        except (AllProvidersFailed, LLMError) as exc:
            log.warning("summary skipped for %s: %s", session.session_id, exc)

    def _audit(
        self,
        session_id: str,
        message: str,
        response: ChatResponse,
        trace: TurnTrace,
        started: float,
    ) -> None:
        self.audit.record(
            "chat_turn",
            session_id=session_id,
            lang=trace.lang,
            path=trace.path,
            message=self.audit.text(message),
            decision=trace.decision.model_dump(mode="json") if trace.decision else None,
            red_flag=trace.red_flag.category if trace.red_flag else None,
            response_kind=getattr(response, "action", "answer"),
            response=dump_response(response) if self.audit.log_messages else "[redacted]",
            error=trace.error,
            medical=trace.medical or None,
            summary_updated=trace.folded,
            dropped_entities=trace.dropped_entities or None,
            guide=trace.guide,
            fallback_router=trace.fallback_router or None,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )


def _active_specialties(
    suggested: str, entries: list[RetrievedEntry], used: list[str]
) -> list[str]:
    """The answer's specialty first, then the other specialty of the entry it came from
    (persistent cough → Pulmonology, then ENT), so a later "book" shows both."""
    for e in entries:
        if e.entry_id in used and suggested in e.specialty_ids:
            return list(dict.fromkeys([suggested, *e.specialty_ids]))[:2]
    return [suggested]


def describe(response: ChatResponse) -> str:
    """A short text version of a reply, kept in recent turns so the router has context.

    Doctors are numbered in the order the user sees them (matches, the nearest branches with
    the specialty, the labelled alternative, then first-contact doctors), so "the second one"
    can be resolved.
    """
    if isinstance(response, AnswerResponse):
        return response.answer
    data = dump_response(response)
    action, status = data["action"], data.get("status", "")
    specialty = data.get("specialty")
    place = data.get("branch") or data.get("city") or data.get("country")
    where = ", ".join(str(x) for x in (specialty, place) if x)
    alternative = (data.get("alternative_specialty") or {}).get("name")
    shown = [
        *data.get("doctors", []),
        *data.get("available_doctors", []),
        *data.get("alternative_doctors", []),
        *data.get("first_contact_doctors", []),
    ]
    listed = "; ".join(
        f"{i}. {d['name']} ({d.get('specialty')}, {d.get('branch')})"
        for i, d in enumerate(shown, 1)
    )
    also = f" (alternative here: {alternative})" if alternative else ""
    if isinstance(response, ConfirmDoctor):
        return (
            f"[confirm_doctor] Asked whether the user means {response.doctor_name} "
            f"({response.specialty}, {response.branch}); waiting for yes or no"
        )
    if isinstance(response, CancelAppointment):
        booked = [response.appointment] if response.appointment else response.appointments or []
        names = "; ".join(f"#{a.appointment_id} {a.doctor_name} ({a.specialty})" for a in booked)
        return f"[cancel_appointment {status}] {names}"
    if action == "list_appointments":
        rows = "; ".join(
            f"#{a['appointment_id']} {a['doctor_name']} ({a['status']})"
            for a in data["appointments"]
        )
        return f"[list_appointments] {rows}"
    if isinstance(response, SelectDoctor):
        return (
            f"[select_doctor] Asked the user to choose a doctor to book ({where}){also}: {listed}"
        )
    if action == "book_appointment" and status == "ready":
        return f"[book_appointment ready] {data['doctor_name']}, {where}"
    if status == "not_available_here":
        return f"[{action} not_available_here] no {specialty} at {place}{also}; offered: {listed}"
    if status == "not_found":
        return f"[{action} not_found] {where} - showed the valid options"
    if shown:
        return f"[{action}] {where}{also}: {listed}"
    if action == "list_specializations":
        return f"[list_specializations] {where}: " + ", ".join(data["specializations"])
    if action == "list_branches":
        return "[list_branches] " + ", ".join(b["branch"] for b in data["branches"])
    if action == "doctor_profile":
        return f"[doctor_profile] {data.get('doctor_name')}, {where}"
    return f"[{action}] {where}"
