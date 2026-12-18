"""Phase 6 multi-turn flows through POST /api/v1/chat (fake LLM, fake retriever).

Covers ARCHITECTURE.md §9 (symptoms → "yes, in Cairo" → "Dr. Sarah") and §10.1: a follow-up
without repeating symptoms, changing one detail ("what about Jeddah instead?"), the summary
fold, and a restart in the middle of a conversation.
"""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from app.domain.hospital import HospitalDataset
from app.services.retrieval import RetrievedEntry
from tests.fixtures.fakes import FakeLLM, FakeRetriever
from tests.integration.test_chat_api import build_client, chat

SYMPTOMS = "عندي صداع جامد وسخونية من يومين"
ROUTES: dict[str, dict] = {
    SYMPTOMS: {
        "route": "medical",
        "query_msa": "أعاني من صداع شديد وحرارة منذ يومين، ماذا أفعل؟",
        "query_en": "Severe headache and fever for two days, what should I do?",
    },
    "أيوه، في فرع القاهرة": {
        "route": "action",
        "action": "book_appointment",
        "entities": {"location": "فرع القاهرة"},
        "uses_context": True,
    },
    "دكتورة سارة": {
        "route": "action",
        "action": "book_appointment",
        "entities": {"doctor": "دكتورة سارة"},
        "uses_context": True,
    },
    "I think I have the flu, I have fever and body aches": {
        "route": "medical",
        "query_en": "I have fever and body aches, could it be the flu?",
        "query_msa": "أعاني من حمى وآلام في الجسم، هل هي الإنفلونزا؟",
    },
    "is it contagious?": {
        "route": "medical",
        "uses_context": True,
        "query_en": "Is influenza contagious?",
        "query_msa": "هل الإنفلونزا معدية؟",
    },
    "Who are the cardiologists at the Riyadh branch?": {
        "route": "action",
        "action": "list_doctors",
        "entities": {"specialty": "cardiologists", "location": "Riyadh branch"},
    },
    "what about Jeddah instead?": {
        "route": "action",
        "action": "list_doctors",
        "entities": {"location": "Jeddah"},
        "uses_context": True,
    },
    "Thanks!": {"route": "chat"},
    "By the way, I'm diabetic.": {"route": "chat"},
}
AR_ANSWER = (
    "أتفهم قلقك من الصداع والحرارة. قد تشير هذه الأعراض إلى عدوى شائعة مثل نزلات البرد أو "
    "الإنفلونزا، ويتحسن كثير من الناس مع الراحة وشرب السوائل. اطلب الرعاية العاجلة إذا لاحظت "
    "تيبس الرقبة أو التشوش أو طفحًا جلديًا. هل تود أن أحجز لك موعدًا مع طبيب الأمراض العصبية في "
    "مجموعة دي ام اس؟"
)
FLU_ANSWER = (
    "I'm sorry you're feeling unwell. Fever with body aches may point to influenza, which "
    "usually improves with rest and plenty of fluids within a week. Seek urgent care if you "
    "have trouble breathing, chest pain or confusion. Would you like me to book an "
    "appointment with an Internal Medicine doctor at DMS Medical Group?"
)
HEADACHE = RetrievedEntry(
    "headache_fever", 0.72, "ar", "صداع مع حمى", "# صداع مع حمى", ["IM", "NEURO"], "soon"
)
FLU = RetrievedEntry("influenza", 0.75, "en", "Influenza (flu)", "# Influenza", ["IM"], "routine")


def medical(answer: str, specialty: str, used: str, symptoms: list[str]) -> dict:
    return {
        "answer": answer,
        "suggested_specialty_id": specialty,
        "urgency": "soon",
        "used_entry_ids": [used],
        "symptoms": symptoms,
    }


def router_context(llm: FakeLLM, index: int) -> str:
    """The user message the router received on its `index`-th call."""
    calls = [c for c in llm.calls if c["schema"] == "RouterDecision"]
    return calls[index]["messages"][-1]["content"]


def state(client: TestClient, session: str = "s1") -> dict:
    return client.get(f"/api/v1/sessions/{session}/trace").json()["state"]


def test_three_turn_arabic_booking_flow(tmp_path: Path, hospital_dataset: HospitalDataset) -> None:
    answer = medical(AR_ANSWER, "NEURO", "headache_fever", ["headache", "fever for 2 days"])
    llm = FakeLLM(ROUTES, medical=[answer])
    client = build_client(tmp_path, hospital_dataset, llm, FakeRetriever([HEADACHE]))

    first = chat(client, SYMPTOMS)
    assert first["answer"].startswith(AR_ANSWER)
    slots = state(client)["slots"]
    # The answer's specialty first, then the other specialty of the entry it came from.
    assert slots["specialty_ids"] == ["NEURO", "IM"]
    assert slots["matched_condition"] == "headache_fever"
    assert slots["symptoms"] == ["headache", "fever for 2 days"]

    second = chat(client, "أيوه، في فرع القاهرة")
    assert second["action"] == "select_doctor" and second["branch_id"] == "CAI"
    assert second["specialty_id"] == "NEURO" and second["match_source"] == "context"
    assert [s["specialty_id"] for s in second["specialties"]] == ["NEURO", "IM"]
    # Only the recommended specialty (Neurology), the most experienced first; IM is not mixed in.
    assert [d["name"] for d in second["doctors"]] == ["Dr. Sarah Hassan", "Dr. Omar Fathy"]
    assert "[medical answer about: صداع مع حمى" in router_context(llm, 1)

    third = chat(client, "دكتورة سارة")
    assert third["action"] == "book_appointment" and third["status"] == "ready"
    assert (third["doctor_id"], third["branch_id"], third["specialty_id"]) == (
        "D-CAI-NEURO-01",
        "CAI",
        "NEURO",
    )


def test_follow_up_without_repeating_symptoms(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    answer = medical(FLU_ANSWER, "IM", "influenza", ["fever", "body aches"])
    llm = FakeLLM(ROUTES, medical=[answer])
    retriever = FakeRetriever([FLU])
    client = build_client(tmp_path, hospital_dataset, llm, retriever)

    reply = chat(client, "I think I have the flu, I have fever and body aches")
    # The topic label lives only in the stored copy of the reply, never in what the user sees.
    assert "[medical answer about" not in reply["answer"]
    assert reply["answer"].startswith("I'm sorry you're feeling unwell.")
    stored = state(client)["recent_turns"][1]["content"]
    assert stored.startswith("[medical answer about: Influenza (flu); suggested specialty:")
    assert stored.endswith(reply["answer"])
    chat(client, "is it contagious?")
    context = router_context(llm, 1)
    assert "[medical answer about: Influenza (flu); suggested specialty: Internal Medicine]" in (
        context
    )
    assert '"symptoms": ["fever", "body aches"]' in context
    assert retriever.searches[1][0] == ["Is influenza contagious?", "هل الإنفلونزا معدية؟"]
    medical_prompt = [c for c in llm.calls if c["purpose"] == "medical"][1]["messages"][1]
    assert "<standalone_question>Is influenza contagious?" in medical_prompt["content"]
    assert "user: I think I have the flu" in medical_prompt["content"]


def test_changing_the_branch_keeps_the_specialty(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    client = build_client(tmp_path, hospital_dataset, FakeLLM(ROUTES))
    riyadh = chat(client, "Who are the cardiologists at the Riyadh branch?")
    assert riyadh["branch_id"] == "RUH" and riyadh["specialty_id"] == "CARD"
    jeddah = chat(client, "what about Jeddah instead?")
    assert jeddah["action"] == "list_doctors"
    assert (jeddah["branch_id"], jeddah["specialty_id"]) == ("JED", "CARD")
    assert [d["name"] for d in jeddah["doctors"]] == ["Dr. Shahad Al-Harthi"]


def test_old_turns_are_folded_into_the_summary(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    llm = FakeLLM(ROUTES, summary="Patient asked about cardiologists in Riyadh.")
    client = build_client(tmp_path, hospital_dataset, llm)
    for _ in range(5):
        chat(client, "Who are the cardiologists at the Riyadh branch?")
    assert [c["purpose"] for c in llm.calls].count("summary") == 0
    chat(client, "Thanks!")  # sixth exchange → twelve stored messages → fold
    summary_calls = [c for c in llm.calls if c["purpose"] == "summary"]
    assert len(summary_calls) == 1
    assert summary_calls[0]["messages"][1]["content"].count("user: ") == 4  # oldest 4 asks
    s = state(client)
    assert s["summary"] == "Patient asked about cardiologists in Riyadh." and s["turn_count"] == 6
    assert len(s["recent_turns"]) == 4  # the last two exchanges stay verbatim

    chat(client, "what about Jeddah instead?")
    assert "conversation_summary: Patient asked about cardiologists in Riyadh." in (
        router_context(llm, 6)
    )
    steps = client.get("/api/v1/sessions/s1/trace").json()["steps"]
    turns = [s for s in steps if s["event"] == "chat_turn"]
    assert [t["summary_updated"] for t in turns] == [False] * 5 + [True, False]


def test_summary_failure_keeps_the_turns(tmp_path: Path, hospital_dataset: HospitalDataset) -> None:
    llm = FakeLLM(ROUTES)
    client = build_client(tmp_path, hospital_dataset, llm)
    for _ in range(5):
        chat(client, "Who are the cardiologists at the Riyadh branch?")
    llm.fail = True  # the router fails too: the rule-based router and a template answer
    assert "welcome" in chat(client, "Thanks!")["answer"]
    assert len(state(client)["recent_turns"]) == 12 and state(client)["summary"] == ""


def test_context_survives_a_restart(tmp_path: Path, hospital_dataset: HospitalDataset) -> None:
    answer = medical(AR_ANSWER, "NEURO", "headache_fever", ["headache"])
    first = build_client(
        tmp_path, hospital_dataset, FakeLLM(ROUTES, medical=[answer]), FakeRetriever([HEADACHE])
    )
    chat(first, SYMPTOMS)
    llm = FakeLLM(ROUTES)
    second = build_client(tmp_path, hospital_dataset, llm)  # new app, same SQLite file
    booked = chat(second, "أيوه، في فرع القاهرة")
    assert booked["action"] == "select_doctor" and booked["specialty_id"] == "NEURO"
    assert re.search(r"specialty_ids\": \[\"NEURO", router_context(llm, 0))


def test_named_doctor_overrides_remembered_specialty(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    """Live run: after an Internal Medicine booking in Cairo, the router copied specialty and
    branch from context next to "دكتورة سارة"; code must treat them as remembered values."""
    routes = {
        **ROUTES,
        "احجز باطنة في القاهرة": {
            "route": "action",
            "action": "book_appointment",
            "entities": {"specialty": "باطنة", "location": "القاهرة"},
        },
        "دكتورة سارة": {
            "route": "action",
            "action": "book_appointment",
            "entities": {
                "doctor": "دكتورة سارة",
                "specialty": "Internal Medicine",
                "location": "Cairo",
            },
            "uses_context": True,
        },
    }
    client = build_client(tmp_path, hospital_dataset, FakeLLM(routes))
    first = chat(client, "احجز باطنة في القاهرة")  # one internist: the user still chooses
    assert first["action"] == "select_doctor" and first["specialty_id"] == "IM"
    assert [d["doctor_id"] for d in first["doctors"]] == ["D-CAI-IM-01"]
    sarah = chat(client, "دكتورة سارة")
    assert sarah["action"] == "select_doctor" and sarah["branch_id"] == "CAI"
    assert {d["name"] for d in sarah["doctors"]} == {"Dr. Sarah Hassan", "Dr. Sarah Mahmoud"}
    steps = client.get("/api/v1/sessions/s1/trace").json()["steps"]
    last = [s for s in steps if s["event"] == "chat_turn"][-1]
    assert last["dropped_entities"] == ["location=Cairo", "specialty=Internal Medicine"]


def test_entities_the_user_wrote_are_kept(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    client = build_client(tmp_path, hospital_dataset, FakeLLM(ROUTES))
    chat(client, "Who are the cardiologists at the Riyadh branch?")
    again = chat(client, "Who are the cardiologists at the Riyadh branch?")
    assert again["branch_id"] == "RUH"
    steps = client.get("/api/v1/sessions/s1/trace").json()["steps"]
    assert all(s.get("dropped_entities") is None for s in steps if s["event"] == "chat_turn")


def test_fact_from_message_3_is_visible_at_message_11(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    """Message 3 ("I'm diabetic") is still in the router and medical prompts at message 11,
    and the summarizer receives it when the fold runs right after that turn."""
    answer = medical(FLU_ANSWER, "IM", "influenza", ["fever", "body aches"])
    llm = FakeLLM(ROUTES, medical=[answer], summary="Diabetic patient; asked about flu.")
    client = build_client(tmp_path, hospital_dataset, llm, FakeRetriever([FLU]))
    chat(client, "Who are the cardiologists at the Riyadh branch?")  # messages 1-2
    chat(client, "By the way, I'm diabetic.")  # messages 3-4
    for _ in range(3):  # messages 5-10
        chat(client, "Who are the cardiologists at the Riyadh branch?")
    chat(client, "I think I have the flu, I have fever and body aches")  # message 11

    assert "user: By the way, I'm diabetic." in router_context(llm, 5)
    medical_prompt = next(c for c in llm.calls if c["purpose"] == "medical")["messages"][1]
    assert "user: By the way, I'm diabetic." in medical_prompt["content"]

    summary_call = next(c for c in llm.calls if c["purpose"] == "summary")
    assert "user: By the way, I'm diabetic." in summary_call["messages"][1]["content"]
    chat(client, "Thanks!")  # message 13: the fact now lives in the summary
    assert "conversation_summary: Diabetic patient; asked about flu." in router_context(llm, 6)
