"""Checkpoint 8c acceptance: the user's 33-message chat, replayed in order in one session,
plus the booking confirmation and cancellation flow.

The fake LLM returns the router decision the current router prompt asks for (turn 7 keeps
the live router's real mistake, list_branches with no entities, to test the code safety
net), and a written reply in the right language for chat and guide calls. Everything after
the router is the real code: lexicons, SQLite, slots, appointments.
"""

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.domain.hospital import HospitalDataset
from app.services.retrieval import RetrievedEntry
from tests.fixtures.fakes import FakeLLM, guide_calls
from tests.integration.test_chat_api import build_client, chat


def action(name: str, uses_context: bool = False, **entities: str) -> dict:
    return {
        "route": "action",
        "action": name,
        "entities": entities,
        "uses_context": uses_context,
    }


# The chat, turn by turn (logs/audit.jsonl, session 353987ff); the last message was sent
# twice (the first time got "service busy"), so T has 32 distinct turns.
REPLAY = yaml.safe_load(Path("data/eval/replay_8c.yaml").read_text(encoding="utf-8"))
T: list[str] = REPLAY["chat"][:-1]
COUGH_QUERIES = {"query_msa": "أعاني من سعال شديد، ما السبب؟", "query_en": "What causes a cough?"}
ROUTES: dict[str, dict] = {
    T[0]: {"route": "chat"},
    T[1]: action("book_appointment", specialty="دكتور قلب"),
    T[2]: action("book_appointment", True, location="القاهرة"),
    T[3]: action("book_appointment", True, doctor="د. محمد عبد العزيز"),
    T[4]: action("recommend_specialty", symptoms="مرض مناعي"),
    T[5]: {
        **action("book_appointment", symptoms="كحة شديدة", location="السعودية"),
        **COUGH_QUERIES,
    },
    T[6]: action("list_branches"),  # the live router's mistake: code must still answer
    T[7]: action("list_doctors", specialty="صدرية", location="جدة"),
    T[8]: action("list_doctors", specialty="السرطان"),
    T[9]: action("list_specializations"),
    T[10]: action("list_doctors", location="القاهرة"),
    T[11]: action("list_specializations", location="القاهرة"),
    T[12]: action("list_doctors", True, specialty="المسالك البولية"),
    T[13]: {"route": "out_of_scope"},
    T[14]: action("list_doctors", location="Egypt"),
    T[15]: action("list_doctors", True, location="Egypt"),
    T[16]: action("list_doctors", specialty="neurology", location="egypt"),
    T[17]: action("book_appointment", doctor="Dr Ehab Salem"),
    T[18]: action("book_appointment", doctor="Dr ahmed"),
    T[19]: action("book_appointment", doctor="DR SARA"),
    T[20]: action("cancel_appointment", doctor="Dr Ahmed El-Sayed"),
    T[21]: {"route": "chat"},
    T[22]: {"route": "chat"},
    T[23]: {"route": "chat"},
    T[24]: {"route": "medical", "urgency": "emergency"},
    T[25]: {**action("list_doctors", symptoms="cough diseases"), **COUGH_QUERIES},
    T[26]: action("list_doctors", specialty="امراض جلدية", location="القاهرة"),
    T[27]: action("list_doctors", True, location="الجيزة"),
    T[28]: {"route": "out_of_scope"},
    T[29]: {"route": "out_of_scope"},
    T[30]: action("list_doctors", specialty="صيدلنيين"),
    T[31]: action("list_doctors", specialty="طب العيون", location="فرع الجيزة"),
    "حجوزاتي": action("list_appointments"),
}
PERSISTENT_COUGH = RetrievedEntry(
    "persistent_cough", 0.74, "ar", "السعال المستمر", "# السعال المستمر", ["PULM", "ENT"], "routine"
)


class TopicRetriever:
    """The cough entry for cough queries; nothing for topics outside the guide."""

    def __init__(self) -> None:
        self.searches: list[list[str]] = []

    def retrieve(self, queries: list[str], lang: str) -> list[RetrievedEntry]:
        self.searches.append(queries)
        text = " ".join(queries).lower()
        return [PERSISTENT_COUGH] if any(w in text for w in ("cough", "سعال", "كحة")) else []


def written(messages: list[dict]) -> str:
    """The writer's reply, in the requested language (passes the language checks)."""
    if "Modern Standard Arabic</reply_language>" in messages[-1]["content"]:
        return "يسعدني مساعدتك في ذلك."
    return "Happy to help with that."


def ids(doctors: list[dict]) -> list[str]:
    return [d["doctor_id"] for d in doctors]


def specialties_of(body: dict) -> set[str]:
    return {d["specialty_id"] for d in body["doctors"]}


@pytest.fixture
def setup(tmp_path: Path, hospital_dataset: HospitalDataset) -> tuple[TestClient, FakeLLM]:
    llm = FakeLLM(ROUTES, chat=written)
    return build_client(tmp_path, hospital_dataset, llm, TopicRetriever()), llm  # type: ignore[arg-type]


def trace(client: TestClient, session: str = "s1") -> dict:
    return client.get(f"/api/v1/sessions/{session}/trace").json()


def test_the_whole_chat_in_order(setup: tuple[TestClient, FakeLLM]) -> None:
    client, llm = setup
    r = [None] * len(T)

    def say(i: int) -> dict:
        r[i] = chat(client, T[i])
        return r[i]

    assert say(0) == {"answer": "Happy to help with that."}

    # 2-4: cardiologist → where? → Cairo list → the full name books directly.
    assert "answer" in say(1) and guide_calls(llm)[-1][0] == "ask_location"
    assert say(2)["action"] == "select_doctor" and say(2)["branch_id"] == "CAI"
    booked = say(3)
    assert booked["status"] == "ready" and booked["doctor_id"] == "D-CAI-CARD-01"

    # 5: a nephew with an immune disease, not in the guide → Pediatrics, in words.
    assert "answer" in say(4)
    situation, facts = guide_calls(llm)[-1]
    assert situation == "recommend" and facts["recommended_specialty"] == "طب الأطفال"
    assert facts["in_our_medical_guide"] is False and facts["patient"] == "a child"

    # 6: severe cough in Saudi Arabia → Pulmonology first (recommended), ENT still shown.
    cough = say(5)
    assert cough["action"] == "select_doctor"
    assert cough["specialties"][0]["specialty_id"] == "PULM"
    assert cough["specialties"][0]["recommended"] is True
    assert cough["alternative_specialty"]["specialty_id"] == "ENT"
    assert ids(cough["alternative_doctors"]) == ["D-JED-ENT-01"]
    assert all(s["hint_ar"] for s in cough["specialties"])

    # 7: "no branch in Jeddah?" → chest doctors in Jeddah: none; Riyadh is nearest; ENT there.
    jeddah = say(6)
    assert jeddah["action"] == "list_doctors" and jeddah["status"] == "not_available_here"
    assert (jeddah["branch_id"], jeddah["specialty_id"]) == ("JED", "PULM")
    assert ids(jeddah["available_doctors"]) == ["D-RUH-PULM-01"]
    assert ids(jeddah["alternative_doctors"]) == ["D-JED-ENT-01"]
    assert say(7)["status"] == "not_available_here"

    # 9: cancer doctors: not a department we have → an honest written answer, IM can help.
    assert "answer" in say(8)
    situation, facts = guide_calls(llm)[-1]
    assert situation == "not_offered" and facts["requested"] == "السرطان"
    assert facts["suggested_specialty"] == "الباطنة"

    # 10: every department in the hospital, with the branches offering each.
    every = say(9)
    assert every["action"] == "list_specializations" and "branch_id" not in every
    assert len(every["specializations"]) == 14
    card = next(s for s in every["specialization_branches"] if s["specialty_id"] == "CARD")
    assert card["branch_ids"] == ["CAI", "ALX", "RUH", "JED", "DXB"]

    # 11: everything available in Cairo → every doctor there, grouped, specialty cleared.
    cairo = say(10)
    assert cairo["scope"] == "all" and cairo["branch_id"] == "CAI"
    assert len(specialties_of(cairo)) == 14
    assert trace(client)["state"]["slots"]["specialty_ids"] == []

    assert say(11)["branch_id"] == "CAI" and len(r[11]["specializations"]) == 14
    assert say(12)["specialty_id"] == "URO" and r[12]["branch_id"] == "CAI"
    assert "يمكنني المساعدة فقط" in say(13)["answer"]  # off-topic, in Arabic

    # 15-16: all doctors in Egypt, every specialty (the urology context does not stick).
    egypt = say(14)
    assert egypt["scope"] == "all" and egypt["country"] == "Egypt"
    assert len(specialties_of(egypt)) > 5
    assert {d["branch_id"] for d in egypt["doctors"]} == {"CAI", "ALX", "GIZ"}
    assert say(15)["scope"] == "all" and specialties_of(r[15]) == specialties_of(egypt)

    assert specialties_of(say(16)) == {"NEURO"}
    assert say(17)["status"] == "ready" and r[17]["doctor_id"] == "D-ALX-NEURO-01"

    # 19: "Dr ahmed" matches one doctor only partly → ask first, nothing booked.
    ahmed = say(18)
    assert ahmed["action"] == "confirm_doctor" and ahmed["status"] == "needs_confirmation"
    assert (ahmed["doctor_id"], ahmed["specialty"], ahmed["branch"]) == (
        "D-CAI-ENDO-01",
        "Endocrinology",
        "Cairo",
    )

    # 20: a new request instead of yes/no → two Sarahs to choose from.
    sara = say(19)
    assert sara["action"] == "select_doctor" and len(sara["doctors"]) == 2

    # 21: cancel Dr Ahmed, who was never booked → say so and name the real bookings.
    assert "answer" in say(20)
    situation, facts = guide_calls(llm)[-1]
    assert situation == "no_booking" and facts["current_bookings_with"] == [
        "Dr. Mohamed Abdel-Aziz",
        "Dr. Ehab Salem",
    ]
    assert trace(client)["steps"][-1]["path"] == "action:cancel_appointment"

    # 22-24: about the assistant and DMS → written chat replies with the hospital overview.
    for i in (21, 22, 23):
        assert say(i) == {"answer": "Happy to help with that."}
    system = [c for c in llm.calls if c.get("purpose") == "chat"][-1]["messages"][0]["content"]
    assert "6 branches in 3 countries" in system and "14 specialties" in system

    assert "emergency" in say(24)["answer"].lower()

    # 26: cough doctors at the remembered place (Alexandria has neither) → nearest + IM.
    cough_en = say(25)
    assert cough_en["action"] == "list_doctors"
    assert [s["specialty_id"] for s in cough_en["specialties"]] == ["PULM", "ENT"]

    assert specialties_of(say(26)) == {"DERM"} and r[26]["branch_id"] == "CAI"
    assert specialties_of(say(27)) == {"DERM"} and r[27]["branch_id"] == "GIZ"
    assert "only help" in say(28)["answer"] and "only help" in say(29)["answer"]

    # 31: pharmacists → honest written answer, not a "no match" list.
    assert "answer" in say(30) and guide_calls(llm)[-1][0] == "not_offered"

    # 32 with every provider down (the live "service busy"), then 33 normally: same answer.
    llm.fail = True
    down = say(31)
    llm.fail = False
    up = chat(client, T[31])
    assert down["action"] == up["action"] == "list_doctors"
    assert down["branch_id"] == up["branch_id"] == "GIZ"
    assert specialties_of(down) == specialties_of(up) == {"OPH"}

    assert all(x is not None for x in r)
    assert [a["doctor_id"] for a in appointments(client)] == ["D-CAI-CARD-01", "D-ALX-NEURO-01"]


def appointments(client: TestClient, session: str = "s1") -> list[dict]:
    body = chat(client, "حجوزاتي", session=session)
    return body.get("appointments", [])


# --- booking confirmation and cancellation ----------------------------------------------

FLOW = {
    "i need to book with Dr ahmed": action("book_appointment", doctor="Dr ahmed"),
    "cancel my appointment with Dr Ahmed El-Sayed": action(
        "cancel_appointment", doctor="Dr Ahmed El-Sayed"
    ),
    "cancel my appointment": action("cancel_appointment"),
    "my bookings": action("list_appointments"),
    "حجوزاتي": action("list_appointments"),
    "Book Dr. Ahmed El-Sayed": action("book_appointment", doctor="Dr. Ahmed El-Sayed"),
    "Book Dr. Sarah Hassan": action("book_appointment", doctor="Dr. Sarah Hassan"),
}


@pytest.fixture
def flow(tmp_path: Path, hospital_dataset: HospitalDataset) -> tuple[TestClient, FakeLLM]:
    llm = FakeLLM({**ROUTES, **FLOW}, chat=written)
    return build_client(tmp_path, hospital_dataset, llm, TopicRetriever()), llm  # type: ignore[arg-type]


def test_partial_name_no_then_yes_then_cancel(flow: tuple[TestClient, FakeLLM]) -> None:
    client, llm = flow
    ask = chat(client, "i need to book with Dr ahmed")
    assert ask["action"] == "confirm_doctor" and ask["doctor_name"] == "Dr. Ahmed El-Sayed"

    no = chat(client, "no")
    assert "answer" in no and guide_calls(llm)[-1][0] == "declined_doctor"
    assert guide_calls(llm)[-1][1]["doctor"] == "Dr. Ahmed El-Sayed"
    assert appointments(client) == []

    chat(client, "i need to book with Dr ahmed")
    yes = chat(client, "yes")
    assert yes["action"] == "book_appointment" and yes["status"] == "ready"
    assert yes["doctor_id"] == "D-CAI-ENDO-01"
    assert trace(client)["steps"][-1]["path"] == "confirm:book:yes"
    booked = appointments(client)
    assert [(a["doctor_id"], a["status"]) for a in booked] == [("D-CAI-ENDO-01", "booked")]

    confirm = chat(client, "cancel my appointment with Dr Ahmed El-Sayed")
    assert confirm["action"] == "cancel_appointment"
    assert confirm["status"] == "needs_confirmation"
    assert confirm["appointment"]["doctor_name"] == "Dr. Ahmed El-Sayed"

    done = chat(client, "yes")
    assert done["status"] == "cancelled"
    assert done["appointment"]["appointment_id"] == booked[0]["appointment_id"]
    # Cancelled bookings no longer appear in the booking list; the bot says there are none.
    after_cancel = chat(client, "حجوزاتي")
    assert "answer" in after_cancel and "appointments" not in after_cancel
    assert guide_calls(llm)[-1][0] == "no_booking"
    assert guide_calls(llm)[-1][1]["current_bookings_with"] == []


def test_arabic_yes_and_no_words(flow: tuple[TestClient, FakeLLM]) -> None:
    client, llm = flow
    chat(client, "i need to book with Dr ahmed")
    assert "answer" in chat(client, "لا")
    chat(client, "i need to book with Dr ahmed")
    assert chat(client, "أيوه تمام")["status"] == "ready"


def test_no_to_cancelling_keeps_the_booking(flow: tuple[TestClient, FakeLLM]) -> None:
    client, llm = flow
    chat(client, "Book Dr. Ahmed El-Sayed")  # the full name books directly
    assert chat(client, "cancel my appointment")["status"] == "needs_confirmation"
    assert "answer" in chat(client, "no")
    assert guide_calls(llm)[-1][0] == "kept_booking"
    assert [a["status"] for a in appointments(client)] == ["booked"]


def test_cancel_with_two_bookings_asks_which(flow: tuple[TestClient, FakeLLM]) -> None:
    client, _ = flow
    chat(client, "Book Dr. Ahmed El-Sayed")
    chat(client, "Book Dr. Sarah Hassan")
    pick = chat(client, "cancel my appointment")
    assert pick["status"] == "needs_selection" and len(pick["appointments"]) == 2
    # The user clicks one: confirm first, then cancel.
    chosen = pick["appointments"][1]["appointment_id"]
    r = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "Cancel this one", "appointment_id": chosen},
    ).json()
    assert r["status"] == "needs_confirmation" and r["appointment"]["doctor_id"] == "D-CAI-NEURO-01"
    assert chat(client, "yes")["status"] == "cancelled"
    remaining = appointments(client)
    assert [(a["doctor_id"], a["status"]) for a in remaining] == [("D-CAI-ENDO-01", "booked")]


def test_cancel_without_bookings_says_so(flow: tuple[TestClient, FakeLLM]) -> None:
    client, llm = flow
    assert "answer" in chat(client, "cancel my appointment")
    situation, facts = guide_calls(llm)[-1]
    assert situation == "no_booking" and facts["current_bookings_with"] == []
    assert "answer" in chat(client, "my bookings")


def test_card_click_books_without_matching(flow: tuple[TestClient, FakeLLM]) -> None:
    client, llm = flow
    r = client.post(
        "/api/v1/chat",
        json={"session_id": "s1", "message": "Book Dr. Ahmed", "doctor_id": "D-CAI-ENDO-01"},
    ).json()
    assert r["status"] == "ready" and r["doctor_id"] == "D-CAI-ENDO-01"
    assert not [c for c in llm.calls if c["schema"] == "RouterDecision"]  # no router call
    assert trace(client)["steps"][-1]["path"] == "click:book"


def test_booking_the_same_doctor_twice_saves_once(flow: tuple[TestClient, FakeLLM]) -> None:
    client, _ = flow
    chat(client, "Book Dr. Ahmed El-Sayed")
    chat(client, "Book Dr. Ahmed El-Sayed")
    assert len(appointments(client)) == 1
