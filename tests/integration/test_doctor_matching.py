"""Doctor matching acceptance tests (Checkpoints 8a and 8b): symptom, place and context.

Every message is one the user sent to the live app. The fake LLM returns the router
decision the router prompt asks for; everything after the router (lexicons, place
resolution, SQLite look-ups, slots, the facts handed to the reply writer) is the real code.
Doctor IDs come from data/hospital/hospital_group.json.

Rules: no place known → ask where (never a list); two specialties fit (cough → Pulmonology,
ENT) → both groups, each with its "when to choose" hint, the one the words point to first
and marked recommended (8c); most experienced first; "which doctor should I see?" is
answered in words.
"""

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.domain.hospital import HospitalDataset
from app.services.retrieval import RetrievedEntry
from tests.fixtures.fakes import FakeLLM, FakeRetriever, guide_calls
from tests.integration.test_chat_api import build_client, chat

COUGH_LIST = "عايز دكاترة كحة"
COUGH_BOOK = "انا عندي كحة شديدة و عايز احجز مع دكتور مين المتاح"
IN_EGYPT = COUGH_BOOK + " في مصر"
IN_SAUDI = COUGH_BOOK + " في السعودية"
IN_CAIRO = COUGH_BOOK + " في القاهرة"
IN_ABU_DHABI = COUGH_BOOK + " في أبوظبي"
COUGH_QUESTION = "عندي كحة بقالها أسبوعين"
HEART = "i have a heart disease and i need to book with a doctor"
BEST_DOCTOR = "لديّ سعال وأحتاج إلى طبيب بشكل عاجل. من هو أفضل طبيب لديكم؟"
JEDDAH_CARDIO = "مين دكاترة القلب في جدة؟"
THROAT_CAIRO = "عندي كحة والتهاب في الحلق وعايز احجز في القاهرة"

# The user's own four-turn conversation (Checkpoint 8b, section 6).
T1 = "عندي كحة شديدة اوي و مش عارف اروح لدكتور ايه"
T2 = "طيب تنصحني اروخ لدكتور ايه"
T3 = "مين احسن واحد في الجيرة"
T4 = "يبني عايز احسن واحد في الجيزة مين الدكتور المناسب ليا في الجيزة"

COUGH_QUERIES = {"query_msa": "أعاني من سعال شديد، ما السبب؟", "query_en": "What causes a cough?"}


def book(symptoms: str | None = None, location: str | None = None, **extra: object) -> dict:
    entities = {"symptoms": symptoms, "location": location}
    queries = COUGH_QUERIES if symptoms else {}
    return {
        "route": "action",
        "action": "book_appointment",
        "entities": entities,
        **queries,
        **extra,
    }


def doctors_at(location: str, **extra: object) -> dict:
    return {
        "route": "action",
        "action": "list_doctors",
        "entities": {"location": location},
        **extra,
    }


ROUTES: dict[str, dict] = {
    COUGH_LIST: {
        "route": "action",
        "action": "list_doctors",
        "entities": {"symptoms": "كحة"},
        **COUGH_QUERIES,
    },
    COUGH_BOOK: book("كحة شديدة", urgency="soon"),
    IN_EGYPT: book("كحة شديدة", "مصر"),
    IN_SAUDI: book("كحة شديدة", "السعودية"),
    IN_CAIRO: book("كحة شديدة", "القاهرة"),
    IN_ABU_DHABI: book("كحة شديدة", "أبوظبي"),
    THROAT_CAIRO: book("كحة والتهاب في الحلق", "القاهرة"),
    "عندي كحة وعايز احجز في القاهرة": book("كحة", "القاهرة"),
    COUGH_QUESTION: {
        "route": "medical",
        "entities": {"symptoms": "كحة"},
        "query_msa": "أعاني من سعال منذ أسبوعين، ما السبب؟",
        "query_en": "I have had a cough for two weeks, what could cause it?",
    },
    T1: {
        "route": "medical",
        "entities": {"symptoms": "كحة شديدة"},
        "query_msa": "أعاني من سعال شديد، ما سببه وأي طبيب أراجع؟",
        "query_en": "I have a severe cough, what could cause it and which doctor should I see?",
    },
    T2: {"route": "action", "action": "recommend_specialty", "uses_context": True},
    T3: doctors_at("الجيرة", uses_context=True),
    T4: doctors_at("الجيزة", uses_context=True),
    "مع مين": book(uses_context=True),
    "دبي": book(location="دبي", uses_context=True),
    "اه عايز احجز ضروري": book(uses_context=True),
    HEART: {
        "route": "action",
        "action": "book_appointment",
        "entities": {"symptoms": "heart disease"},
        "query_en": "I have heart disease, what should I know?",
    },
    JEDDAH_CARDIO: {
        "route": "action",
        "action": "list_doctors",
        "entities": {"specialty": "دكاترة القلب", "location": "جدة"},
    },
    "لا في مصر": doctors_at("مصر", uses_context=True),
    "Who are the doctors in Dubai?": doctors_at("Dubai"),
    # The router extracted the symptom as a specialty: code must still treat it as a symptom.
    "عايز دكتور كحة": {
        "route": "action",
        "action": "list_doctors",
        "entities": {"specialty": "كحة"},
    },
    "عندي ضغط وعايز احجز": book("ضغط"),
    "في السعودية": book(location="السعودية", uses_context=True),
    "عايز احجز مع دكتور مدينة نصر": book(location="مدينة نصر"),
    "عايز احجز في مصري": book(location="مصري", uses_context=True),
    "the second one": {
        "route": "action",
        "action": "book_appointment",
        "entities": {"doctor": "the second one"},
        "uses_context": True,
    },
    "I need a doctor in Cairo for an odd feeling after meals": book(
        "odd feeling after meals", "Cairo"
    ),
    "Book a doctor for xyz in Dubai": book("xyz", "Dubai"),
}

PERSISTENT_COUGH = RetrievedEntry(
    "persistent_cough", 0.74, "ar", "السعال المستمر", "# السعال المستمر", ["PULM", "ENT"], "routine"
)
COUGH_ANSWER = {
    "answer": (
        "السعال الشديد مزعج فعلًا، وغالبًا ما يرتبط بالتهاب بعد نزلة برد أو بحساسية. اشرب "
        "السوائل الدافئة وتجنب الدخان، واطلب الرعاية العاجلة إذا ظهر دم أو ضيق شديد في التنفس. "
        "يمكنني حجز موعد لك مع طبيب الأمراض الصدرية في دي ام اس إن رغبت."
    ),
    "suggested_specialty_id": "PULM",
    "urgency": "routine",
    "used_entry_ids": ["persistent_cough"],
    "symptoms": ["severe cough"],
}
DISCLAIMER = "هذه معلومات عامة وليست تشخيصًا"
RECOMMENDATION = (
    "أنصحك بمراجعة طبيب الأمراض الصدرية، فهو المختص بالرئتين والشعب الهوائية. "
    "أين تقيم؟ لدينا فروع في مصر والسعودية والإمارات."
)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM(ROUTES, medical=[COUGH_ANSWER])


@pytest.fixture
def client(tmp_path: Path, hospital_dataset: HospitalDataset, llm: FakeLLM) -> TestClient:
    return build_client(tmp_path, hospital_dataset, llm, FakeRetriever([PERSISTENT_COUGH]))


def ids(doctors: list[dict]) -> list[str]:
    return [d["doctor_id"] for d in doctors]


def specialties(body: dict) -> list[str]:
    return [s["specialty_id"] for s in body["specialties"]]


def slots(client: TestClient) -> dict:
    return client.get("/api/v1/sessions/s1/trace").json()["state"]["slots"]


# --- the user's conversation (8b acceptance T1-T4) ---------------------------------------


def test_user_conversation_t1_to_t4(tmp_path: Path, hospital_dataset: HospitalDataset) -> None:
    llm = FakeLLM(ROUTES, chat=RECOMMENDATION, medical=[COUGH_ANSWER])
    client = build_client(tmp_path, hospital_dataset, llm, FakeRetriever([PERSISTENT_COUGH]))

    # T1: a short medical answer recommending a chest specialist, with a booking offer.
    t1 = chat(client, T1)["answer"]
    assert "الأمراض الصدرية" in t1 and "حجز" in t1 and DISCLAIMER in t1
    assert slots(client)["specialty_ids"] == ["PULM", "ENT"]

    # T2: which doctor? → the specialty and why, in words, then "where are you?". No cards.
    t2 = chat(client, T2)
    assert t2 == {"answer": RECOMMENDATION}
    situation, facts = guide_calls(llm)[-1]
    assert situation == "recommend"
    assert facts["recommended_specialty"] == "الأمراض الصدرية"
    assert facts["user_location"] is None
    assert facts["our_branches_by_country"]["مصر"] == ["القاهرة", "الإسكندرية", "الجيزة"]
    assert len(facts["our_branches_by_country"]) == 3

    # T3: "الجيرة" is Giza. Giza has no chest specialist: the nearest (Cairo) first, then ENT
    # in Giza as a labelled alternative. Ordered by experience: no ranking is claimed.
    t3 = chat(client, T3)
    assert t3["action"] == "list_doctors" and t3["status"] == "not_available_here"
    assert (t3["branch_id"], t3["specialty_id"]) == ("GIZ", "PULM")
    assert t3["doctors"] == []
    assert ids(t3["available_doctors"]) == ["D-CAI-PULM-01"]
    assert t3["alternative_specialty"]["specialty_id"] == "ENT"
    assert ids(t3["alternative_doctors"]) == ["D-GIZ-ENT-01"]
    assert t3["sorted_by"] == "years_experience"
    assert "first_contact_doctors" not in t3
    assert t3["available_doctors"][0]["years_experience"] > 0

    # T4: the same request spelt correctly gives the same result.
    t4 = chat(client, T4)
    assert {k: v for k, v in t4.items() if k != "requested_location"} == {
        k: v for k, v in t3.items() if k != "requested_location"
    }
    assert [c["purpose"] for c in llm.calls].count("medical") == 1  # advice given once


def test_disclaimer_only_on_the_first_medical_answer(client: TestClient) -> None:
    first = chat(client, COUGH_QUESTION)["answer"]
    second = chat(client, T1)["answer"]
    assert DISCLAIMER in first and DISCLAIMER not in second


# --- no place known → ask, never list ---------------------------------------------------


def test_cough_doctors_without_a_place_ask_where(client: TestClient, llm: FakeLLM) -> None:
    body = chat(client, COUGH_LIST)
    assert "answer" in body  # a question, no doctor cards
    situation, facts = guide_calls(llm)[-1]
    assert situation == "ask_location" and facts["recommended_specialty"] == "الأمراض الصدرية"
    assert facts["branches_with_this_specialty"] == ["القاهرة", "الرياض"]
    assert slots(client)["specialty_ids"] == ["PULM", "ENT"]


def test_symptom_put_in_specialty_still_matches(client: TestClient) -> None:
    chat(client, "عايز دكتور كحة")
    assert slots(client)["specialty_ids"] == ["PULM", "ENT"]


def test_cough_booking_without_a_place_asks(client: TestClient, llm: FakeLLM) -> None:
    body = chat(client, COUGH_BOOK)
    # The fake's "Hi!" fails the Arabic check, so the template is the reply.
    assert "في أي دولة أو مدينة" in body["answer"] and "الأمراض الصدرية" in body["answer"]
    assert guide_calls(llm)[-1][0] == "ask_location"


def test_heart_disease_booking_asks_where(client: TestClient) -> None:
    body = chat(client, HEART)
    assert "answer" in body
    assert slots(client)["specialty_ids"] == ["CARD"]


# --- a place known → both groups, the recommended one first -----------------------------


def test_cough_booking_in_egypt(client: TestClient) -> None:
    """ "كحة شديدة": severe → Pulmonology first and recommended; ENT still shown."""
    body = chat(client, IN_EGYPT)
    assert body["action"] == "select_doctor"
    assert ids(body["doctors"]) == ["D-CAI-PULM-01"]  # the groups are not mixed
    assert (body["location_scope"], body["country"], body["requested_location"]) == (
        "country",
        "Egypt",
        "مصر",
    )
    assert "branch_id" not in body
    assert body["alternative_specialty"]["specialty_id"] == "ENT"
    assert ids(body["alternative_doctors"]) == ["D-CAI-ENT-01", "D-GIZ-ENT-01"]
    pulm, ent = body["specialties"]
    assert pulm["recommended"] is True and "recommended" not in ent
    assert pulm["hint"] == "severe or persistent cough, or with shortness of breath"
    assert ent["hint_ar"] == "كحة أخف أو مع أعراض في الحلق أو الأنف أو الجيوب الأنفية"
    assert body["alternative_specialty"]["hint"].startswith("milder cough")


def test_cough_booking_in_saudi_arabia(client: TestClient) -> None:
    body = chat(client, IN_SAUDI)
    assert ids(body["doctors"]) == ["D-RUH-PULM-01"]
    assert body["country"] == "Saudi Arabia" and body["location_scope"] == "country"


def test_cough_booking_in_cairo(client: TestClient) -> None:
    body = chat(client, IN_CAIRO)
    assert ids(body["doctors"]) == ["D-CAI-PULM-01"] and body["branch_id"] == "CAI"


def test_throat_symptoms_put_ent_first(client: TestClient) -> None:
    """A cough with a sore throat (not severe) → ENT first and recommended, chest second."""
    body = chat(client, THROAT_CAIRO)
    assert ids(body["doctors"]) == ["D-CAI-ENT-01"]
    assert body["specialties"][0] == {
        "specialty_id": "ENT",
        "name": "Ear, Nose & Throat",
        "name_ar": "الأنف والأذن والحنجرة",
        "hint": "milder cough, or with throat, nose or sinus symptoms",
        "hint_ar": "كحة أخف أو مع أعراض في الحلق أو الأنف أو الجيوب الأنفية",
        "recommended": True,
    }
    assert body["alternative_specialty"]["specialty_id"] == "PULM"
    assert ids(body["alternative_doctors"]) == ["D-CAI-PULM-01"]


def test_plain_cough_shows_both_without_a_recommendation(client: TestClient) -> None:
    body = chat(client, "عندي كحة وعايز احجز في القاهرة")
    assert ids(body["doctors"]) == ["D-CAI-PULM-01"]
    assert ids(body["alternative_doctors"]) == ["D-CAI-ENT-01"]
    assert all("recommended" not in s for s in body["specialties"])
    assert all(s["hint"] for s in body["specialties"])


def test_cough_booking_in_abu_dhabi(client: TestClient) -> None:
    body = chat(client, IN_ABU_DHABI)
    assert body["action"] == "book_appointment" and body["status"] == "not_available_here"
    assert body["no_branch_in_city"] is True
    assert (body["city"], body["city_ar"]) == ("Abu Dhabi", "أبوظبي")
    assert (body["country"], body["location_scope"]) == ("United Arab Emirates", "country")
    # No chest doctor in the UAE: the nearest are abroad; no ENT there either → IM in Dubai.
    assert ids(body["available_doctors"]) == ["D-CAI-PULM-01", "D-RUH-PULM-01"]
    assert ids(body["first_contact_doctors"]) == ["D-DXB-IM-01"]
    assert "doctor_id" not in body  # nothing booked


def test_cough_answer_then_who_then_dubai(client: TestClient, llm: FakeLLM) -> None:
    chat(client, COUGH_QUESTION)
    who = chat(client, "مع مين")
    assert "answer" in who and guide_calls(llm)[-1][0] == "ask_location"
    dubai = chat(client, "دبي")
    assert dubai["status"] == "not_available_here" and dubai["branch_id"] == "DXB"
    assert dubai["match_source"] == "context" and dubai["matched_condition"] == "persistent_cough"
    assert ids(dubai["available_doctors"]) == ["D-CAI-PULM-01", "D-RUH-PULM-01"]
    assert ids(dubai["first_contact_doctors"]) == ["D-DXB-IM-01"]
    assert "doctors" not in dubai  # never every Dubai doctor


def test_newer_cough_answer_beats_older_cardiology_listing(client: TestClient) -> None:
    cardio = chat(client, JEDDAH_CARDIO)
    assert cardio["specialty_id"] == "CARD" and cardio["branch_id"] == "JED"
    chat(client, COUGH_QUESTION)
    body = chat(client, "اه عايز احجز ضروري")
    # Jeddah (remembered) has no chest doctor: Riyadh (same country) first, then ENT in
    # Jeddah as the labelled alternative. No cardiologist.
    assert body["action"] == "book_appointment" and body["status"] == "not_available_here"
    assert ids(body["available_doctors"]) == ["D-RUH-PULM-01"]
    assert ids(body["alternative_doctors"]) == ["D-JED-ENT-01"]
    booked = chat(client, "the second one")  # numbered as shown: Riyadh PULM, Jeddah ENT
    assert booked["status"] == "ready" and booked["doctor_id"] == "D-JED-ENT-01"


def test_country_follow_up_keeps_the_specialty(client: TestClient) -> None:
    chat(client, JEDDAH_CARDIO)
    body = chat(client, "لا في مصر")
    assert body["action"] == "list_doctors" and body["specialty_id"] == "CARD"
    assert ids(body["doctors"]) == ["D-CAI-CARD-01", "D-ALX-CARD-01"]
    assert body["country"] == "Egypt"


def test_ask_then_country_lists_the_primary_by_experience(client: TestClient) -> None:
    ask = chat(client, "عندي ضغط وعايز احجز")  # Cardiology first, Internal Medicine second
    assert "answer" in ask
    body = chat(client, "في السعودية")
    assert body["action"] == "select_doctor" and specialties(body) == ["CARD", "IM"]
    assert ids(body["doctors"]) == ["D-RUH-CARD-01", "D-RUH-CARD-02", "D-JED-CARD-01"]
    years = [d["years_experience"] for d in body["doctors"][:2]]
    assert years == sorted(years, reverse=True)


def test_district_resolves_to_its_branch(client: TestClient) -> None:
    chat(client, COUGH_QUESTION)
    body = chat(client, "عايز احجز مع دكتور مدينة نصر")
    assert body["branch_id"] == "CAI" and body["requested_location"] == "مدينة نصر"
    assert ids(body["doctors"]) == ["D-CAI-PULM-01"]


def test_unsure_place_asks_did_you_mean(client: TestClient, llm: FakeLLM) -> None:
    chat(client, COUGH_QUESTION)
    body = chat(client, "عايز احجز في مصري")
    assert body == {"answer": "هل تقصد مصر؟"}  # template: the fake's text fails the check
    assert guide_calls(llm)[-1] == ("confirm_place", {"user_wrote": "مصري", "did_you_mean": "مصر"})


def test_unknown_symptom_uses_the_knowledge_base(client: TestClient) -> None:
    body = chat(client, "I need a doctor in Cairo for an odd feeling after meals")
    assert specialties(body) == ["PULM", "ENT"]  # the fake KB's top entry
    assert body["matched_condition"] == "persistent_cough"


def test_ungrounded_symptom_goes_to_internal_medicine(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    client = build_client(tmp_path, hospital_dataset, FakeLLM(ROUTES), FakeRetriever([]))
    body = chat(client, "Book a doctor for xyz in Dubai")
    assert specialties(body) == ["IM"] and body["match_source"] == "symptoms"
    assert ids(body["doctors"]) == ["D-DXB-IM-01"]


def test_explicit_all_doctors_in_dubai(client: TestClient) -> None:
    body = chat(client, "Who are the doctors in Dubai?")
    assert body["action"] == "list_doctors" and body["branch_id"] == "DXB"
    assert len(body["doctors"]) == 9 and {d["branch_id"] for d in body["doctors"]} == {"DXB"}


# --- medical answers -------------------------------------------------------------------


def test_best_doctor_question_is_grounded(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    """The router's queries keep only the health question; if they still miss, the search is
    retried with the symptom words alone."""
    retriever = KeywordRetriever([PERSISTENT_COUGH])
    bad_router = {
        BEST_DOCTOR: {
            "route": "medical",
            "entities": {"symptoms": "سعال"},
            "query_msa": "من هو أفضل طبيب لديكم لعلاج السعال بشكل عاجل؟",
            "query_en": "Who is your best doctor for an urgent cough?",
        }
    }
    llm = FakeLLM(bad_router, medical=[COUGH_ANSWER])
    client = build_client(tmp_path, hospital_dataset, llm, retriever)
    body = chat(client, BEST_DOCTOR)
    assert "الأمراض الصدرية" in body["answer"]
    assert "لا تتوفر لدي معلومات محددة" not in body["answer"]  # not the "not in our guide" line
    assert retriever.searches[-1] == ["سعال", "سعال"]
    steps = client.get("/api/v1/sessions/s1/trace").json()["steps"]
    medical = [s for s in steps if s["event"] == "chat_turn"][-1]["medical"]
    assert medical["used_entry_ids"] == ["persistent_cough"]
    assert medical["retried_with_symptoms"] is True


class KeywordRetriever(FakeRetriever):
    """Finds an entry only when a query is just about the symptom (no booking words)."""

    def retrieve(self, queries: list[str], lang: str) -> list:
        self.searches.append(queries)
        noisy = ("أفضل طبيب", "best doctor")
        if all(any(n in q for n in noisy) for q in queries):
            return []
        return [replace(e, lang=lang) for e in self.entries]


def test_voice_transcript_reaches_the_chat_unchanged(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    """The UI sends the transcript as typed text: the stored user turn and the audit log
    keep the Egyptian words; dialect → MSA is only the router's internal copy."""
    spoken = "انا عايز أحجز مع دكتور، عندي كحة جامدة من امبارح"
    llm = FakeLLM({spoken: book("كحة جامدة")})
    client = build_client(tmp_path, hospital_dataset, llm)
    chat(client, spoken)
    trace = client.get("/api/v1/sessions/s1/trace").json()
    assert trace["state"]["recent_turns"][0]["content"] == spoken
    turn = [s for s in trace["steps"] if s["event"] == "chat_turn"][-1]
    assert turn["message"] == spoken
    router_input = llm.calls[0]["messages"][-1]["content"]
    assert f"<message>{spoken}</message>" in router_input  # MSA copy is added separately
