"""Phase 5 medical path through POST /api/v1/chat, with the fake LLM and a fake retriever."""

from pathlib import Path

from app.domain.hospital import HospitalDataset
from app.services.retrieval import RetrievedEntry
from tests.fixtures.fakes import FakeLLM, FakeRetriever
from tests.integration.test_chat_api import build_client, chat

EN_Q = "I've been having a severe headache and fever for two days, what should I do?"
AR_Q = "عندي صداع جامد وسخونية بقالي يومين، أعمل إيه؟"
ROUTES = {
    EN_Q: {
        "route": "medical",
        "query_en": "Severe headache and fever for two days, what should I do?",
        "query_msa": "صداع شديد وحرارة منذ يومين، ماذا أفعل؟",
    },
    AR_Q: {
        "route": "medical",
        "query_en": "Severe headache and fever for two days, what should I do?",
        "query_msa": "أعاني من صداع شديد وحرارة منذ يومين، ماذا أفعل؟",
    },
    "Can I take something for a toothache?": {"route": "medical"},
    "my nephew has an immune disease, which doctor should he see?": {
        "route": "medical",
        "entities": {"symptoms": "immune disease"},
    },
}
EN_ANSWER = (
    "I'm sorry you're dealing with a headache and fever. These symptoms often come with "
    "common infections such as colds or flu, and many people feel better with rest and "
    "plenty of fluids. Seek urgent care if you notice a stiff neck, confusion or a rash. "
    "Would you like me to book an appointment with an Internal Medicine doctor at DMS "
    "Medical Group?"
)
AR_ANSWER = (
    "أتفهم قلقك من الصداع والحرارة. قد تشير هذه الأعراض إلى عدوى شائعة مثل نزلات البرد أو "
    "الإنفلونزا، ويتحسن كثير من الناس مع الراحة وشرب السوائل. اطلب الرعاية العاجلة إذا لاحظت "
    "تيبس الرقبة أو التشوش أو طفحًا جلديًا. هل تود أن أحجز لك موعدًا مع طبيب الباطنة في "
    "مجموعة دي ام اس؟"
)
ENTRY = RetrievedEntry(
    "headache_fever", 0.72, "en", "Headache with fever", "# Headache with fever", ["IM"], "soon"
)


def medical(answer: str, **extra: object) -> dict:
    return {
        "answer": answer,
        "suggested_specialty_id": "IM",
        "urgency": "soon",
        "used_entry_ids": ["headache_fever"],
        **extra,
    }


def make(tmp_path: Path, dataset: HospitalDataset, answers: list[dict], entries=None):  # noqa: ANN001, ANN201
    llm = FakeLLM(ROUTES, medical=answers)
    retriever = FakeRetriever([ENTRY] if entries is None else entries)
    return build_client(tmp_path, dataset, llm, retriever), llm, retriever


def test_english_answer_is_grounded_and_ends_with_booking(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    client, llm, retriever = make(tmp_path, hospital_dataset, [medical(EN_ANSWER)])
    body = chat(client, EN_Q)
    assert body["answer"].startswith(EN_ANSWER)
    assert "not a diagnosis" in body["answer"]
    queries, lang = retriever.searches[0]
    assert lang == "en" and len(queries) == 2  # the router's query_en + query_msa
    medical_call = next(c for c in llm.calls if c["purpose"] == "medical")
    prompt = medical_call["messages"][1]["content"]
    assert '<entry id="headache_fever"' in prompt and "English" in prompt
    assert (medical_call["model"], medical_call["max_tokens"]) == ("answer-model", 1024)
    assert medical_call["temperature"] == 0.4  # fresh wording; facts still from the entries
    assert "<your_last_replies>\n(none)\n</your_last_replies>" in prompt
    trace = client.get("/api/v1/sessions/s1/trace").json()
    slots = trace["state"]["slots"]
    assert slots["specialty_ids"][0] == "IM" and slots["specialty_origin"] == "symptoms"


def test_egyptian_question_gets_msa_answer(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    client, llm, retriever = make(tmp_path, hospital_dataset, [medical(AR_ANSWER)])
    body = chat(client, AR_Q)
    assert body["answer"].startswith(AR_ANSWER) and "ليست تشخيصًا" in body["answer"]
    assert retriever.searches[0][1] == "ar"
    prompt = next(c for c in llm.calls if c["purpose"] == "medical")["messages"][1]["content"]
    assert "Modern Standard Arabic" in prompt and "مجموعة دي ام اس" in prompt


def test_dialect_answer_is_regenerated_once(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    dialect = AR_ANSWER.replace("أتفهم قلقك", "أنا فاهم إنك تعبان عشان")
    client, llm, _ = make(tmp_path, hospital_dataset, [medical(dialect), medical(AR_ANSWER)])
    assert chat(client, AR_Q)["answer"].startswith(AR_ANSWER)
    calls = [c for c in llm.calls if c["purpose"] == "medical"]
    assert len(calls) == 2 and "dialect" in calls[1]["messages"][-1]["content"]


def test_still_failing_answer_uses_the_safe_fallback(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    dose = EN_ANSWER.replace("plenty of fluids.", "plenty of fluids and 500 mg every 6 hours.")
    client, llm, _ = make(tmp_path, hospital_dataset, [medical(dose)])
    body = chat(client, EN_Q)
    assert "500 mg" not in body["answer"]
    assert "Internal Medicine doctor at DMS Medical Group?" in body["answer"]
    assert [c["purpose"] for c in llm.calls].count("medical") == 2


def test_missing_booking_is_appended_in_code(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    no_booking = EN_ANSWER.split(" Would you like")[0]
    client, llm, _ = make(tmp_path, hospital_dataset, [medical(no_booking)])
    body = chat(client, EN_Q)
    assert "Internal Medicine doctor at DMS Medical Group?" in body["answer"]
    assert [c["purpose"] for c in llm.calls].count("medical") == 1  # no regeneration


def test_topic_outside_the_kb_is_answered_without_entries(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    honest = EN_ANSWER.replace(
        "I'm sorry you're dealing with a headache and fever.",
        "I don't have specific information on toothache.",
    )
    answer = medical(honest, used_entry_ids=["headache_fever"], suggested_specialty_id="DERM")
    client, llm, retriever = make(tmp_path, hospital_dataset, [answer], entries=[])
    body = chat(client, "Can I take something for a toothache?")
    # The model says it is not in the guide in its own words; no fixed line is prepended.
    assert body["answer"].startswith("I don't have specific information on toothache.")
    queries, _ = retriever.searches[0]
    assert queries[0] == "Can I take something for a toothache?"  # no router rewrite: raw + MSA
    prompt = next(c for c in llm.calls if c["purpose"] == "medical")["messages"][1]["content"]
    assert "(no matching entries)" in prompt
    trace = client.get("/api/v1/sessions/s1/trace").json()
    # DERM was not retrieved, so the suggestion falls back to Internal Medicine
    slots = trace["state"]["slots"]
    assert slots["specialty_ids"][0] == "IM" and slots["specialty_origin"] == "symptoms"
    assert "<fallback_specialty>IM</fallback_specialty>" in prompt


def test_child_outside_the_kb_falls_back_to_pediatrics(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    """ "My nephew has an immune disease, where do we go?" with nothing in the guide."""
    answer = medical(
        "This topic is not covered in our medical guide, but a pediatrician can assess him "
        "and refer him on if needed. I can book you with a Pediatrics doctor at DMS.",
        used_entry_ids=[],
        suggested_specialty_id="PED",
    )
    client, llm, _ = make(tmp_path, hospital_dataset, [answer], entries=[])
    chat(client, "my nephew has an immune disease, which doctor should he see?")
    prompt = next(c for c in llm.calls if c["purpose"] == "medical")["messages"][1]["content"]
    assert "<fallback_specialty>PED</fallback_specialty>" in prompt
    slots = client.get("/api/v1/sessions/s1/trace").json()["state"]["slots"]
    assert slots["specialty_ids"] == ["PED"]


def test_model_emergency_urgency_gives_emergency_reply(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    client, _, _ = make(tmp_path, hospital_dataset, [medical(EN_ANSWER, urgency="emergency")])
    body = chat(client, EN_Q)
    assert "emergency" in body["answer"].lower() and EN_ANSWER not in body["answer"]


def test_booked_ortho_interim_advice_names_doctor_and_unrelated_still_offers_booking(
    tmp_path: Path, hospital_dataset: HospitalDataset
) -> None:
    fracture_entry = RetrievedEntry(
        "suspected_fracture",
        0.81,
        "ar",
        "الاشتباه في كسر العظام",
        "# الاشتباه في كسر العظام",
        ["ORTHO"],
        "soon",
    )
    headache_entry = RetrievedEntry(
        "headache_fever",
        0.78,
        "ar",
        "الصداع مع الحمى",
        "# الصداع مع الحمى",
        ["IM", "NEURO"],
        "soon",
    )

    class DualRetriever:
        def __init__(self) -> None:
            self.searches: list[list[str]] = []

        def retrieve(self, queries: list[str], lang: str) -> list[RetrievedEntry]:
            self.searches.append(queries)
            text = " ".join(queries)
            if any(w in text for w in ("اتكسرت", "كسر", "fracture", "broken")):
                return [fracture_entry]
            if any(w in text for w in ("صداع", "حمى", "headache", "fever")):
                return [headache_entry]
            return []

    routes = {
        "ابني اتكسرت ايده و عايزة احجز مع دكتور عظام شاطر في الجيزة": {
            "route": "action",
            "action": "list_doctors",
            "entities": {"specialty": "عظام", "location": "الجيزة"},
        },
        "احجز مع د. رامي عبد الفتاح": {
            "route": "action",
            "action": "book_appointment",
            "entities": {"doctor": "د. رامي عبد الفتاح"},
        },
        "طب اعمل ايه مع ابني لحد ما يجي للدكتور": {
            "route": "medical",
            "uses_context": False,  # even if router misses context, code rescues fracture retrieval
            "query_msa": "ما الذي يمكنني فعله مع ابني حتى يأتي الطبيب؟",
            "query_en": "What should I do with my son until he sees the doctor?",
        },
        "أعاني من صداع شديد وحمى منذ يومين، فماذا عليّ أن أفعل ؟": {
            "route": "medical",
            "query_msa": "أعاني من صداع شديد وحمى منذ يومين، فماذا أفعل؟",
            "query_en": "Severe headache and fever for two days, what should I do?",
        },
    }
    ortho_advice = {
        "answer": (
            "أبقِ ذراع ابنك ثابتة قدر الإمكان وادعمها بلطف على وسادة ناعمة، وضع كمادة باردة "
            "ملفوفة بقطعة قماش لتخفيف التورم وتجنب تحريكها أو تقويمها. توجه للطوارئ فورًا إذا "
            "ظهر تنميل أو برودة أو شحوب في الأصابع. يرجى الحرص على الراحة حتى موعدكم مع "
            "د. رامي عبد الفتاح، حيث سيفحصه ويوضح لكم التعليمات المناسبة بعد الكشف."
        ),
        "suggested_specialty_id": "ORTHO",
        "urgency": "soon",
        "used_entry_ids": ["suspected_fracture"],
    }
    headache_advice = {
        "answer": AR_ANSWER,
        "suggested_specialty_id": "IM",
        "urgency": "soon",
        "used_entry_ids": ["headache_fever"],
    }
    llm = FakeLLM(routes, medical=[ortho_advice, headache_advice])
    retriever = DualRetriever()
    client = build_client(tmp_path, hospital_dataset, llm, retriever)  # type: ignore[arg-type]

    listed = chat(client, "ابني اتكسرت ايده و عايزة احجز مع دكتور عظام شاطر في الجيزة")
    assert listed["action"] == "list_doctors" and listed["specialty_id"] == "ORTHO"
    booked = chat(client, "احجز مع د. رامي عبد الفتاح")
    assert booked["action"] == "book_appointment" and booked["status"] == "ready"
    assert booked["doctor_id"] == "D-GIZ-ORTHO-01"

    # Follow-up about the booked issue: rescues fracture KB, passes <booked_appointment>,
    # mentions Dr. Ramy, and does NOT offer to book again.
    interim = chat(client, "طب اعمل ايه مع ابني لحد ما يجي للدكتور")
    assert "د. رامي عبد الفتاح" in interim["answer"]
    assert "هل تود أن أحجز" not in interim["answer"]
    assert "طفلك" not in interim["answer"]
    medical_calls = [c for c in llm.calls if c["purpose"] == "medical"]
    first_prompt = medical_calls[0]["messages"][1]["content"]
    assert "<booked_appointment>" in first_prompt
    assert "د. رامي عبد الفتاح" in first_prompt
    assert '<entry id="suspected_fracture"' in first_prompt

    # Unrelated symptom in the same session: NOT covered by ORTHO booking → MUST offer booking.
    unrelated = chat(client, "أعاني من صداع شديد وحمى منذ يومين، فماذا عليّ أن أفعل ؟")
    assert "هل تود أن أحجز" in unrelated["answer"]
    second_prompt = [c for c in llm.calls if c["purpose"] == "medical"][1]["messages"][1]["content"]
    assert "<booked_appointment>" not in second_prompt
