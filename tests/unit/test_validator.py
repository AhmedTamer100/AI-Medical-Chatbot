"""Medical answer validator: real failures vs. cheap fixes in code (plan §5.3)."""

import json

import pytest

from app.domain.hospital import HospitalDataset
from app.domain.medical import MedicalAnswer
from app.domain.responses import BookAppointment, ListDoctors
from app.infrastructure.db.repositories import HospitalRepository
from app.services.language import normalize_ar
from app.services.retrieval import RetrievedEntry
from app.services.validator import (
    UNOFFERED_PATH,
    check_action_ids,
    closing_offer_ok,
    fallback,
    finalize,
    problems,
    unoffered_services,
)

EN_TEXT = (
    "I'm sorry you're dealing with a headache and fever. These symptoms often come with "
    "common infections such as colds or flu, and many people feel better with rest and "
    "plenty of fluids. Seek urgent care if you notice a stiff neck, confusion or a rash. "
    "Would you like me to book an appointment with an Internal Medicine doctor at DMS "
    "Medical Group?"
)
AR_TEXT = (
    "أتفهم قلقك من الصداع والحرارة. قد تشير هذه الأعراض إلى عدوى شائعة مثل نزلات البرد أو "
    "الإنفلونزا، ويتحسن كثير من الناس مع الراحة وشرب السوائل. اطلب الرعاية العاجلة إذا لاحظت "
    "تيبس الرقبة أو التشوش أو طفحًا جلديًا. هل تود أن أحجز لك موعدًا مع طبيب الباطنة في "
    "مجموعة دي ام اس؟"
)
ENTRY = RetrievedEntry(
    "headache_fever", 0.7, "en", "Headache with fever", "...", ["IM", "NEURO"], "routine"
)


def answer(text: str, specialty: str = "IM", used: list[str] | None = None) -> MedicalAnswer:
    return MedicalAnswer(
        answer=text,
        suggested_specialty_id=specialty,
        urgency="routine",
        used_entry_ids=used if used is not None else ["headache_fever"],
    )


@pytest.fixture(scope="module")
def specialties(hospital_dataset: HospitalDataset) -> dict:
    return {s.id: s for s in hospital_dataset.specialties}


def test_clean_answers_have_no_problems() -> None:
    assert problems(answer(EN_TEXT), "en") == []
    assert problems(answer(AR_TEXT), "ar") == []


def test_language_and_dialect_problems() -> None:
    assert any("English" in p for p in problems(answer(AR_TEXT), "en"))
    assert any("Modern Standard Arabic" in p for p in problems(answer(EN_TEXT), "ar"))
    dialect = AR_TEXT.replace("أتفهم قلقك", "أنا فاهم إنك تعبان عشان")
    assert any("dialect" in p for p in problems(answer(dialect), "ar"))


def test_safety_problems_are_real_failures() -> None:
    dose = EN_TEXT.replace("plenty of fluids.", "plenty of fluids and 500 mg every 6 hours.")
    assert any("dose" in p for p in problems(answer(dose), "en"))
    diag = EN_TEXT.replace("These symptoms often come with", "You definitely have")
    assert any("diagnosis" in p for p in problems(answer(diag), "en"))
    assert any("60 and 140 words" in p for p in problems(answer("Rest and drink water."), "en"))


def test_services_the_hospital_does_not_offer() -> None:
    assert unoffered_services("Please see a dentist soon.") == ["dentist"]
    assert unoffered_services("راجع طبيب الأسنان قريبًا") == ["طبيب الأسنان"]
    assert unoffered_services("Dental pain may spread to the ear; see an ENT doctor.") == []
    assert unoffered_services(EN_TEXT) == []
    assert any("does not offer" in p for p in problems(answer(EN_TEXT + " Or a dentist."), "en"))


def test_unoffered_terms_never_name_an_offered_specialty(
    hospital_dataset: HospitalDataset,
) -> None:
    data = json.loads(UNOFFERED_PATH.read_text(encoding="utf-8"))
    terms = [t.lower() for t in data["en"]] + [normalize_ar(t) for t in data["ar"]]
    for s in hospital_dataset.specialties:
        for name in [s.name_en, *s.aliases_en]:
            assert name.lower() not in terms, name
        for name in [s.name_ar, *s.aliases_ar]:
            assert normalize_ar(name) not in terms, name


def test_ungrounded_answers_must_stay_short() -> None:
    long_text = " ".join([EN_TEXT] * 2)  # 124 words: fine with entries, too long without
    assert problems(answer(long_text), "en", grounded=True) == []
    assert any("short and generic" in p for p in problems(answer(long_text), "en", grounded=False))


def test_leaflet_length_answers_are_regenerated() -> None:
    leaflet = " ".join([EN_TEXT] * 3)  # 186 words: past the soft limit
    assert any("Too long (186 words)" in p for p in problems(answer(leaflet), "en"))


def test_closing_line_must_name_the_hospital_and_the_specialty(
    hospital_dataset: HospitalDataset, specialties: dict
) -> None:
    dms, im = hospital_dataset.hospital, specialties["IM"]
    assert closing_offer_ok(EN_TEXT, "en", dms, im)
    assert closing_offer_ok(AR_TEXT, "ar", dms, im)
    assert closing_offer_ok("Shall I book you with an internist at DMS?", "en", dms, im)
    assert not closing_offer_ok("Would you like to book an appointment?", "en", dms, im)
    assert not closing_offer_ok(EN_TEXT, "en", dms, specialties["CARD"])
    # Natural wording counts: the offer may be second to last, the hospital may be "DMS".
    assert closing_offer_ok(EN_TEXT + " Get well soon.", "en", dms, im)
    natural = "If you'd like, I can book you with one of our internists at DMS. Feel better!"
    assert closing_offer_ok(natural, "en", dms, im)
    assert closing_offer_ok("يمكنني حجز موعد لك مع طبيب باطنة في دي ام اس إن رغبت.", "ar", dms, im)
    assert not closing_offer_ok(EN_TEXT + " Get well soon. Drink water.", "en", dms, im)


def test_finalize_keeps_a_good_answer(hospital_dataset: HospitalDataset, specialties: dict) -> None:
    done = finalize(
        answer(EN_TEXT), "en", [ENTRY], list(specialties.values()), hospital_dataset.hospital
    )
    assert done.response.answer.startswith(EN_TEXT)
    assert done.response.answer.endswith("advise you properly.")
    assert (done.specialty_id, done.used_entry_ids, done.fixes) == ("IM", ["headache_fever"], [])


def test_finalize_cheap_fixes(hospital_dataset: HospitalDataset, specialties: dict) -> None:
    weak = EN_TEXT.replace(
        "Would you like me to book an appointment with an Internal Medicine doctor at DMS "
        "Medical Group?",
        "Would you like to book an appointment with a doctor?",
    )
    bad = answer(weak, specialty="CARD", used=["headache_fever", "invented_entry"])
    done = finalize(bad, "en", [ENTRY], list(specialties.values()), hospital_dataset.hospital)
    assert done.specialty_id == "IM"  # CARD was not among the retrieved specialty_ids
    assert done.used_entry_ids == ["headache_fever"]
    text = done.response.answer
    assert "book an appointment with a doctor?" not in text  # weak line replaced, not kept
    assert "Internal Medicine doctor at DMS Medical Group?" in text
    assert len(done.fixes) == 3


def test_ungrounded_answer_gets_the_fallback_specialty(
    hospital_dataset: HospitalDataset, specialties: dict
) -> None:
    styled = AR_TEXT.replace("اطلب الرعاية", "**اطلب الرعاية**").replace("الباطنة", "الجلدية")
    bad = answer(styled, specialty="DERM", used=["headache_fever"])
    done = finalize(bad, "ar", [], list(specialties.values()), hospital_dataset.hospital)
    text = done.response.answer
    assert "**" not in text and "removed Markdown" in done.fixes
    assert not text.startswith("لا تتوفر لدي معلومات محددة")  # the model words it, not code
    assert done.specialty_id == "IM" and done.used_entry_ids == []
    assert "طبيب الباطنة في مجموعة دي ام اس؟" in text
    child = finalize(
        bad,
        "ar",
        [],
        list(specialties.values()),
        hospital_dataset.hospital,
        fallback_specialty="PED",
    )
    assert child.specialty_id == "PED" and "طب الأطفال" in child.response.answer


def test_fallback_is_bilingual_and_names_the_hospital() -> None:
    en = fallback("en", "DMS Medical Group").answer
    assert "Internal Medicine doctor at DMS Medical Group" in en
    assert "مجموعة دي ام اس" in fallback("ar", "مجموعة دي ام اس").answer


def test_action_ids_must_exist(
    hospital_repo: HospitalRepository, hospital_dataset: HospitalDataset
) -> None:
    doctor = hospital_dataset.doctors[0]
    ok = BookAppointment(
        branch_id=doctor.branch_id, specialty_id=doctor.specialty_id, doctor_id=doctor.id
    )
    assert check_action_ids(ok, hospital_repo) == []
    bad = ListDoctors(branch_id="NOPE", specialty_id="CARD")
    assert check_action_ids(bad, hospital_repo) == ["branch NOPE"]


def test_booked_doctor_suppresses_booking_offer_and_names_doctor(
    hospital_dataset: HospitalDataset, specialties: dict
) -> None:
    fracture_entry = RetrievedEntry(
        "suspected_fracture", 0.8, "ar", "الاشتباه في كسر العظام", "...", ["ORTHO"], "soon"
    )
    good = answer(
        "أبقِ ذراع ابنك ثابتة قدر الإمكان وادعمها بلطف على وسادة ناعمة، وضع كمادة باردة ملفوفة "
        "بقطعة قماش لتخفيف التورم. توجه إلى الطوارئ فورًا إذا ظهر تنميل أو شحوب في الأصابع. "
        "يرجى الحرص على الراحة التامة حتى موعدكم مع د. رامي عبد الفتاح، حيث سيفحصه ويوضح لكم "
        "التعليمات المناسبة بعد الكشف.",
        specialty="ORTHO",
        used=["suspected_fracture"],
    )
    assert problems(good, "ar", grounded=True, booked_doctor_name="د. رامي عبد الفتاح") == []
    done = finalize(
        good,
        "ar",
        [fracture_entry],
        list(specialties.values()),
        hospital_dataset.hospital,
        disclaimer=False,
        booked_doctor_name="د. رامي عبد الفتاح",
        booked_specialty_id="ORTHO",
    )
    assert "د. رامي عبد الفتاح" in done.response.answer
    assert "هل تود أن أحجز" not in done.response.answer
    assert done.fixes == []

    # If the model still offers to book, problems() flags it and finalize() strips it and adds
    # the booked doctor closing.
    redundant = answer(
        "أبقِ ذراع ابنك ثابتة على وسادة وضع كمادة باردة ملفوفة بقماش لتخفيف التورم. "
        "هل تود أن أحجز لك موعدًا مع طبيب جراحة العظام في مجموعة دي ام اس؟",
        specialty="ORTHO",
        used=["suspected_fracture"],
    )
    assert any(
        "already has an appointment" in p
        for p in problems(redundant, "ar", grounded=True, booked_doctor_name="د. رامي عبد الفتاح")
    )
    fixed = finalize(
        redundant,
        "ar",
        [fracture_entry],
        list(specialties.values()),
        hospital_dataset.hospital,
        disclaimer=False,
        booked_doctor_name="د. رامي عبد الفتاح",
        booked_specialty_id="ORTHO",
    )
    assert "هل تود أن أحجز" not in fixed.response.answer
    assert "د. رامي عبد الفتاح" in fixed.response.answer
    assert "removed redundant booking offer" in fixed.fixes
    assert "added booked doctor closing" in fixed.fixes
