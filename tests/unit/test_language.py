"""Language detection, explicit language requests and dialect → MSA (Phase 3.1)."""

import pytest

from app.services.language import detect, dialect_to_msa, is_msa, requested_language


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("أعاني من صداع وحرارة منذ يومين", "ar"),  # MSA
        ("عندي صداع جامد وسخونية من امبارح", "ar"),  # Egyptian
        ("أبغى أحجز موعد عند دكتور قلب", "ar"),  # Gulf
        ("بدي احجز موعد، شو المواعيد؟", "ar"),  # Levantine
        ("I have a headache and fever", "en"),
        ("عندي MRI result", "ar"),  # mixed, mostly Arabic letters
        ("I need the doctor list for عيون", "en"),  # mixed, mostly Latin letters
        ("3ndy sda3 gamed", "en"),  # Franco-Arabic is treated as English
    ],
)
def test_detect(text: str, lang: str) -> None:
    assert detect(text) == lang


def test_detect_without_letters_uses_fallback() -> None:
    assert detect("123 !!", fallback="ar") == "ar"
    assert detect("") == "en"


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("Please answer in English", "en"),
        ("reply in arabic please", "ar"),
        ("رد بالإنجليزي لو سمحت", "en"),
        ("ممكن تكلمني بالعربية", "ar"),
        ("باللغة العربية من فضلك", "ar"),
        ("I have a headache", None),
        ("عندي صداع", None),
    ],
)
def test_requested_language(text: str, lang: str | None) -> None:
    assert requested_language(text) == lang


@pytest.mark.parametrize(
    ("dialect", "msa"),
    [
        ("عندي صداع جامد وسخونية", "عندي صداع شديد وحرارة"),
        ("راسي يعورني حيل", "رأسي يؤلمني جدًا"),
        ("وعايز أعرف ازاي أحجز", "وأريد أعرف كيف أحجز"),
        ("شلون أحجز الحين؟", "كيف أحجز الآن؟"),
        ("بدي موعد هلق", "أريد موعد الآن"),
        ("عندي كحة بقالي أسبوع", "عندي سعال منذ أسبوع"),
    ],
)
def test_dialect_to_msa(dialect: str, msa: str) -> None:
    assert dialect_to_msa(dialect) == msa


def test_dialect_to_msa_keeps_msa_and_names() -> None:
    for text in ("أعاني من ألم في الصدر", "مجموعة دي ام اس", "أريد طبيب أعصاب", "بالعربية"):
        assert dialect_to_msa(text) == text


def test_dialect_to_msa_whole_words_only() -> None:
    # "مش" inside "مشروب" and "ده" inside "عنده" must not change
    assert dialect_to_msa("عنده مشروب") == "عنده مشروب"


def test_converted_text_is_msa() -> None:
    assert not is_msa("عايز أحجز دلوقتي")
    assert is_msa(dialect_to_msa("عايز أحجز دلوقتي"))
