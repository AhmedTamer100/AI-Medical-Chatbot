"""KB generation helpers: strict schema, dialect markers, entry checks (no network)."""

from app.domain.knowledge import KBContent, KBSection, KBTopic
from app.domain.routing import RouterDecision
from app.infrastructure.llm.schema import to_strict_schema
from app.services.kb_checks import check_kb_content, find_doses
from app.services.language import dialect_markers, is_msa, normalize_ar

# --- strict schema ---


def _objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from _objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from _objects(v)


def test_strict_schema_rules_hold_for_every_object() -> None:
    for model in (RouterDecision, KBContent):
        schema = to_strict_schema(model)
        assert "$defs" not in schema and "$ref" not in str(schema)
        for obj in _objects(schema):
            assert obj["additionalProperties"] is False
            assert set(obj["required"]) == set(obj["properties"])


def test_all_model_fields_survive_including_title() -> None:
    schema = to_strict_schema(KBContent)
    section = schema["properties"]["en"]
    assert set(section["properties"]) == set(KBSection.model_fields)
    assert "title" in section["required"]
    assert set(schema["properties"]) == set(KBContent.model_fields)


def test_optional_fields_become_null_unions() -> None:
    props = to_strict_schema(RouterDecision)["properties"]
    assert props["query_en"]["type"] == ["string", "null"]
    assert props["action"]["type"] == ["string", "null"]
    assert None in props["action"]["enum"]
    assert props["entities"]["properties"]["doctor"]["type"] == ["string", "null"]


# --- language ---


def test_normalize_ar() -> None:
    assert normalize_ar("أَحْمَد إلى مستشفى آمنة") == "احمد الي مستشفي امنه"


def test_dialect_markers_found() -> None:
    assert "عايز" in dialect_markers("أنا عايز أحجز دلوقتي")
    assert "شلون" in dialect_markers("شلون أحجز موعد؟")
    assert not is_msa("ليش راسي يوجعني")


def test_msa_text_has_no_markers() -> None:
    msa = "يُنصح بالراحة التامة وشرب كميات كافية من الماء، وإذا استمرت الأعراض فراجع الطبيب."
    assert dialect_markers(msa) == []
    # hospital name contains "دي", which must not count as a dialect marker
    assert is_msa("مرحبًا بك في مجموعة دي ام اس")


def test_markers_match_whole_words_only() -> None:
    assert is_msa("المشي مفيد للصحة")  # contains "مش" inside a word


# --- entry checks ---


def _section(lang: str, n_words: int = 40) -> KBSection:
    word = "word" if lang == "en" else "كلمة"
    filler = " ".join([word] * n_words)
    return KBSection(
        title=word,
        summary=filler,
        symptoms=[filler[:30], filler[:30]],
        possible_causes=[filler[:30], filler[:30]],
        self_care=[filler[:30], filler[:30]],
        red_flags=[filler[:30], filler[:30]],
        when_to_see_doctor=filler,
    )


TOPIC = KBTopic(id="headache_fever", title_en="Headache with fever", specialty_ids=["IM", "NEURO"])


def _content(**overrides) -> KBContent:
    data = {
        "specialty_ids": ["IM"],
        "urgency": "routine",
        "en": _section("en", 100),
        "ar": _section("ar", 80),
    }
    data.update(overrides)
    return KBContent(**data)


def test_valid_content_passes() -> None:
    assert check_kb_content(_content(), TOPIC) == []


def test_specialty_outside_topic_is_flagged() -> None:
    issues = check_kb_content(_content(specialty_ids=["CARD"]), TOPIC)
    assert any("CARD" in i for i in issues)


def test_doses_are_flagged() -> None:
    assert find_doses("take 500 mg every 6 hours")
    assert find_doses("تناول ٢ حبة يوميًا")
    assert find_doses("10 ملغ")
    assert not find_doses("fever above 39.5 °C for 3 days")


def test_dialect_in_arabic_is_flagged() -> None:
    ar = _section("ar", 80).model_copy(update={"summary": "لو عايز ترتاح " + "كلمة " * 70})
    issues = check_kb_content(_content(ar=ar), TOPIC)
    assert any("dialect" in i for i in issues)


def test_empty_red_flags_and_list_sizes() -> None:
    en = _section("en", 100).model_copy(update={"red_flags": []})
    issues = check_kb_content(_content(en=en), TOPIC)
    assert "en.red_flags is empty" in issues
    assert any("en.red_flags has 0 items" in i for i in issues)
