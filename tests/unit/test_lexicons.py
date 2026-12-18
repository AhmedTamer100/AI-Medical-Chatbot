"""Symptom and place lexicons: IDs exist in the hospital data, no alias means two things."""

import json
from collections import defaultdict

import pytest

from app.domain.hospital import HospitalDataset
from app.infrastructure.db.repositories import HospitalRepository
from app.services.actions.matching import wants_best
from app.services.actions.places import PlaceResolver, lexicon_branch_ids
from app.services.actions.resolver import Resolver, clean
from app.services.actions.symptoms import lexicon_specialty_ids, match_symptoms
from app.services.language import LEXICON_DIR


def test_lexicon_ids_exist(hospital_dataset: HospitalDataset) -> None:
    assert lexicon_specialty_ids() <= {s.id for s in hospital_dataset.specialties}
    assert lexicon_branch_ids() <= {b.id for b in hospital_dataset.branches}


def test_no_place_alias_points_to_two_places() -> None:
    data = json.loads((LEXICON_DIR / "locations.json").read_text(encoding="utf-8"))
    seen: dict[str, set[str]] = defaultdict(set)
    for bid, aliases in data["branches"].items():
        for a in aliases:
            seen[clean(a)].add(f"branch:{bid}")
    for bid, aliases in data["districts"].items():
        for a in aliases:
            seen[clean(a)].add(f"branch:{bid}")
    for code, country in data["countries"].items():
        for a in country["aliases"]:
            seen[clean(a)].add(f"country:{code}")
        for city in country["cities"]:
            for a in city["aliases"]:
                seen[clean(a)].add(f"city:{city['en']}")
    clashes = {k: v for k, v in seen.items() if len(v) > 1}
    assert not clashes


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("عايز دكاترة كحة", ["PULM", "ENT"]),
        ("بكح من امبارح", ["PULM", "ENT"]),
        ("i have a heart disease", ["CARD"]),
        ("عندي ضغط", ["CARD", "IM"]),
        ("عندي سكر", ["ENDO"]),
        ("وجع في ضهري", ["ORTHO"]),
        ("حرقان في البول", ["URO"]),
        ("ابني عنده كحة", ["PULM", "ENT"]),  # "my son" alone does not imply Pediatrics
        ("طفلي عنده كحة", ["PED", "PULM"]),
        ("ابني اتكسرت ايده", ["ORTHO"]),
        ("my son broke his arm", []),  # no explicit fracture word unless "broken arm"
        ("broken arm", ["ORTHO"]),
        ("heartburn after meals", ["GI"]),
        ("Who are the doctors in Dubai?", []),
        ("مع مين", []),
    ],
)
def test_symptoms_map_to_specialties(text: str, expected: list[str]) -> None:
    assert match_symptoms(text).specialty_ids == expected


@pytest.mark.parametrize(
    ("text", "kind", "branches", "country"),
    [
        ("فرع اسكندرية", "branch", ["ALX"], "Egypt"),
        ("إسكندرية", "branch", ["ALX"], "Egypt"),
        ("وفي جدة", "branch", ["JED"], "Saudi Arabia"),
        ("Riyad", "branch", ["RUH"], "Saudi Arabia"),  # misspelt
        ("الجيرة", "branch", ["GIZ"], "Egypt"),  # a misplaced dot (ر for ز)
        ("في الجيرة", "branch", ["GIZ"], "Egypt"),
        ("اسكندريه", "branch", ["ALX"], "Egypt"),
        ("اسكندريا", "branch", ["ALX"], "Egypt"),
        ("Gizza", "branch", ["GIZ"], "Egypt"),
        ("مدينة نصر", "district", ["CAI"], "Egypt"),
        ("مصر الجديدة", "district", ["CAI"], "Egypt"),
        ("6th of October", "district", ["GIZ"], "Egypt"),
        ("في مصر", "country", ["CAI", "ALX", "GIZ"], "Egypt"),
        ("KSA", "country", ["RUH", "JED"], "Saudi Arabia"),
        ("المملكة", "country", ["RUH", "JED"], "Saudi Arabia"),
        ("UAE", "country", ["DXB"], "United Arab Emirates"),
        ("أبوظبي", "city", ["DXB"], "United Arab Emirates"),
        ("المنصورة", "city", ["CAI", "ALX", "GIZ"], "Egypt"),
        ("المدينة", "city", ["RUH", "JED"], "Saudi Arabia"),
    ],
)
def test_places_resolve(
    hospital_repo: HospitalRepository, text: str, kind: str, branches: list[str], country: str
) -> None:
    place = PlaceResolver(hospital_repo, Resolver(hospital_repo)).resolve(text)
    assert place is not None
    assert (place.kind, [b.id for b in place.branches], place.country_en) == (
        kind,
        branches,
        country,
    )
    assert place.no_branch_in_city == (kind == "city")


@pytest.mark.parametrize("text", ["Tokyo", "Paris", "باريس"])
def test_unknown_places(hospital_repo: HospitalRepository, text: str) -> None:
    assert PlaceResolver(hospital_repo, Resolver(hospital_repo)).resolve(text) is None


@pytest.mark.parametrize(("text", "suggested"), [("مصري", "Egypt"), ("Tokyo", None)])
def test_unsure_places_are_only_suggested(
    hospital_repo: HospitalRepository, text: str, suggested: str | None
) -> None:
    places = PlaceResolver(hospital_repo, Resolver(hospital_repo))
    assert places.resolve(text) is None
    place = places.suggest(text)
    assert (place.country_en if place else None) == suggested


@pytest.mark.parametrize(
    ("text", "best"),
    [
        ("مين احسن واحد في الجيزة", True),
        ("Who is your best cardiologist?", True),
        ("من هو أفضل طبيب لديكم؟", True),
        ("مين الدكاترة في الجيزة", False),
    ],
)
def test_best_doctor_requests(text: str, best: bool) -> None:
    assert wants_best(text) is best


def test_direct_symptoms_mark_the_second_specialty() -> None:
    assert match_symptoms("كحة").direct == ["PULM"]
    assert match_symptoms("كحة والتهاب في الحلق").direct == ["PULM", "ENT"]
