"""Branch, specialty and doctor resolution (Phase 3.3)."""

import pytest

from app.domain.session import Candidate
from app.services.actions.resolver import Resolver


@pytest.fixture(scope="module")
def resolver(hospital_repo) -> Resolver:
    return Resolver(hospital_repo)


@pytest.mark.parametrize(
    ("text", "branch_id", "kind"),
    [
        ("Cairo", "CAI", "exact"),
        ("القاهرة", "CAI", "exact"),
        ("فرع القاهرة", "CAI", "exact"),
        ("بالقاهرة", "CAI", "exact"),
        ("Riyadh branch", "RUH", "exact"),
        ("الإسكندرية", "ALX", "exact"),
        ("Alex", "ALX", "fuzzy"),
        ("Jedda", "JED", "fuzzy"),
        ("دبي", "DXB", "exact"),
    ],
)
def test_resolve_branch(resolver: Resolver, text: str, branch_id: str, kind: str) -> None:
    m = resolver.resolve_branch(text)
    assert m.kind == kind and m.one is not None and m.one.id == branch_id


@pytest.mark.parametrize("text", ["Tokyo", "", None])
def test_resolve_branch_none(resolver: Resolver, text: str | None) -> None:
    m = resolver.resolve_branch(text)
    assert m.kind == "none" and m.one is None


@pytest.mark.parametrize(
    ("text", "specialty_id"),
    [
        ("Cardiology", "CARD"),
        ("cardiologists", "CARD"),
        ("heart doctor", "CARD"),
        ("أمراض القلب", "CARD"),
        ("طبيب الأعصاب", "NEURO"),
        ("مخ وأعصاب", "NEURO"),
        ("skin", "DERM"),
        ("عيون", "OPH"),
        ("النساء والتوليد", "OBGYN"),
        ("ENT", "ENT"),
    ],
)
def test_resolve_specialty(resolver: Resolver, text: str, specialty_id: str) -> None:
    m = resolver.resolve_specialty(text)
    assert m.one is not None and m.one.id == specialty_id


def test_resolve_specialty_none(resolver: Resolver) -> None:
    assert resolver.resolve_specialty("dentist").kind == "none"


def test_doctor_exact_full_name(resolver: Resolver) -> None:
    m = resolver.resolve_doctor("Dr. Sarah Hassan")
    assert m.kind == "exact" and m.one.id == "D-CAI-NEURO-01"
    assert resolver.resolve_doctor("سارة حسن", branch_id="CAI").one.id == "D-CAI-NEURO-01"


def test_doctor_fuzzy_with_context(resolver: Resolver) -> None:
    m = resolver.resolve_doctor("dr sara", branch_id="CAI", specialty_id="NEURO")
    assert m.kind == "fuzzy" and m.one.id == "D-CAI-NEURO-01"
    assert resolver.resolve_doctor("Omar Fathi").one.name_en == "Dr. Omar Fathy"


def test_doctor_ambiguous_sarah_in_cairo(resolver: Resolver) -> None:
    for text in ("Dr. Sarah", "دكتورة سارة"):
        m = resolver.resolve_doctor(text, branch_id="CAI")
        assert m.kind == "ambiguous"
        assert {d.name_en for d in m.items} == {"Dr. Sarah Hassan", "Dr. Sarah Mahmoud"}


def test_doctor_none(resolver: Resolver) -> None:
    assert resolver.resolve_doctor("Dr. Nobody").kind == "none"


CANDIDATES = [
    Candidate(doctor_id="D-CAI-NEURO-01", name_en="Dr. Sarah Hassan", name_ar="د. سارة حسن"),
    Candidate(doctor_id="D-CAI-NEURO-02", name_en="Dr. Omar Fathy", name_ar="د. عمر فتحي"),
]


@pytest.mark.parametrize(
    ("text", "doctor_id"),
    [
        ("the second one", "D-CAI-NEURO-02"),
        ("التاني", "D-CAI-NEURO-02"),
        ("the first", "D-CAI-NEURO-01"),
        ("the last one", "D-CAI-NEURO-02"),
        ("سارة", "D-CAI-NEURO-01"),  # only one Sarah among the candidates shown
        ("Omar", "D-CAI-NEURO-02"),
    ],
)
def test_candidates_first(resolver: Resolver, text: str, doctor_id: str) -> None:
    m = resolver.resolve_doctor(text, candidates=CANDIDATES, branch_id="CAI")
    assert m.one is not None and m.one.id == doctor_id


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("neurologists", "NEURO"),  # live miss: was ambiguous with Urology
        ("the neurologists", "NEURO"),
        ("urologists", "URO"),
        ("cardiologists", "CARD"),
        ("heart doctors", "CARD"),
        ("pediatricians", "PED"),
        ("eye doctors", "OPH"),
        ("gastroenterologists", "GI"),
        ("lung doctors", "PULM"),
        ("أطباء القلب", "CARD"),
        ("قسم الباطنة", "IM"),
        ("دكاترة الأطفال", "PED"),
    ],
)
def test_specialty_plurals_and_filler_words(resolver: Resolver, text: str, expected: str) -> None:
    match = resolver.resolve_specialty(text)
    assert match.kind == "exact" and match.one is not None and match.one.id == expected


@pytest.mark.parametrize("text", ["الدكتور ده", "الطبيب هذا", "this doctor", "him"])
def test_single_candidate_demonstrative_resolves(resolver: Resolver, text: str) -> None:
    single = [Candidate(doctor_id="D-GIZ-ORTHO-01", name_en="Dr. Ramy", name_ar="د. رامي")]
    match = resolver.resolve_doctor(text, candidates=single)
    assert match.kind == "exact" and match.one is not None and match.one.id == "D-GIZ-ORTHO-01"
