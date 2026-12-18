"""Build the synthetic DMS hospital dataset -> data/hospital/hospital_group.json.

Deterministic (random.seed(42)); reads names from data/hospital/name_pool.json. No LLM calls.
Run: uv run python scripts/generate_hospital_data.py
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.domain.hospital import (  # noqa: E402
    Branch,
    Doctor,
    Hospital,
    HospitalDataset,
    Specialty,
)

SEED = 42
TARGET_DOCTORS = 60
POOL = Path("data/hospital/name_pool.json")
OUT = Path("data/hospital/hospital_group.json")

HOSPITAL = Hospital(id="DMS", name_en="DMS Medical Group", name_ar="مجموعة دي ام اس")

# Emergency numbers (ambulance): Egypt 123, Saudi Arabia 997, UAE 998.
# Double-check these against official sources before any real-world use.
COUNTRIES = {
    "EG": {
        "en": "Egypt",
        "ar": "مصر",
        "emergency": "123",
        "hours_en": "Saturday to Thursday, 9:00 AM - 10:00 PM",
        "hours_ar": "من السبت إلى الخميس، 9:00 صباحًا - 10:00 مساءً",
        "days": ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"],
        "languages": ["Arabic", "English"],
        "extra_languages": ["French", "German"],
    },
    "SA": {
        "en": "Saudi Arabia",
        "ar": "المملكة العربية السعودية",
        "emergency": "997",
        "hours_en": "Sunday to Thursday, 8:00 AM - 10:00 PM; Saturday, 9:00 AM - 5:00 PM",
        "hours_ar": "من الأحد إلى الخميس، 8:00 صباحًا - 10:00 مساءً؛ السبت، 9:00 صباحًا - 5:00 مساءً",
        "days": ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"],
        "languages": ["Arabic", "English"],
        "extra_languages": ["Urdu", "French"],
    },
    "AE": {
        "en": "United Arab Emirates",
        "ar": "الإمارات العربية المتحدة",
        "emergency": "998",
        "hours_en": "Monday to Saturday, 8:00 AM - 9:00 PM",
        "hours_ar": "من الاثنين إلى السبت، 8:00 صباحًا - 9:00 مساءً",
        "days": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"],
        "languages": ["Arabic", "English"],
        "extra_languages": ["Hindi", "French"],
    },
}

# id, city_en, city_ar, country, address_en, address_ar, phone (all synthetic)
BRANCHES = [
    ("CAI", "Cairo", "القاهرة", "EG",
     "24 Abbas El-Akkad Street, Nasr City, Cairo",
     "24 شارع عباس العقاد، مدينة نصر، القاهرة", "+20 2 2345 6789"),
    ("ALX", "Alexandria", "الإسكندرية", "EG",
     "112 El-Horreya Road, Sidi Gaber, Alexandria",
     "112 طريق الحرية، سيدي جابر، الإسكندرية", "+20 3 425 6789"),
    ("GIZ", "Giza", "الجيزة", "EG",
     "45 Gameat El-Dewal El-Arabeya Street, Mohandessin, Giza",
     "45 شارع جامعة الدول العربية، المهندسين، الجيزة", "+20 2 3761 2345"),
    ("RUH", "Riyadh", "الرياض", "SA",
     "King Fahd Road, Al Olaya District, Riyadh",
     "طريق الملك فهد، حي العليا، الرياض", "+966 11 456 7890"),
    ("JED", "Jeddah", "جدة", "SA",
     "Prince Sultan Street, Al Rawdah District, Jeddah",
     "شارع الأمير سلطان، حي الروضة، جدة", "+966 12 654 3210"),
    ("DXB", "Dubai", "دبي", "AE",
     "Al Wasl Road, Jumeirah, Dubai",
     "شارع الوصل، جميرا، دبي", "+971 4 345 6789"),
]  # fmt: skip

SPECIALTIES = [
    Specialty(
        id="IM", name_en="Internal Medicine", name_ar="الباطنة",
        aliases_en=["internal medicine", "internist", "general medicine", "general physician",
                    "family doctor", "gp"],
        aliases_ar=["باطنة", "باطنية", "الطب الباطني", "طب باطني", "طبيب عام", "ممارس عام"],
    ),
    Specialty(
        id="CARD", name_en="Cardiology", name_ar="أمراض القلب",
        aliases_en=["cardiology", "cardiologist", "heart doctor", "heart", "cardiac"],
        aliases_ar=["قلب", "القلب", "أمراض القلب", "باطنة قلب", "طبيب قلب", "قلب وأوعية دموية"],
    ),
    Specialty(
        id="NEURO", name_en="Neurology", name_ar="الأمراض العصبية",
        aliases_en=["neurology", "neurologist", "brain and nerves", "nerves", "nerve doctor"],
        aliases_ar=["أعصاب", "مخ وأعصاب", "المخ والأعصاب", "الأمراض العصبية", "طبيب أعصاب"],
    ),
    Specialty(
        id="ORTHO", name_en="Orthopedics", name_ar="جراحة العظام",
        aliases_en=["orthopedics", "orthopaedics", "orthopedic", "orthopedist", "bones",
                    "bone doctor", "joints"],
        aliases_ar=["عظام", "العظام", "جراحة العظام", "طبيب عظام", "مفاصل"],
    ),
    Specialty(
        id="DERM", name_en="Dermatology", name_ar="الأمراض الجلدية",
        aliases_en=["dermatology", "dermatologist", "skin doctor", "skin"],
        aliases_ar=["جلدية", "الجلدية", "جلد", "أمراض جلدية", "طبيب جلدية", "جلدية وتجميل"],
    ),
    Specialty(
        id="PED", name_en="Pediatrics", name_ar="طب الأطفال",
        aliases_en=["pediatrics", "paediatrics", "pediatrician", "children's doctor",
                    "kids doctor", "child doctor"],
        aliases_ar=["أطفال", "الأطفال", "طب الأطفال", "طبيب أطفال", "دكتور أطفال"],
    ),
    Specialty(
        id="ENT", name_en="Ear, Nose & Throat", name_ar="الأنف والأذن والحنجرة",
        aliases_en=["ent", "ear nose and throat", "otolaryngology", "otolaryngologist",
                    "ear doctor", "throat doctor"],
        aliases_ar=["أنف وأذن", "أنف وأذن وحنجرة", "الأنف والأذن والحنجرة", "انف واذن",
                    "طبيب أنف وأذن"],
    ),
    Specialty(
        id="OPH", name_en="Ophthalmology", name_ar="طب العيون",
        aliases_en=["ophthalmology", "ophthalmologist", "eye doctor", "eyes"],
        aliases_ar=["عيون", "العيون", "رمد", "طب العيون", "طبيب عيون"],
    ),
    Specialty(
        id="GI", name_en="Gastroenterology", name_ar="الجهاز الهضمي",
        aliases_en=["gastroenterology", "gastroenterologist", "gi", "stomach doctor",
                    "digestive system"],
        aliases_ar=["جهاز هضمي", "الجهاز الهضمي", "باطنة وجهاز هضمي", "معدة", "طبيب جهاز هضمي",
                    "كبد وجهاز هضمي"],
    ),
    Specialty(
        id="PULM", name_en="Pulmonology", name_ar="الأمراض الصدرية",
        aliases_en=["pulmonology", "pulmonologist", "chest doctor", "lung doctor", "lungs",
                    "respiratory"],
        aliases_ar=["صدر", "صدرية", "الأمراض الصدرية", "أمراض صدرية", "طبيب صدر", "رئة"],
    ),
    Specialty(
        id="OBGYN", name_en="Obstetrics & Gynecology", name_ar="النساء والتوليد",
        aliases_en=["obstetrics and gynecology", "obgyn", "ob-gyn", "gynecology", "gynecologist",
                    "obstetrician", "women's health"],
        aliases_ar=["نساء وتوليد", "النساء والتوليد", "نسائية", "طبيبة نساء", "أمراض النساء"],
    ),
    Specialty(
        id="URO", name_en="Urology", name_ar="المسالك البولية",
        aliases_en=["urology", "urologist", "urinary tract", "kidney and bladder"],
        aliases_ar=["مسالك", "مسالك بولية", "المسالك البولية", "طبيب مسالك"],
    ),
    Specialty(
        id="ENDO", name_en="Endocrinology", name_ar="الغدد الصماء",
        aliases_en=["endocrinology", "endocrinologist", "diabetes doctor", "hormones",
                    "thyroid doctor"],
        aliases_ar=["غدد", "غدد صماء", "الغدد الصماء", "سكر وغدد", "طبيب غدد", "السكري"],
    ),
    Specialty(
        id="PSY", name_en="Psychiatry", name_ar="الطب النفسي",
        aliases_en=["psychiatry", "psychiatrist", "mental health", "psychological"],
        aliases_ar=["نفسية", "طب نفسي", "الطب النفسي", "طبيب نفسي", "الصحة النفسية"],
    ),
]  # fmt: skip

ALL_IDS = [s.id for s in SPECIALTIES]
BRANCH_SPECIALTIES = {
    "CAI": ALL_IDS,
    "ALX": ["CARD", "NEURO", "ORTHO", "DERM"],
    "GIZ": ["IM", "PED", "ENT", "OPH", "GI", "DERM", "OBGYN", "ORTHO"],
    "RUH": ["IM", "CARD", "NEURO", "ORTHO", "ENDO", "PULM", "URO", "PSY", "PED"],
    "JED": ["IM", "CARD", "PED", "OBGYN", "DERM", "ENT", "GI", "OPH"],
    "DXB": ["IM", "CARD", "DERM", "ORTHO", "OBGYN", "PSY", "ENDO", "NEURO"],
}

# (branch, specialty) -> fixed doctors: (name_en, name_ar, gender, years_experience)
FIXED_DOCTORS = {
    ("CAI", "NEURO"): [
        ("Sarah Hassan", "سارة حسن", "female", 16),
        ("Omar Fathy", "عمر فتحي", "male", 11),
    ],
    ("RUH", "CARD"): [
        ("Khalid Al-Mansouri", "خالد المنصوري", "male", 21),
        ("Layla Nasser", "ليلى ناصر", "female", 13),
    ],
    ("CAI", "DERM"): [
        ("Sarah Mahmoud", "سارة محمود", "female", 9),
    ],
}
# Pool names sharing a first or family name with a fixed doctor would blur the resolver tests.
_FIXED = [d for docs in FIXED_DOCTORS.values() for d in docs]
RESERVED_FIRST = {n.split()[0].lower() for n, *_ in _FIXED} | {"sara", "khaled", "laila"}
RESERVED_FAMILY = {n.split(maxsplit=1)[1].lower() for n, *_ in _FIXED}


def _branch(spec: tuple[str, str, str, str, str, str, str]) -> Branch:
    bid, city_en, city_ar, cc, addr_en, addr_ar, phone = spec
    c = COUNTRIES[cc]
    return Branch(
        id=bid,
        name_en=f"{HOSPITAL.name_en} - {city_en} Branch",
        name_ar=f"{HOSPITAL.name_ar} - فرع {city_ar}",
        city_en=city_en,
        city_ar=city_ar,
        country_en=c["en"],
        country_ar=c["ar"],
        address_en=addr_en,
        address_ar=addr_ar,
        phone=phone,
        emergency_number=c["emergency"],
        working_hours_en=c["hours_en"],
        working_hours_ar=c["hours_ar"],
    )


BRANCH_COUNTRY = {b[0]: b[3] for b in BRANCHES}


def _country_of(branch_id: str) -> str:
    return BRANCH_COUNTRY[branch_id]


def _load_pool() -> dict[str, list[dict[str, str]]]:
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    clean: dict[str, list[dict[str, str]]] = {}
    for region, names in pool.items():
        if region.startswith("_"):
            continue
        clean[region] = [
            n
            for n in names
            if n["name_en"].split()[0].lower() not in RESERVED_FIRST
            and n["name_en"].split(maxsplit=1)[1].lower() not in RESERVED_FAMILY
        ]
    return clean


def _make_doctor(
    rng: random.Random,
    doc_id: str,
    branch_id: str,
    specialty_id: str,
    name_en: str,
    name_ar: str,
    gender: str,
    years: int,
) -> Doctor:
    c = COUNTRIES[_country_of(branch_id)]
    senior = years >= 15
    female = gender == "female"
    title_ar = (
        ("استشارية" if female else "استشاري") if senior else ("أخصائية" if female else "أخصائي")
    )
    days = sorted(rng.sample(c["days"], rng.randint(3, 5)), key=c["days"].index)
    languages = list(c["languages"])
    if rng.random() < 0.3:
        languages.append(rng.choice(c["extra_languages"]))
    return Doctor(
        id=doc_id,
        name_en=f"Dr. {name_en}",
        name_ar=f"د. {name_ar}",
        gender=gender,  # type: ignore[arg-type]
        title_en="Consultant" if senior else "Specialist",
        title_ar=title_ar,
        specialty_id=specialty_id,
        branch_id=branch_id,
        years_experience=years,
        languages=languages,
        working_days=days,
    )


def build() -> HospitalDataset:
    rng = random.Random(SEED)
    pool = _load_pool()
    for names in pool.values():
        rng.shuffle(names)

    pairs = [(b, s) for b, specs in BRANCH_SPECIALTIES.items() for s in specs]
    counts = {p: len(FIXED_DOCTORS.get(p, [])) or 1 for p in pairs}
    open_pairs = [p for p in pairs if p not in FIXED_DOCTORS]
    extra = TARGET_DOCTORS - sum(counts.values())
    for p in rng.sample(open_pairs, max(extra, 0)):
        counts[p] = 2

    doctors: list[Doctor] = []
    for branch_id, specialty_id in pairs:
        fixed = FIXED_DOCTORS.get((branch_id, specialty_id))
        region = "egypt" if _country_of(branch_id) == "EG" else "gulf"
        for i in range(counts[(branch_id, specialty_id)]):
            doc_id = f"D-{branch_id}-{specialty_id}-{i + 1:02d}"
            if fixed:
                name_en, name_ar, gender, years = fixed[i]
            else:
                if not pool[region]:
                    raise SystemExit(f"Name pool for {region} ran out; regenerate a larger pool.")
                n = pool[region].pop()
                name_en, name_ar, gender = n["name_en"], n["name_ar"], n["gender"]
                years = rng.randint(5, 25)
            doctors.append(
                _make_doctor(rng, doc_id, branch_id, specialty_id, name_en, name_ar, gender, years)
            )

    return HospitalDataset(
        hospital=HOSPITAL,
        branches=[_branch(b) for b in BRANCHES],
        specialties=SPECIALTIES,
        branch_specialties=BRANCH_SPECIALTIES,
        doctors=doctors,
    )


def main() -> int:
    dataset = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(dataset.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {OUT}: {len(dataset.branches)} branches, {len(dataset.specialties)} specialties, "
        f"{sum(map(len, dataset.branch_specialties.values()))} branch-specialty pairs, "
        f"{len(dataset.doctors)} doctors"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
