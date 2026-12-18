"""Hospital entities (ARCHITECTURE.md §8.1). Pure data, no I/O."""

from typing import Literal

from pydantic import BaseModel, Field

Gender = Literal["male", "female"]


class Hospital(BaseModel):
    id: str
    name_en: str
    name_ar: str


class Branch(BaseModel):
    id: str
    name_en: str  # display name, e.g. "DMS Medical Group - Cairo Branch"
    name_ar: str
    city_en: str
    city_ar: str
    country_en: str
    country_ar: str
    address_en: str
    address_ar: str
    phone: str
    emergency_number: str
    working_hours_en: str
    working_hours_ar: str


class Specialty(BaseModel):
    id: str
    name_en: str
    name_ar: str
    aliases_en: list[str] = Field(default_factory=list)
    aliases_ar: list[str] = Field(default_factory=list)


class Doctor(BaseModel):
    id: str
    name_en: str
    name_ar: str
    gender: Gender
    title_en: str
    title_ar: str
    specialty_id: str
    branch_id: str
    years_experience: int
    languages: list[str]
    working_days: list[str]


class HospitalDataset(BaseModel):
    """The full contents of `data/hospital/hospital_group.json`."""

    hospital: Hospital
    branches: list[Branch]
    specialties: list[Specialty]
    branch_specialties: dict[str, list[str]]  # branch_id -> specialty_ids
    doctors: list[Doctor]
