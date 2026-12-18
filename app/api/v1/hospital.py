"""GET /api/v1/hospital/*: the raw hospital data (read-only)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.core.dependencies import get_hospital_repo
from app.domain.hospital import Branch, Doctor, Hospital, Specialty
from app.infrastructure.db.base import HospitalReader

router = APIRouter(prefix="/hospital", tags=["hospital"])
Repo = Annotated[HospitalReader, Depends(get_hospital_repo)]


@router.get("", response_model=Hospital)
def hospital(repo: Repo) -> Hospital:
    """The hospital group's name in English and Arabic (the chat page shows it)."""
    return repo.get_hospital()


@router.get("/branches", response_model=list[Branch])
def branches(repo: Repo) -> list[Branch]:
    return repo.list_branches()


@router.get("/specialties", response_model=list[Specialty])
def specialties(repo: Repo, branch_id: Annotated[str | None, Query()] = None) -> list[Specialty]:
    return repo.list_specialties(branch_id)


@router.get("/doctors", response_model=list[Doctor])
def doctors(
    repo: Repo,
    branch_id: Annotated[str | None, Query()] = None,
    specialty_id: Annotated[str | None, Query()] = None,
) -> list[Doctor]:
    return repo.list_doctors(branch_id=branch_id, specialty_id=specialty_id)
