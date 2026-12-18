"""Load data/hospital/hospital_group.json into SQLite (DATABASE_URL).

Idempotent: drops and recreates the hospital tables; sessions and messages are kept.
Run: uv run python scripts/build_db.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.domain.hospital import HospitalDataset  # noqa: E402
from app.infrastructure.db.engine import init_db, make_engine  # noqa: E402
from app.infrastructure.db.repositories import load_hospital_dataset  # noqa: E402

DATASET = Path("data/hospital/hospital_group.json")


def main() -> int:
    settings = get_settings()
    dataset = HospitalDataset.model_validate_json(DATASET.read_text(encoding="utf-8"))
    engine = make_engine(settings.DATABASE_URL)
    init_db(engine)
    load_hospital_dataset(engine, dataset)
    print(
        f"Loaded into {settings.DATABASE_URL}: {len(dataset.branches)} branches, "
        f"{len(dataset.specialties)} specialties, {len(dataset.doctors)} doctors"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
