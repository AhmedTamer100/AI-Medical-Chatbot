"""Fixed bilingual reply templates from `data/templates.yaml`."""

from functools import lru_cache
from pathlib import Path

import yaml

from app.services.language import Lang

TEMPLATES_PATH = Path(__file__).resolve().parents[2] / "data" / "templates.yaml"


@lru_cache
def _templates() -> dict[str, dict[str, str]]:
    return yaml.safe_load(TEMPLATES_PATH.read_text(encoding="utf-8"))


def render(key: str, lang: Lang, **values: object) -> str:
    """Fill a template; raises KeyError for an unknown key or a missing placeholder."""
    return " ".join(_templates()[key][lang].split()).format(**values)


def keys() -> set[str]:
    return set(_templates())
