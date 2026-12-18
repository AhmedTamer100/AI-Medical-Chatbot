"""Prompt files in `app/prompts/*.md`, filled with `$placeholders` (string.Template)."""

from functools import lru_cache
from pathlib import Path
from string import Template

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


@lru_cache
def _raw(name: str) -> Template:
    return Template((PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8"))


def load_prompt(name: str, **values: object) -> str:
    """Raises KeyError if a placeholder is missing, so a prompt never ships half-filled."""
    return _raw(name).substitute(**{k: str(v) for k, v in values.items()})
