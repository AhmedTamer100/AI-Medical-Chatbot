"""Convert a Pydantic model into a JSON schema that Groq strict mode accepts.

Strict-mode rules (Groq docs): every property listed in `required`, and every object has
`additionalProperties: false`. Optional fields become `null` unions. `$ref`s are inlined so the
schema is self-contained, and Pydantic-only keys (title, default) are dropped to save tokens.
"""

from copy import deepcopy
from typing import Any

from pydantic import BaseModel

_DROP_KEYS = {"title", "default", "description", "examples"}


def to_strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})
    return _convert(raw, defs, seen=())


def _convert(node: Any, defs: dict[str, Any], seen: tuple[str, ...]) -> Any:
    if isinstance(node, list):
        return [_convert(n, defs, seen) for n in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        name = node["$ref"].rsplit("/", 1)[-1]
        if name in seen:
            raise ValueError(f"Recursive schema not supported: {name}")
        return _convert(deepcopy(defs[name]), defs, (*seen, name))

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "properties":  # property names are data, never metadata: keep them all
            out[key] = {name: _convert(sub, defs, seen) for name, sub in value.items()}
        elif key not in _DROP_KEYS:
            out[key] = _convert(value, defs, seen)

    if "anyOf" in out:
        out = _merge_simple_any_of(out)

    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        out["type"] = "object"
        out["properties"] = props
        out["required"] = list(props)
        out["additionalProperties"] = False

    return out


def _merge_simple_any_of(node: dict[str, Any]) -> dict[str, Any]:
    """anyOf of plain scalar types (e.g. string | null) -> {"type": [...]} (+ enum union)."""
    options = node["anyOf"]
    simple = all(set(o) <= {"type", "enum"} and isinstance(o.get("type"), str) for o in options)
    if not simple:
        return node
    types: list[str] = []
    enum: list[Any] = []
    has_enum = any("enum" in o for o in options)
    for o in options:
        if o["type"] not in types:
            types.append(o["type"])
        if "enum" in o:
            enum.extend(o["enum"])
        elif o["type"] == "null":
            enum.append(None)
    merged = {k: v for k, v in node.items() if k != "anyOf"}
    merged["type"] = types[0] if len(types) == 1 else types
    if has_enum:
        merged["enum"] = enum
    return merged
