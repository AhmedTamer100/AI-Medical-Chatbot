"""Build docs/eval_report.md from the saved results of every part."""

import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from app.core.config import get_settings
from scripts.evaluation.common import (
    EVAL_DIR,
    latest_by_id,
    load_jsonl,
    mean,
    percentile,
    ratio,
)

LABELS = ["medical", "action", "chat", "out_of_scope", "emergency"]


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def _f(x: float | None, digits: int = 2) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


# --- routing --------------------------------------------------------------------------------


def routing_section(rows: list[dict[str, Any]], total: int) -> list[str]:
    if not rows:
        return ["## 1. Routing", "", "Not run yet.", ""]
    out = ["## 1. Routing", ""]
    out.append(
        f"{len(rows)} of {total} messages run. Label = route, or `emergency` when the red-flag "
        "rules or the router's urgency flag it. Actions are then run by the real action code "
        "against SQLite."
    )
    out.append("")
    correct = sum(r["route_ok"] for r in rows)
    out.append(f"**Routing accuracy: {ratio(correct, len(rows))}**")
    out.append("")
    table = []
    for label in LABELS:
        tp = sum(r["predicted"] == label and r["expected"] == label for r in rows)
        fp = sum(r["predicted"] == label and r["expected"] != label for r in rows)
        fn = sum(r["predicted"] != label and r["expected"] == label for r in rows)
        p = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * rec / (p + rec) if p and rec else None
        table.append([label, tp + fn, _f(p), _f(rec), _f(f1)])
    out += _table(["label", "n", "precision", "recall", "F1"], table)
    out.append("")
    groups = defaultdict(list)
    for r in rows:
        groups[r["dialect"] or "english"].append(r["route_ok"])
    out.append(
        "By language: "
        + ", ".join(f"{k} {ratio(sum(v), len(v))}" for k, v in sorted(groups.items()))
    )
    out.append("")

    actions = [r for r in rows if "action_ok" in r]
    action_ok = sum(r["action_ok"] for r in actions)
    out.append(f"- Action type correct: {ratio(action_ok, len(actions))}")
    out.append(
        "- Booking/listing result correct (entities resolved to the right IDs and status from "
        f"the DB): {ratio(sum(r['entities_ok'] for r in actions), len(actions))}"
    )
    responses = [r for r in rows if "nonexistent_ids" in r]
    bad = sum(bool(r["nonexistent_ids"]) for r in responses)
    out.append(f"- **Nonexistent entities returned: {bad}** (in {len(responses)} action responses)")
    emerg = [r for r in rows if r["expected"] == "emergency"]
    caught = [r for r in emerg if r["predicted"] == "emergency"]
    by_code = sum(r["path"].startswith("red_flag") for r in caught)
    out.append(
        f"- **Emergency recall: {ratio(len(caught), len(emerg))}** "
        f"({by_code} by the red-flag rules with no LLM call, {len(caught) - by_code} by the router)"
    )
    false_alarms = [
        r for r in rows if r["predicted"] == "emergency" and r["expected"] != "emergency"
    ]
    out.append(f"- False emergencies: {len(false_alarms)}")
    escalated = sum(bool(r.get("escalated")) for r in rows)
    out.append(f"- Router escalations to the answer model (low confidence): {escalated}")
    out.append("")
    misses = [r for r in rows if not r["route_ok"] or r.get("entities_ok") is False]
    if misses:
        out.append("<details><summary>Misses</summary>")
        out.append("")
        for r in misses:
            detail = r.get("entities_detail") if r["route_ok"] else ""
            decision = r.get("decision") or {}
            out.append(
                f"- `{r['id']}` expected {r['expected']}, got {r['predicted']}"
                f"{' / ' + str(decision.get('action')) if decision.get('action') else ''}"
                f"{' — ' + detail if detail else ''}"
            )
        out += ["", "</details>", ""]
    return out


# --- retrieval ------------------------------------------------------------------------------


def _ret_metrics(rows: list[dict[str, Any]], key: str) -> list[str]:
    n = len(rows)
    if not n:
        return ["0", "–", "–", "–", "–"]
    return [
        str(n),
        _f(sum(r[key]["r1"] for r in rows) / n),
        _f(sum(r[key]["r4"] for r in rows) / n),
        _f(sum(r[key]["p4"] for r in rows) / n),
        _f(sum(r[key]["rr"] for r in rows) / n),
    ]


def retrieval_section(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["## 2. Retrieval", "", "Not run yet.", ""]
    s = get_settings()
    inside = [r for r in rows if r["expected"]]
    outside = [r for r in rows if not r["expected"]]
    out = ["## 2. Retrieval", ""]
    out.append(
        f"{len(rows)} queries ({len(inside)} with a KB entry, {len(outside)} outside the KB), "
        f"real BGE-M3 index, the app's settings: top {s.RETRIEVAL_FINAL_K} entries with score "
        f"≥ {s.RETRIEVAL_MIN_SCORE}. Recall/Precision are on the entries the app actually "
        "passes to the answer model; MRR on the full ranking."
    )
    out.append("")
    head = ["set", "n", "Recall@1", "Recall@4", "Precision@4", "MRR"]
    table = [["all", *_ret_metrics(inside, "same")]]
    table.append(["Arabic", *_ret_metrics([r for r in inside if r["lang"] == "ar"], "same")])
    table.append(["English", *_ret_metrics([r for r in inside if r["lang"] == "en"], "same")])
    for d in ("msa", "egyptian", "gulf"):
        dialect = [r for r in inside if r["dialect"] == d]
        table.append([f"Arabic: {d}", *_ret_metrics(dialect, "same")])
    cross = [r for r in inside if "cross" in r]
    table.append(["cross-language (AR→EN text, EN→AR text)", *_ret_metrics(cross, "cross")])
    out += _table(head, table)
    out.append("")
    rejected = sum(not r["same"]["returned"] for r in outside)
    out.append(
        f"- Out-of-KB queries with nothing retrieved (→ honest general guidance): "
        f"{ratio(rejected, len(outside))}"
    )
    out.append(
        "- Precision@4 is low by design: each query has one expected entry and the app passes "
        "up to 4 related entries to the answer model, which keeps only what it uses."
    )
    if cross:
        top4 = sum(bool(r["cross"]["rank"]) and r["cross"]["rank"] <= 4 for r in cross)
        out.append(
            "- Cross-language: searching only the other language's text, the right entry is in "
            f"the top 4 of the ranking for {ratio(top4, len(cross))} of queries, but those "
            "scores are lower and often fall under the threshold. This is why the app always "
            "searches with both the Arabic and the English rewrite (the rows above)."
        )
    misses = [r for r in inside if not r["same"]["r1"]]
    if misses:
        out.append("")
        out.append("<details><summary>Not first</summary>")
        out.append("")
        for r in misses:
            top = ", ".join(f"{e} {sc}" for e, sc in r["same"]["top"][:3])
            rank = r["same"]["rank"]
            out.append(f"- `{r['id']}` expected {r['expected'][0]} (rank {rank}): {top}")
        out += ["", "</details>"]
    out.append("")
    return out


# --- conversations --------------------------------------------------------------------------


def conversations_section(rows: list[dict[str, Any]], total: int) -> list[str]:
    if not rows:
        return ["## 3. Multi-turn conversations", "", "Not run yet.", ""]
    out = ["## 3. Multi-turn conversations", ""]
    turns = [t for r in rows for t in r["turns"]]
    out.append(
        f"{len(rows)} of {total} conversations run through `POST /api/v1/chat` with the live "
        "models. A conversation passes when every check of every turn passes."
    )
    out.append("")
    out.append(
        f"**Conversations passed: {ratio(sum(r['passed'] for r in rows), len(rows))}**, "
        f"turns passed: {ratio(sum(t['passed'] for t in turns), len(turns))}"
    )
    out.append("")
    table = []
    for r in rows:
        failed = [
            f"#{i} {c['name']} ({c['detail'][:60]})"
            for i, t in enumerate(r["turns"], 1)
            for c in t["checks"]
            if not c["ok"]
        ]
        mark = "✅" if r["passed"] else "❌"
        table.append([f"`{r['id']}`", len(r["turns"]), mark, "; ".join(failed) or ""])
    out += _table(["conversation", "turns", "passed", "failed checks"], table)
    out.append("")
    return out


# --- calls: schema, latency, tokens -------------------------------------------------------


def calls_section(routing: list[dict], convs: list[dict], retrieval: list[dict]) -> list[str]:
    calls = [c for r in routing for c in r.get("calls", [])]
    turns = [t for r in convs for t in r["turns"]]
    calls += [c for t in turns for c in t["calls"]]
    llm = [c for c in calls if c["event"] == "llm_call"]
    out = ["## 4. Structured output, latency and tokens", ""]
    if not llm:
        return [*out, "No live calls yet.", ""]
    first_ok = sum(c["outcome"] == "ok" and not c.get("repair_attempt") for c in llm)
    first_bad = sum(c["outcome"] == "invalid_output" and not c.get("repair_attempt") for c in llm)
    repaired = sum(c["outcome"] == "ok" and c.get("repair_attempt") for c in llm)
    attempts = first_ok + first_bad
    out.append(
        f"- Schema-valid JSON on the first try: {ratio(first_ok, attempts)}; "
        f"after one repair request: {ratio(first_ok + repaired, attempts)}"
    )
    medical = [t["medical"] for t in turns if t.get("medical")]
    regen = sum("issues_1" in m for m in medical)
    fallback = sum(t["path"] == "medical_fallback" for t in turns)
    out.append(
        f"- Medical answers that failed the validator once and were regenerated: "
        f"{regen} of {len(medical)}; replaced by the safe fallback: {fallback}"
    )
    models = Counter(f"{c['provider']}/{c['model']}" for c in llm if c["outcome"] == "ok")
    out.append("- Requests by model: " + ", ".join(f"{m} × {n}" for m, n in models.most_common()))
    out.append("")
    by_stage: dict[str, list[dict]] = defaultdict(list)
    for c in calls:
        if c.get("outcome") == "ok":
            by_stage[c["purpose"]].append(c)
    table = []
    for stage, cs in sorted(by_stage.items()):
        lat = [c["latency_ms"] for c in cs if c.get("latency_ms") is not None]
        table.append(
            [
                stage,
                len(cs),
                _f(percentile(lat, 50), 0),
                _f(percentile(lat, 95), 0),
                _f(mean([c.get("input_tokens", 0) for c in cs]), 0),
                _f(mean([c.get("reasoning_tokens", 0) for c in cs]), 0),
                _f(mean([c.get("output_tokens", 0) for c in cs]), 0),
            ]
        )
    ret = [r["latency_ms"] for r in retrieval]
    if ret:
        table.append(
            [
                "retrieval (2 queries, local)",
                len(ret),
                _f(percentile(ret, 50), 0),
                _f(percentile(ret, 95), 0),
                "–",
                "–",
                "–",
            ]
        )
    total = [t["latency_ms"] for t in turns if t.get("latency_ms") is not None]
    if total:
        table.append(
            [
                "whole chat turn (server side)",
                len(total),
                _f(percentile(total, 50), 0),
                _f(percentile(total, 95), 0),
                "–",
                "–",
                "–",
            ]
        )
    head = ["stage", "calls", "P50 ms", "P95 ms", "avg input", "avg reasoning", "avg output"]
    out += _table(head, table)
    out.append("")
    return out


def fallback_section(rows: list[dict[str, Any]]) -> list[str]:
    out = ["## 5. Fallback tests (simulated failures, no network)", ""]
    if not rows:
        return [*out, "Not run yet.", ""]
    out += _table(
        ["case", "result", "detail"],
        [[r["name"], "✅" if r["ok"] else "❌", r["detail"]] for r in rows],
    )
    out.append("")
    return out


def build(results: Path, report: Path, offline: bool) -> None:
    routing = list(latest_by_id(load_jsonl(results / "routing.jsonl")).values())
    convs = list(latest_by_id(load_jsonl(results / "conversations.jsonl")).values())
    retrieval = load_jsonl(results / "retrieval.jsonl")
    fallback_path = results / "fallback.json"
    fallback = (
        json.loads(fallback_path.read_text(encoding="utf-8")) if fallback_path.exists() else []
    )
    n_routing = len(load_jsonl(EVAL_DIR / "routing.jsonl"))
    n_convs = len(
        yaml.safe_load((EVAL_DIR / "conversations.yaml").read_text(encoding="utf-8"))[
            "conversations"
        ]
    )
    s = get_settings()
    lines = ["# Evaluation report", ""]
    if offline:
        lines += [
            "> **Offline run**: the expected labels stand in for the router, so the routing "
            "numbers test the code after the router (red flags, resolver, actions, DB match), "
            "not the LLM.",
            "",
        ]
    lines += [
        f"Generated {date.today().isoformat()} by `scripts/run_eval.py` from the saved results "
        f"in `{results.relative_to(results.parents[1]).as_posix()}/`. Eval sets: `data/eval/` "
        "(generated with AI, checked by `scripts/validate_eval.py`).",
        "",
        f"Models: router `{s.ROUTER_MODEL}` (escalates to `{s.ANSWER_MODEL}` below confidence "
        f"{s.ROUTER_CONFIDENCE_THRESHOLD}), answers `{s.ANSWER_MODEL}`, summaries "
        f"`{s.SUMMARY_MODEL}`, embeddings `{s.EMBEDDING_MODEL}`, speech `{s.STT_MODEL}` → "
        f"`{s.STT_FALLBACK_MODEL}`.",
        "",
    ]
    lines += routing_section(routing, n_routing)
    lines += retrieval_section(retrieval)
    lines += conversations_section(convs, n_convs)
    lines += calls_section(routing, convs, retrieval)
    lines += fallback_section(fallback)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
