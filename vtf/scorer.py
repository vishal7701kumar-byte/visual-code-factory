"""Response parsing, accuracy with Wilson 95% CI, failure-mode taxonomy, and ablation scoring."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .model_client import is_simulated

FAILURE_MODES = (
    "runner_up_near_miss",
    "rank_confusion",
    "wrong_category",
    "count_off_by_one",
    "numeric_small_error",
    "numeric_large_error",
    "format_failure",
)

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for proportion k / n."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def parse_number(text: str) -> float | None:
    """Parse numeric answers including currency, commas, percentages, or short wrappers."""
    if not text or not isinstance(text, str):
        return None
    cleaned = re.sub(r"[$€£]", "", text.strip())
    matches = _NUM_RE.findall(cleaned)
    if not matches:
        return None
    # If there is a single clear number in the reply (e.g. "$1,200", "45%", "The answer is 1,200.")
    if len(matches) == 1:
        try:
            return float(matches[0].replace(",", ""))
        except ValueError:
            return None
    # If text contains multiple distinct numbers, check if the final token is a plain number
    # (e.g., "between 100 and 200 -> 150"), else treat ambiguous multi-number text as unparseable
    last_line = cleaned.splitlines()[-1].strip()
    last_matches = _NUM_RE.findall(last_line)
    if len(last_matches) == 1:
        try:
            return float(last_matches[0].replace(",", ""))
        except ValueError:
            return None
    return None


def normalize_text(text: str) -> str:
    """Normalize labels/choices for case- and punctuation-insensitive matching."""
    t = text.strip().lower()
    t = t.strip(" \t\r\n.,:;!?'\"`()[]")
    t = re.sub(r"\s+", " ", t)
    return t


def parse_label(text: str, valid_labels: list[str]) -> str | None:
    """Match a predicted category label against the chart's valid labels."""
    if not text or not isinstance(text, str):
        return None
    norm_map = {normalize_text(lbl): lbl for lbl in valid_labels}
    norm_resp = normalize_text(text)
    if norm_resp in norm_map:
        return norm_map[norm_resp]

    # Word-boundary scan inside short wrapper phrases
    hits: list[str] = []
    for norm_lbl, orig_lbl in norm_map.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(norm_lbl)}(?![a-z0-9])", norm_resp):
            hits.append(orig_lbl)
    if len(hits) == 1:
        return hits[0]
    return None


def parse_choice(text: str, choices: list[str]) -> str | None:
    """Detect yes/no, increasing/decreasing, or generic choice answers."""
    if not text or not isinstance(text, str):
        return None
    norm_resp = normalize_text(text)
    norm_choices = {normalize_text(c): c for c in choices}
    if norm_resp in norm_choices:
        return norm_choices[norm_resp]

    hits: list[str] = []
    for norm_c, orig_c in norm_choices.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(norm_c)}(?![a-z0-9])", norm_resp):
            hits.append(orig_c)
    if len(hits) == 1:
        return hits[0]
    return None


def parse_response(text: str, task: dict[str, Any]) -> Any:
    """Parse raw model text according to task answer_type."""
    atype = task["answer_type"]
    if atype == "number":
        return parse_number(text)
    if atype == "label":
        return parse_label(text, task["data"]["labels"])
    if atype == "choice":
        return parse_choice(text, task["choices"])
    raise ValueError(f"Unsupported answer_type: {atype}")


def is_correct(parsed: Any, task: dict[str, Any]) -> bool:
    """Evaluate parsed prediction against task ground truth and tolerance."""
    if parsed is None:
        return False
    atype = task["answer_type"]
    expected = task["answer"]
    if atype == "number":
        tol = float(task.get("tolerance", 0.0))
        if task["question_type"] == "count_above_threshold":
            return abs(float(parsed) - float(expected)) <= 1e-6
        return abs(float(parsed) - float(expected)) <= tol + 1e-9
    if atype in ("label", "choice"):
        return normalize_text(str(parsed)) == normalize_text(str(expected))
    return False


def classify_failure(task: dict[str, Any], parsed: Any) -> str:
    """Categorize an incorrect prediction into the standard failure-mode taxonomy."""
    if parsed is None:
        return "format_failure"

    atype = task["answer_type"]
    qtype = task["question_type"]
    data = task["data"]

    if atype == "label":
        labels = data["labels"]
        values = data["values"]
        order_desc = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
        ranked_desc = [labels[i] for i in order_desc]
        ranked_asc = list(reversed(ranked_desc))

        if qtype == "max_category" and len(ranked_desc) >= 2 and parsed == ranked_desc[1]:
            return "runner_up_near_miss"
        if qtype == "min_category" and len(ranked_asc) >= 2 and parsed == ranked_asc[1]:
            return "runner_up_near_miss"
        if qtype == "second_max" and parsed in (
            ranked_desc[0],
            ranked_desc[2] if len(ranked_desc) > 2 else None,
        ):
            return "rank_confusion"
        if qtype in ("max_category", "min_category", "second_max") and parsed in (
            ranked_desc[0],
            ranked_asc[0],
            ranked_desc[2] if len(ranked_desc) > 2 else None,
        ):
            return "rank_confusion"
        return "wrong_category"

    if atype == "choice":
        return "rank_confusion"

    if atype == "number":
        expected = float(task["answer"])
        err = abs(float(parsed) - expected)
        if qtype == "count_above_threshold" and abs(err - 1.0) <= 1e-6:
            return "count_off_by_one"
        axis_max = float(data["axis_max"])
        tol = float(task.get("tolerance", 0.0))
        small_limit = max(3.0 * tol, 0.15 * axis_max)
        if err <= small_limit:
            return "numeric_small_error"
        return "numeric_large_error"

    return "format_failure"


def _group_stats(items: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        buckets.setdefault(str(item[key]), []).append(item)
    out: dict[str, dict[str, Any]] = {}
    for k_name in sorted(buckets.keys()):
        group = buckets[k_name]
        n = len(group)
        corr = sum(1 for r in group if r["correct"])
        acc = round(corr / n, 4) if n else 0.0
        lo, hi = wilson_ci(corr, n)
        out[k_name] = {
            "n": n,
            "correct": corr,
            "accuracy": acc,
            "ci_95": [lo, hi],
        }
    return out


def compute_ablation_effects(scored_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-visual-factor accuracy and delta vs baseline on ablation tasks."""
    abl_records = [r for r in scored_records if r.get("ablation_variant")]
    if not abl_records:
        return {}

    by_variant: dict[str, list[dict[str, Any]]] = {}
    for r in abl_records:
        by_variant.setdefault(r["ablation_variant"], []).append(r)

    base_records = by_variant.get("baseline", [])
    base_acc = (sum(1 for r in base_records if r["correct"]) / len(base_records)) if base_records else 0.0

    effects: dict[str, Any] = {}
    for variant, recs in sorted(by_variant.items()):
        n = len(recs)
        corr = sum(1 for r in recs if r["correct"])
        acc = round(corr / n, 4) if n else 0.0
        lo, hi = wilson_ci(corr, n)
        effects[variant] = {
            "n": n,
            "correct": corr,
            "accuracy": acc,
            "ci_95": [lo, hi],
            "delta_vs_baseline": round(acc - base_acc, 4),
        }
    return effects


def score_dataset(
    tasks: list[dict[str, Any]],
    raw_records: list[dict[str, Any]],
    model: str,
    dataset_name: str = "main",
) -> dict[str, Any]:
    """Score model predictions against ground-truth tasks and compute full diagnostics."""
    task_by_id = {t["id"]: t for t in tasks}
    scored: list[dict[str, Any]] = []
    fm_counts: Counter[str] = Counter({k: 0 for k in FAILURE_MODES})

    for rec in raw_records:
        tid = rec["id"]
        task = task_by_id.get(tid)
        if task is None:
            continue
        raw_resp = str(rec.get("raw_response", ""))
        parsed = parse_response(raw_resp, task)
        correct = is_correct(parsed, task)
        fm = None if correct else classify_failure(task, parsed)
        if fm is not None:
            fm_counts[fm] += 1

        err = None
        if task["answer_type"] == "number" and parsed is not None:
            err = round(abs(float(parsed) - float(task["answer"])), 4)

        entry = {
            "id": tid,
            "chart_type": task["chart_type"],
            "difficulty": task["difficulty"],
            "question_type": task["question_type"],
            "question": task["question"],
            "answer": task["answer"],
            "answer_type": task["answer_type"],
            "tolerance": task["tolerance"],
            "image": task["image"],
            "raw_response": raw_resp,
            "parsed": parsed,
            "correct": bool(correct),
            "error": err,
            "failure_mode": fm,
            "latency": rec.get("latency"),
        }
        if task.get("ablation_variant"):
            entry["ablation_variant"] = task["ablation_variant"]
            entry["ablation_group"] = task.get("ablation_group")
        scored.append(entry)

    n = len(scored)
    corr = sum(1 for r in scored if r["correct"])
    acc = round(corr / n, 4) if n else 0.0
    ci = wilson_ci(corr, n)
    n_fail = n - corr

    failure_summary = {
        mode: {
            "count": int(fm_counts[mode]),
            "pct_of_failures": round(100.0 * fm_counts[mode] / n_fail, 2) if n_fail else 0.0,
            "pct_of_total": round(100.0 * fm_counts[mode] / n, 2) if n else 0.0,
        }
        for mode in FAILURE_MODES
    }

    return {
        "model": model,
        "simulated": is_simulated(model),
        "dataset": dataset_name,
        "total": n,
        "correct": corr,
        "accuracy": acc,
        "ci_95": [ci[0], ci[1]],
        "by_chart_type": _group_stats(scored, "chart_type"),
        "by_difficulty": _group_stats(scored, "difficulty"),
        "by_question_type": _group_stats(scored, "question_type"),
        "failure_modes": failure_summary,
        "ablation_effects": compute_ablation_effects(scored),
        "records": scored,
    }
