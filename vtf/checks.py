"""Independent ground-truth recomputation and readability checks.

Intentionally does NOT import question_gen (or data_gen) so verification logic
remains independent of generation logic.
"""

from __future__ import annotations

import math
from typing import Any


def _ols_slope_and_r(values: list[int | float]) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return 0.0, 0.0
    mx = (n - 1) / 2.0
    my = sum(values) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    syy = sum((v - my) ** 2 for v in values)
    sxy = sum((i - mx) * (v - my) for i, v in enumerate(values))
    if sxx == 0:
        return 0.0, 0.0
    slope = sxy / sxx
    r = sxy / math.sqrt(sxx * syy) if syy > 0 else 0.0
    return slope, r


def recompute_answer(task: dict[str, Any], data_override: dict[str, Any] | None = None) -> Any:
    """Independently compute the ground-truth answer from task data and args."""
    data = data_override if data_override is not None else task["data"]
    labels: list[str] = data["labels"]
    values: list[int | float] = data["values"]
    if len(labels) != len(values) or not labels:
        raise ValueError("Task data must have matching non-empty labels and values.")

    val_by_label = dict(zip(labels, values))
    qtype = task["question_type"]
    args = task.get("args") or {}

    if qtype == "max_category":
        idx = max(range(len(values)), key=lambda i: values[i])
        return labels[idx]
    if qtype == "min_category":
        idx = min(range(len(values)), key=lambda i: values[i])
        return labels[idx]
    if qtype == "second_max":
        if len(values) < 2:
            raise ValueError("Need at least 2 items for second_max.")
        order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
        return labels[order[1]]
    if qtype == "value_at":
        return val_by_label[args["label"]]
    if qtype == "sum_of_two":
        return val_by_label[args["label_a"]] + val_by_label[args["label_b"]]
    if qtype == "difference":
        return val_by_label[args["label_a"]] - val_by_label[args["label_b"]]
    if qtype == "range_span":
        return max(values) - min(values)
    if qtype == "count_above_threshold":
        threshold = args["threshold"]
        return sum(1 for v in values if v > threshold)
    if qtype == "compare_yes_no":
        return "Yes" if val_by_label[args["label_a"]] > val_by_label[args["label_b"]] else "No"
    if qtype == "trend_direction":
        slope, _ = _ols_slope_and_r(values)
        return "increasing" if slope > 0 else "decreasing"

    raise ValueError(f"Unsupported question_type: {qtype}")


def _required_min_gap(chart_type: str, difficulty: str, axis_max: float) -> float:
    if chart_type == "pie":
        return {"easy": 6.0, "medium": 3.0, "hard": 2.0}[difficulty]
    if chart_type == "line":
        return {"easy": 0.10, "medium": 0.05, "hard": 0.03}[difficulty] * axis_max
    return {"easy": 0.20, "medium": 0.10, "hard": 0.06}[difficulty] * axis_max


def readability(task: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify chart readability and reject ambiguous or crowded cases."""
    reasons: list[str] = []
    data = task["data"]
    labels: list[str] = data.get("labels", [])
    values: list[int | float] = data.get("values", [])
    chart_type: str = task["chart_type"]
    difficulty: str = task["difficulty"]
    qtype: str = task["question_type"]
    args: dict[str, Any] = task.get("args") or {}
    axis_max: float = float(data.get("axis_max", 100))

    if len(labels) != len(values) or len(values) < 3:
        reasons.append("invalid_length")
        return False, reasons

    # 1. Duplicate labels (exact or case-insensitive)
    norm_labels = [lbl.strip().lower() for lbl in labels]
    if len(set(labels)) != len(labels) or len(set(norm_labels)) != len(norm_labels):
        reasons.append("duplicate_labels")

    if min(values) <= 0:
        reasons.append("non_positive_values")

    if chart_type == "pie" and abs(sum(values) - 100) > 1e-6:
        reasons.append("pie_sum_not_100")

    # 2. Close top-2, bottom-2, or top-3 values
    min_gap = _required_min_gap(chart_type, difficulty, axis_max)
    sv = sorted(values, reverse=True)
    eps = 1e-9
    if sv[0] - sv[1] < min_gap - eps:
        reasons.append("close_top_2")
    if len(sv) >= 3 and sv[1] - sv[2] < min_gap - eps:
        reasons.append("close_top_3")
    if sv[-2] - sv[-1] < min_gap - eps:
        reasons.append("close_bottom_2")

    # 3. Close compared values
    val_by_label = dict(zip(labels, values))
    if qtype in ("difference", "compare_yes_no"):
        la = args.get("label_a")
        lb = args.get("label_b")
        if la not in val_by_label or lb not in val_by_label or la == lb:
            reasons.append("invalid_compared_labels")
        else:
            diff = abs(val_by_label[la] - val_by_label[lb])
            if diff < min_gap - eps:
                reasons.append("close_compared_values")
            if qtype == "difference" and val_by_label[la] <= val_by_label[lb]:
                reasons.append("non_positive_difference")

    # 4. Threshold too near a value
    if qtype == "count_above_threshold":
        threshold = args.get("threshold")
        if threshold is None:
            reasons.append("missing_threshold")
        else:
            threshold_margin = 1.5 if chart_type == "pie" else max(1.0, 0.025 * axis_max)
            nearest = min(abs(v - threshold) for v in values)
            if nearest < threshold_margin - eps:
                reasons.append("threshold_too_near_value")

    # 5. Weak trend (line charts)
    if chart_type == "line":
        slope, r = _ols_slope_and_r(values)
        trend_span = abs(slope) * (len(values) - 1)
        endpoint_diff = values[-1] - values[0]
        if abs(r) < 0.70 or trend_span < 0.15 * axis_max or endpoint_diff * slope <= 0:
            reasons.append("weak_trend")

    return len(reasons) == 0, reasons
