"""Question generation with 3 paraphrased templates per (chart_type, question_type)."""

from __future__ import annotations

import math
import random
from typing import Any

from .data_gen import DIFFICULTY_SPECS, get_difficulty_attributes

QUESTION_TYPES = (
    "max_category",
    "min_category",
    "second_max",
    "value_at",
    "sum_of_two",
    "difference",
    "range_span",
    "count_above_threshold",
    "compare_yes_no",
    "trend_direction",
)

COMMON_QUESTION_TYPES = tuple(q for q in QUESTION_TYPES if q != "trend_direction")

TEMPLATES: dict[tuple[str, str], tuple[str, ...]] = {
    # bar
    ("bar", "max_category"): (
        "Which category has the tallest bar in the chart?",
        "Which item shows the highest {metric}?",
        "Which category has the maximum value in this bar chart?",
    ),
    ("bar", "min_category"): (
        "Which category has the shortest bar in the chart?",
        "Which item shows the lowest {metric}?",
        "Which category has the minimum value in this bar chart?",
    ),
    ("bar", "second_max"): (
        "Which category has the second highest bar?",
        "Which item ranks second in {metric}?",
        "Which category has the second largest value in this bar chart?",
    ),
    ("bar", "value_at"): (
        "What is the value for {label}?",
        "How much {metric} does {label} have?",
        "What number is shown on the bar for {label}?",
    ),
    ("bar", "sum_of_two"): (
        "What is the sum of {label_a} and {label_b}?",
        "What is the combined value of {label_a} and {label_b}?",
        "If you add {label_a} and {label_b} together, what total do you get?",
    ),
    ("bar", "difference"): (
        "By how much does {label_a} exceed {label_b}?",
        "What is the difference between {label_a} and {label_b}?",
        "How much higher is the bar for {label_a} than {label_b}?",
    ),
    ("bar", "range_span"): (
        "What is the range between the highest and lowest bars?",
        "What is the difference between the maximum and minimum values in this bar chart?",
        "By how much does the tallest bar exceed the shortest bar?",
    ),
    ("bar", "count_above_threshold"): (
        "How many bars have a value greater than {threshold}?",
        "How many categories exceed {threshold}?",
        "Count the number of items above {threshold}.",
    ),
    ("bar", "compare_yes_no"): (
        "Is {label_a} greater than {label_b}?",
        "Does the bar for {label_a} exceed {label_b}?",
        "Is the value of {label_a} higher than {label_b}?",
    ),
    # hbar
    ("hbar", "max_category"): (
        "Which category has the longest horizontal bar?",
        "Which item records the highest {metric}?",
        "Which category has the maximum value in this horizontal bar chart?",
    ),
    ("hbar", "min_category"): (
        "Which category has the shortest horizontal bar?",
        "Which item records the lowest {metric}?",
        "Which category has the minimum value in this horizontal bar chart?",
    ),
    ("hbar", "second_max"): (
        "Which category has the second longest horizontal bar?",
        "Which item has the second highest {metric}?",
        "Which category holds the second largest value?",
    ),
    ("hbar", "value_at"): (
        "What is the value shown for {label}?",
        "What is the {metric} for {label}?",
        "How large is the bar for {label}?",
    ),
    ("hbar", "sum_of_two"): (
        "What is the sum of {label_a} and {label_b}?",
        "What is the total of {label_a} plus {label_b}?",
        "What value do {label_a} and {label_b} add up to?",
    ),
    ("hbar", "difference"): (
        "By how much does {label_a} exceed {label_b}?",
        "What is the difference between {label_a} and {label_b}?",
        "How much longer is the value for {label_a} than {label_b}?",
    ),
    ("hbar", "range_span"): (
        "What is the range from the shortest to the longest bar?",
        "What is the difference between the highest and lowest values?",
        "By how much does the largest category exceed the smallest category?",
    ),
    ("hbar", "count_above_threshold"): (
        "How many categories have values above {threshold}?",
        "How many horizontal bars exceed {threshold}?",
        "Count how many items are greater than {threshold}.",
    ),
    ("hbar", "compare_yes_no"): (
        "Is {label_a} greater than {label_b}?",
        "Does {label_a} have a higher value than {label_b}?",
        "Is the horizontal bar for {label_a} longer than {label_b}?",
    ),
    # line
    ("line", "max_category"): (
        "Which {time_unit} has the peak value on the line chart?",
        "In which {time_unit} does {metric} reach its maximum?",
        "Which {time_unit} shows the highest point?",
    ),
    ("line", "min_category"): (
        "Which {time_unit} has the lowest value on the line chart?",
        "In which {time_unit} does {metric} hit its minimum?",
        "Which {time_unit} shows the lowest point?",
    ),
    ("line", "second_max"): (
        "Which {time_unit} has the second highest value?",
        "In which {time_unit} is {metric} second highest?",
        "Which {time_unit} marks the second largest peak?",
    ),
    ("line", "value_at"): (
        "What is the value at {label}?",
        "What {metric} is plotted for {label}?",
        "What number does the line reach in {label}?",
    ),
    ("line", "sum_of_two"): (
        "What is the sum of the values at {label_a} and {label_b}?",
        "What is the combined total for {label_a} and {label_b}?",
        "Add the values in {label_a} and {label_b}: what is the sum?",
    ),
    ("line", "difference"): (
        "By how much does {label_a} exceed {label_b}?",
        "What is the difference between {label_a} and {label_b}?",
        "How much higher is the value in {label_a} than in {label_b}?",
    ),
    ("line", "range_span"): (
        "What is the range between the peak and lowest point?",
        "What is the difference between the maximum and minimum values on the line?",
        "By how much does the highest point exceed the lowest point?",
    ),
    ("line", "count_above_threshold"): (
        "How many points on the line are greater than {threshold}?",
        "For how many {time_unit_plural} does the value exceed {threshold}?",
        "Count the plotted points above {threshold}.",
    ),
    ("line", "compare_yes_no"): (
        "Is the value in {label_a} greater than in {label_b}?",
        "Does {label_a} exceed {label_b} on the chart?",
        "Is {label_a} higher than {label_b}?",
    ),
    ("line", "trend_direction"): (
        "What is the overall trend across the series?",
        "Overall, is the series increasing or decreasing?",
        "Which direction best describes the general trend over time?",
    ),
    # pie
    ("pie", "max_category"): (
        "Which category has the largest slice of the pie?",
        "Which item accounts for the highest percentage share?",
        "Which slice represents the maximum share?",
    ),
    ("pie", "min_category"): (
        "Which category has the smallest slice of the pie?",
        "Which item accounts for the lowest percentage share?",
        "Which slice represents the minimum share?",
    ),
    ("pie", "second_max"): (
        "Which category has the second largest slice?",
        "Which item holds the second highest percentage share?",
        "Which slice ranks second in size?",
    ),
    ("pie", "value_at"): (
        "What percentage is shown for {label}?",
        "What share (in percent) does {label} represent?",
        "How many percentage points does the {label} slice have?",
    ),
    ("pie", "sum_of_two"): (
        "What is the combined percentage of {label_a} and {label_b}?",
        "What is the sum of the shares for {label_a} and {label_b}?",
        "Together, what percentage do {label_a} and {label_b} account for?",
    ),
    ("pie", "difference"): (
        "By how many percentage points does {label_a} exceed {label_b}?",
        "What is the percentage-point difference between {label_a} and {label_b}?",
        "How much larger is the {label_a} slice than the {label_b} slice?",
    ),
    ("pie", "range_span"): (
        "What is the range (in percentage points) between the largest and smallest slices?",
        "What is the difference between the largest and smallest slice percentages?",
        "By how many percentage points does the largest slice exceed the smallest slice?",
    ),
    ("pie", "count_above_threshold"): (
        "How many slices are greater than {threshold}%?",
        "How many categories have a share above {threshold}%?",
        "Count the pie slices larger than {threshold}%.",
    ),
    ("pie", "compare_yes_no"): (
        "Is the slice for {label_a} larger than {label_b}?",
        "Does {label_a} have a greater percentage share than {label_b}?",
        "Is {label_a} greater than {label_b}?",
    ),
}


def available_question_types(chart_type: str) -> tuple[str, ...]:
    """Return supported question types for a chart type."""
    return QUESTION_TYPES if chart_type == "line" else COMMON_QUESTION_TYPES


def _ols_slope(values: list[int | float]) -> float:
    n = len(values)
    mx = (n - 1) / 2.0
    my = sum(values) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    sxy = sum((i - mx) * (v - my) for i, v in enumerate(values))
    return sxy / sxx if sxx > 0 else 0.0


def _pick_threshold(values: list[int], axis_max: int) -> int:
    """Pick an integer threshold inside the largest gap between sorted values."""
    sv = sorted(values)
    best_idx = max(range(len(sv) - 1), key=lambda i: sv[i + 1] - sv[i])
    lo, hi = sv[best_idx], sv[best_idx + 1]
    mid = (lo + hi) / 2.0
    # Prefer clean multiples of 5 or 10 near the midpoint when strictly inside middle band
    margin = max(1.0, (hi - lo) * 0.22)
    candidates: list[int] = []
    for step in (10, 5, 1):
        c_down = int(math.floor(mid / step) * step)
        c_up = int(math.ceil(mid / step) * step)
        for c in (c_down, c_up):
            if lo + margin <= c <= hi - margin and lo < c < hi:
                candidates.append(c)
        if candidates:
            break
    if candidates:
        return min(candidates, key=lambda c: abs(c - mid))
    t = int(round(mid))
    if t <= lo:
        t = lo + 1
    if t >= hi:
        t = hi - 1
    return t


def _pick_separated_pair(
    labels: list[str],
    values: list[int],
    min_gap: float,
    rng: random.Random,
) -> tuple[str, str]:
    """Pick two distinct labels whose values differ by at least min_gap."""
    n = len(labels)
    pairs = [
        (i, j)
        for i in range(n)
        for j in range(n)
        if i != j and abs(values[i] - values[j]) >= min_gap
    ]
    if not pairs:
        # Fall back to widest-separated pair
        i_max = max(range(n), key=lambda k: values[k])
        i_min = min(range(n), key=lambda k: values[k])
        return labels[i_max], labels[i_min]
    i, j = rng.choice(pairs)
    return labels[i], labels[j]


def generate_question(
    data: dict[str, Any],
    chart_type: str,
    difficulty: str,
    question_type: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Build question prompt, ground-truth answer, tolerance, and args."""
    if question_type not in available_question_types(chart_type):
        raise ValueError(f"Question type {question_type} invalid for {chart_type}")

    labels: list[str] = data["labels"]
    values: list[int] = data["values"]
    axis_max: int = data["axis_max"]
    diff_attrs = get_difficulty_attributes(chart_type, difficulty, len(labels), axis_max)
    min_gap = diff_attrs["min_gap_value"]
    tolerance = diff_attrs["tolerance"]

    time_unit = "month" if data.get("x_label") == "Month" else "year"
    time_unit_plural = "months" if time_unit == "month" else "years"
    template = rng.choice(TEMPLATES[(chart_type, question_type)])

    args: dict[str, Any] = {}
    choices: list[str] | None = None

    order_desc = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    order_asc = list(reversed(order_desc))

    if question_type == "max_category":
        answer: Any = labels[order_desc[0]]
        answer_type = "label"
    elif question_type == "min_category":
        answer = labels[order_asc[0]]
        answer_type = "label"
    elif question_type == "second_max":
        answer = labels[order_desc[1]]
        answer_type = "label"
    elif question_type == "value_at":
        idx = rng.randrange(len(labels))
        lbl = labels[idx]
        args = {"label": lbl}
        answer = values[idx]
        answer_type = "number"
    elif question_type == "sum_of_two":
        i, j = rng.sample(range(len(labels)), 2)
        args = {"label_a": labels[i], "label_b": labels[j]}
        answer = values[i] + values[j]
        answer_type = "number"
    elif question_type == "difference":
        a, b = _pick_separated_pair(labels, values, min_gap, rng)
        va = values[labels.index(a)]
        vb = values[labels.index(b)]
        if vb > va:
            a, b = b, a
            va, vb = vb, va
        args = {"label_a": a, "label_b": b}
        answer = va - vb
        answer_type = "number"
    elif question_type == "range_span":
        answer = max(values) - min(values)
        answer_type = "number"
    elif question_type == "count_above_threshold":
        threshold = _pick_threshold(values, axis_max)
        args = {"threshold": threshold}
        answer = sum(1 for v in values if v > threshold)
        answer_type = "number"
    elif question_type == "compare_yes_no":
        a, b = _pick_separated_pair(labels, values, min_gap, rng)
        va = values[labels.index(a)]
        vb = values[labels.index(b)]
        want_yes = rng.choice([True, False])
        if want_yes and va < vb:
            a, b = b, a
            va, vb = vb, va
        elif (not want_yes) and va > vb:
            a, b = b, a
            va, vb = vb, va
        args = {"label_a": a, "label_b": b}
        choices = ["Yes", "No"]
        answer = "Yes" if va > vb else "No"
        answer_type = "choice"
    elif question_type == "trend_direction":
        slope = _ols_slope(values)
        choices = ["increasing", "decreasing"]
        answer = "increasing" if slope > 0 else "decreasing"
        answer_type = "choice"
    else:
        raise ValueError(f"Unknown question_type: {question_type}")

    question_text = template.format(
        metric=data["metric"],
        time_unit=time_unit,
        time_unit_plural=time_unit_plural,
        label=args.get("label", ""),
        label_a=args.get("label_a", ""),
        label_b=args.get("label_b", ""),
        threshold=args.get("threshold", ""),
    )

    return {
        "question_type": question_type,
        "question": question_text,
        "answer": answer,
        "answer_type": answer_type,
        "choices": choices,
        "tolerance": tolerance,
        "args": args,
        "difficulty_attributes": diff_attrs,
    }
