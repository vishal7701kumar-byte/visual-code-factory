"""Synthetic chart data generation for Visual Task Factory."""

from __future__ import annotations

import math
import random
from typing import Any

CHART_TYPES = ("bar", "hbar", "line", "pie")
DIFFICULTIES = ("easy", "medium", "hard")

DIFFICULTY_SPECS: dict[str, dict[str, Any]] = {
    "easy": {
        "min_items": 4,
        "max_items": 5,
        "bar_gap_frac": 0.20,
        "line_gap_frac": 0.10,
        "pie_gap_pts": 6,
        "pie_min_slice": 5,
        "value_labels": True,
        "tolerance_frac": 0.0,
    },
    "medium": {
        "min_items": 6,
        "max_items": 8,
        "bar_gap_frac": 0.10,
        "line_gap_frac": 0.05,
        "pie_gap_pts": 3,
        "pie_min_slice": 3,
        "value_labels": False,
        "tolerance_frac": 0.045,
    },
    "hard": {
        "min_items": 9,
        "max_items": 12,
        "bar_gap_frac": 0.06,
        "line_gap_frac": 0.03,
        "pie_gap_pts": 2,
        "pie_min_slice": 2,
        "value_labels": False,
        "tolerance_frac": 0.045,
    },
}

THEMES: dict[str, dict[str, Any]] = {
    "products": {
        "title": "Quarterly Units Sold by Product",
        "pie_title": "Share of Units Sold by Product",
        "line_title": "Units Sold Over Time",
        "x_label": "Product",
        "y_label": "Units Sold",
        "metric": "units sold",
        "unit": "units",
        "labels": [
            "Laptops",
            "Tablets",
            "Phones",
            "Monitors",
            "Headsets",
            "Keyboards",
            "Mice",
            "Speakers",
            "Cameras",
            "Printers",
            "Routers",
            "Chargers",
            "Webcams",
            "Drives",
        ],
    },
    "departments": {
        "title": "Tickets Resolved by Department",
        "pie_title": "Share of Resolved Tickets by Department",
        "line_title": "Tickets Resolved Over Time",
        "x_label": "Department",
        "y_label": "Tickets Resolved",
        "metric": "tickets resolved",
        "unit": "tickets",
        "labels": [
            "Engineering",
            "Marketing",
            "Sales",
            "Support",
            "Finance",
            "Legal",
            "HR",
            "Design",
            "Product",
            "Security",
            "Data",
            "Ops",
            "Research",
            "Training",
        ],
    },
    "cities": {
        "title": "Active Customers by City",
        "pie_title": "Customer Share by City",
        "line_title": "Active Customers Over Time",
        "x_label": "City",
        "y_label": "Active Customers",
        "metric": "active customers",
        "unit": "customers",
        "labels": [
            "Austin",
            "Boston",
            "Chicago",
            "Denver",
            "Seattle",
            "Miami",
            "Atlanta",
            "Phoenix",
            "Dallas",
            "Portland",
            "Detroit",
            "Newark",
            "Tampa",
            "Omaha",
        ],
    },
    "transport": {
        "title": "Daily Passenger Trips by Mode",
        "pie_title": "Passenger Trip Share by Mode",
        "line_title": "Daily Passenger Trips Over Time",
        "x_label": "Transport Mode",
        "y_label": "Passenger Trips",
        "metric": "passenger trips",
        "unit": "trips",
        "labels": [
            "Rail",
            "Bus",
            "Ferry",
            "Tram",
            "Bike",
            "Subway",
            "Taxi",
            "Scooter",
            "Shuttle",
            "Car",
            "Walk",
            "Van",
            "Cargo",
            "Air",
        ],
    },
    "energy": {
        "title": "Power Output by Source",
        "pie_title": "Power Output Share by Source",
        "line_title": "Power Output Over Time",
        "x_label": "Energy Source",
        "y_label": "Output (MWh)",
        "metric": "power output",
        "unit": "MWh",
        "labels": [
            "Solar",
            "Wind",
            "Hydro",
            "Nuclear",
            "Gas",
            "Coal",
            "Bio",
            "Geo",
            "Tidal",
            "Wave",
            "Peat",
            "FuelCell",
            "Storage",
            "Thermal",
        ],
    },
}

MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def make_rng(chart_type: str, difficulty: str, question_type: str, seed: int | str) -> random.Random:
    """Create the deterministic RNG mandated for task generation."""
    return random.Random(f"{chart_type}|{difficulty}|{question_type}|{seed}")


def get_difficulty_attributes(chart_type: str, difficulty: str, num_items: int, axis_max: int) -> dict[str, Any]:
    """Return concrete difficulty parameters for a task."""
    spec = DIFFICULTY_SPECS[difficulty]
    if chart_type == "pie":
        min_gap_value = float(spec["pie_gap_pts"])
        min_gap_frac = spec["pie_gap_pts"] / 100.0
    elif chart_type == "line":
        min_gap_frac = spec["line_gap_frac"]
        min_gap_value = min_gap_frac * axis_max
    else:
        min_gap_frac = spec["bar_gap_frac"]
        min_gap_value = min_gap_frac * axis_max

    tolerance = 0.0 if spec["value_labels"] else round(spec["tolerance_frac"] * axis_max, 2)
    return {
        "num_items": num_items,
        "min_gap_frac": min_gap_frac,
        "min_gap_value": min_gap_value,
        "value_labels": spec["value_labels"],
        "tolerance_frac": spec["tolerance_frac"],
        "tolerance": tolerance,
        "axis_max": axis_max,
    }


def _largest_remainder_pie(weights: list[float]) -> list[int]:
    """Convert positive weights into integer percentages summing to 100."""
    total = sum(weights)
    raw = [100.0 * w / total for w in weights]
    floors = [int(math.floor(x)) for x in raw]
    deficit = 100 - sum(floors)
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - floors[i]), i))
    for i in order[:deficit]:
        floors[i] += 1
    return floors


def _ols_slope_and_r(values: list[int | float]) -> tuple[float, float]:
    """Compute ordinary least-squares slope and Pearson r over index x = 0..n-1."""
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


def _pie_valid(vals: list[int], min_slice: int, min_gap: int, need_large_gap: bool) -> bool:
    if min(vals) < min_slice or sum(vals) != 100:
        return False
    sv = sorted(vals, reverse=True)
    if sv[0] - sv[1] < min_gap:
        return False
    if sv[1] - sv[2] < min_gap:
        return False
    if sv[-2] - sv[-1] < min_gap:
        return False
    if need_large_gap:
        gaps = [sv[i] - sv[i + 1] for i in range(len(sv) - 1)]
        if max(gaps) < max(4, min_gap):
            return False
    return True


def _generate_pie_values(
    n: int,
    difficulty: str,
    question_type: str,
    rng: random.Random,
) -> list[int]:
    spec = DIFFICULTY_SPECS[difficulty]
    min_gap = spec["pie_gap_pts"]
    min_slice = spec["pie_min_slice"]
    need_large_gap = question_type == "count_above_threshold"

    for _ in range(400):
        # Generate varied positive weights; slightly wider spread helps satisfy top/bottom gaps.
        base = [rng.uniform(0.3, 1.0) ** rng.uniform(1.2, 2.4) for _ in range(n)]
        vals = _largest_remainder_pie(base)
        if _pie_valid(vals, min_slice, min_gap, need_large_gap):
            rng.shuffle(vals)
            return vals

    # Deterministic constructive fallback using largest remainder on shaped weights
    # guaranteed to satisfy all gap constraints and sum to 100.
    raw_profile = [float(min_slice)] * n
    # Reserve required gaps at bottom-2, top-3, top-2
    raw_profile[1] += min_gap
    for idx in range(2, n):
        raw_profile[idx] = raw_profile[idx - 1] + (1.0 if idx < n - 2 else float(min_gap))
    if need_large_gap and n >= 4:
        mid = n // 2
        for idx in range(mid, n):
            raw_profile[idx] += 3.0
    # Add small seeded jitter to remaining budget
    used = sum(raw_profile)
    scale = 100.0 / used
    weights = [w * scale * rng.uniform(0.95, 1.05) for w in raw_profile]
    vals = _largest_remainder_pie(weights)
    # Minimal deterministic repair preserving sum==100
    sv_idx = sorted(range(n), key=lambda i: vals[i])
    while vals[sv_idx[0]] < min_slice:
        vals[sv_idx[0]] += 1
        vals[sv_idx[-1]] -= 1
    while vals[sv_idx[-1]] - vals[sv_idx[-2]] < min_gap:
        vals[sv_idx[-1]] += 1
        vals[sv_idx[0]] -= 1
    rng.shuffle(vals)
    return vals


def _generate_bar_values(
    n: int,
    axis_max: int,
    difficulty: str,
    question_type: str,
    rng: random.Random,
) -> list[int]:
    spec = DIFFICULTY_SPECS[difficulty]
    min_gap = max(2, int(math.ceil(spec["bar_gap_frac"] * axis_max)))
    low = max(5, int(round(0.10 * axis_max)))
    high = int(round(0.86 * axis_max))
    min_mid_gap = max(1, int(math.ceil(0.015 * axis_max)))

    # Construct ascending sorted values with mandatory gaps:
    # gap[0] = s[1]-s[0] >= min_gap (bottom-2)
    # gap[-2] = s[-2]-s[-3] >= min_gap (top-3)
    # gap[-1] = s[-1]-s[-2] >= min_gap (top-2)
    req_gaps = [min_mid_gap] * (n - 1)
    req_gaps[0] = min_gap
    req_gaps[-2] = max(req_gaps[-2], min_gap)
    req_gaps[-1] = min_gap
    if question_type == "count_above_threshold" and n >= 3:
        split_idx = rng.randint(1, n - 2)
        req_gaps[split_idx] = max(req_gaps[split_idx], max(min_gap, int(math.ceil(0.10 * axis_max))))

    min_span = sum(req_gaps)
    avail = (high - low) - min_span
    if avail < 0:
        avail = 0

    # Split available slack across start offset + all (n-1) gaps
    cuts = sorted(rng.randint(0, avail) for _ in range(n))
    parts = [cuts[0]] + [cuts[i + 1] - cuts[i] for i in range(n - 1)]
    s0 = low + parts[0]
    vals = [s0]
    for i in range(n - 1):
        vals.append(vals[-1] + req_gaps[i] + parts[i + 1])

    # Clamp just in case
    if vals[-1] > high:
        shift = vals[-1] - high
        vals = [max(4, v - shift) for v in vals]

    rng.shuffle(vals)
    return vals


def _generate_line_values(
    n: int,
    axis_max: int,
    difficulty: str,
    question_type: str,
    rng: random.Random,
) -> list[int]:
    spec = DIFFICULTY_SPECS[difficulty]
    min_gap = max(2, int(math.ceil(spec["line_gap_frac"] * axis_max)))
    low = max(5, int(round(0.10 * axis_max)))
    high = int(round(0.86 * axis_max))

    direction = rng.choice(["increasing", "decreasing"])
    for _ in range(300):
        y0 = rng.uniform(0.14 * axis_max, 0.28 * axis_max)
        y1 = rng.uniform(0.68 * axis_max, 0.84 * axis_max)
        if direction == "decreasing":
            y0, y1 = y1, y0

        noise_amp = rng.uniform(0.04, 0.08) * axis_max
        vals: list[int] = []
        for i in range(n):
            t = i / max(1, n - 1)
            base = y0 + t * (y1 - y0)
            # Keep endpoints cleaner so trend endpoint delta stays strong
            amp = noise_amp * (0.45 if i in (0, n - 1) else 1.0)
            val = int(round(base + rng.uniform(-amp, amp)))
            val = max(low, min(high, val))
            vals.append(val)

        sv = sorted(vals, reverse=True)
        if sv[0] - sv[1] < min_gap or sv[1] - sv[2] < min_gap or sv[-2] - sv[-1] < min_gap:
            continue

        if question_type == "count_above_threshold":
            gaps = [sv[i] - sv[i + 1] for i in range(n - 1)]
            if max(gaps) < max(min_gap, int(math.ceil(0.08 * axis_max))):
                continue

        slope, r = _ols_slope_and_r(vals)
        if direction == "increasing" and not (slope > 0 and r >= 0.78 and vals[-1] > vals[0]):
            continue
        if direction == "decreasing" and not (slope < 0 and r <= -0.78 and vals[-1] < vals[0]):
            continue
        return vals

    # Constructive trend fallback
    step = (high - low) / max(1, n - 1)
    vals = [int(round(low + i * step)) for i in range(n)]
    if direction == "decreasing":
        vals.reverse()
    # Ensure top2, top3, bottom2 gaps >= min_gap
    if direction == "increasing":
        vals[0] = max(low, vals[1] - max(min_gap, vals[1] - vals[0]))
        vals[-2] = min(high - min_gap, max(vals[-2], vals[-3] + min_gap))
        vals[-1] = min(high, max(vals[-1], vals[-2] + min_gap))
    else:
        vals[-1] = max(low, vals[-2] - max(min_gap, vals[-2] - vals[-1]))
        vals[1] = min(high - min_gap, max(vals[1], vals[2] + min_gap))
        vals[0] = min(high, max(vals[0], vals[1] + min_gap))
    return vals


def generate_data(
    chart_type: str,
    difficulty: str,
    question_type: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate structured synthetic chart data using the provided seeded RNG."""
    if chart_type not in CHART_TYPES:
        raise ValueError(f"Unsupported chart_type: {chart_type}")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unsupported difficulty: {difficulty}")

    spec = DIFFICULTY_SPECS[difficulty]
    n = rng.randint(spec["min_items"], spec["max_items"])
    theme_key = rng.choice(sorted(THEMES.keys()))
    theme = THEMES[theme_key]

    if chart_type == "line":
        use_months = rng.choice([True, False])
        if use_months:
            start = rng.randint(0, len(MONTHS) - n)
            labels = MONTHS[start : start + n]
            x_label = "Month"
            title_prefix = "Monthly"
        else:
            start_year = rng.randint(2012, 2025 - n + 1)
            labels = [str(start_year + i) for i in range(n)]
            x_label = "Year"
            title_prefix = "Annual"
        axis_max = rng.choice([100, 200, 500, 1000])
        values = _generate_line_values(n, axis_max, difficulty, question_type, rng)
        title = f"{title_prefix} {theme['line_title']}"
        y_label = theme["y_label"]
        unit = theme["unit"]
    elif chart_type == "pie":
        labels = rng.sample(theme["labels"], n)
        axis_max = 100
        values = _generate_pie_values(n, difficulty, question_type, rng)
        title = theme["pie_title"]
        x_label = theme["x_label"]
        y_label = "Share (%)"
        unit = "%"
    else:
        labels = rng.sample(theme["labels"], n)
        axis_max = rng.choice([100, 200, 500, 1000])
        values = _generate_bar_values(n, axis_max, difficulty, question_type, rng)
        title = theme["title"]
        x_label = theme["x_label"]
        y_label = theme["y_label"]
        unit = theme["unit"]

    return {
        "labels": labels,
        "values": values,
        "axis_max": axis_max,
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "theme": theme_key,
        "metric": theme["metric"],
        "unit": unit,
    }
