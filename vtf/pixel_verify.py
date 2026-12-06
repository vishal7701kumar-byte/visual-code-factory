"""Image-level pixel verifier that recovers chart values solely from saved PNG pixels."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from . import checks


def _pixel_matches(px_rgb: np.ndarray, target_rgb: list[int], tol: int = 24) -> bool:
    return (
        abs(int(px_rgb[0]) - target_rgb[0]) <= tol
        and abs(int(px_rgb[1]) - target_rgb[1]) <= tol
        and abs(int(px_rgb[2]) - target_rgb[2]) <= tol
    )


def _recover_bar_values(rgb: np.ndarray, cal: dict[str, Any]) -> list[float]:
    h, w, _ = rgb.shape
    y_base = float(cal["y_baseline_px"])
    y_top = float(cal["y_top_px"])
    axis_max = float(cal["axis_max"])
    y_span = y_base - y_top
    if y_span <= 0:
        return [0.0] * len(cal["x_centers_px"])

    start_py = min(h - 1, int(round(y_base)) - 1)
    end_py = max(0, int(round(y_top)) - 4)

    recovered: list[float] = []
    for cx_f, target_rgb in zip(cal["x_centers_px"], cal["colors_rgb"]):
        cx = max(0, min(w - 1, int(round(cx_f))))
        started = False
        gap = 0
        highest_py: int | None = None

        for py in range(start_py, end_py - 1, -1):
            if _pixel_matches(rgb[py, cx], target_rgb, tol=24):
                started = True
                gap = 0
                highest_py = py
            else:
                if not started:
                    gap += 1
                    if gap > 4:
                        break
                else:
                    gap += 1
                    # Allow small gaps when dotted gridlines or dashed distractor lines cross the bar
                    if gap > 8:
                        break

        if highest_py is None:
            recovered.append(0.0)
        else:
            val = axis_max * (y_base - float(highest_py)) / y_span
            recovered.append(val)
    return recovered


def _recover_hbar_values(rgb: np.ndarray, cal: dict[str, Any]) -> list[float]:
    h, w, _ = rgb.shape
    x_base = float(cal["x_baseline_px"])
    x_top = float(cal["x_top_px"])
    axis_max = float(cal["axis_max"])
    x_span = x_top - x_base
    if x_span <= 0:
        return [0.0] * len(cal["y_centers_px"])

    start_px = max(0, int(round(x_base)) + 1)
    end_px = min(w - 1, int(round(x_top)) + 4)

    recovered: list[float] = []
    for cy_f, target_rgb in zip(cal["y_centers_px"], cal["colors_rgb"]):
        cy = max(0, min(h - 1, int(round(cy_f))))
        started = False
        gap = 0
        rightmost_px: int | None = None

        for px in range(start_px, end_px + 1):
            if _pixel_matches(rgb[cy, px], target_rgb, tol=24):
                started = True
                gap = 0
                rightmost_px = px
            else:
                if not started:
                    gap += 1
                    if gap > 4:
                        break
                else:
                    gap += 1
                    if gap > 8:
                        break

        if rightmost_px is None:
            recovered.append(0.0)
        else:
            val = axis_max * (float(rightmost_px) - x_base) / x_span
            recovered.append(val)
    return recovered


def _recover_line_values(rgb: np.ndarray, cal: dict[str, Any]) -> list[float]:
    h, w, _ = rgb.shape
    y_base = float(cal["y_baseline_px"])
    y_top = float(cal["y_top_px"])
    axis_max = float(cal["axis_max"])
    y_span = y_base - y_top
    if y_span <= 0:
        return [0.0] * len(cal["x_cols_px"])

    line_rgb = cal["line_rgb"]
    min_py = max(0, int(round(y_top)) - 8)
    max_py = min(h - 1, int(round(y_base)) + 4)

    recovered: list[float] = []
    for cx_f in cal["x_cols_px"]:
        cx = max(0, min(w - 1, int(round(cx_f))))
        matching_rows = [
            py for py in range(min_py, max_py + 1) if _pixel_matches(rgb[py, cx], line_rgb, tol=28)
        ]
        if not matching_rows:
            recovered.append(-1.0)
            continue

        # Find contiguous vertical runs (allow 1px gap) and pick the longest run (the marker)
        runs: list[list[int]] = [[matching_rows[0]]]
        for py in matching_rows[1:]:
            if py - runs[-1][-1] <= 2:
                runs[-1].append(py)
            else:
                runs.append([py])
        best_run = max(runs, key=len)
        center_py = (best_run[0] + best_run[-1]) / 2.0
        val = axis_max * (y_base - center_py) / y_span
        recovered.append(val)
    return recovered


def _recover_pie_values(rgb: np.ndarray, cal: dict[str, Any]) -> tuple[list[float], bool]:
    h, w, _ = rgb.shape
    cx = float(cal["cx_px"])
    cy = float(cal["cy_px"])
    r = 0.45 * float(cal["radius_px"])
    colors_rgb: list[list[int]] = cal["colors_rgb"]
    n = len(colors_rgb)

    color_to_idx: dict[tuple[int, int, int], int] = {
        (int(c[0]), int(c[1]), int(c[2])): idx for idx, c in enumerate(colors_rgb)
    }
    counts = [0] * n
    total_matched = 0

    for k in range(3600):
        theta = (2.0 * math.pi * k) / 3600.0
        px = int(round(cx + r * math.cos(theta)))
        py = int(round(cy - r * math.sin(theta)))
        if 0 <= px < w and 0 <= py < h:
            key = (int(rgb[py, px, 0]), int(rgb[py, px, 1]), int(rgb[py, px, 2]))
            idx = color_to_idx.get(key)
            if idx is not None:
                counts[idx] += 1
                total_matched += 1

    if total_matched < 2800:
        return [0.0] * n, False

    return [100.0 * c / total_matched for c in counts], True


def recover_values(img_path: str, cal: dict[str, Any]) -> tuple[list[float], bool]:
    """Recover numeric series values solely from PNG image pixels and calibration."""
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    chart_type = cal["chart_type"]
    if chart_type == "bar":
        vals = _recover_bar_values(rgb, cal)
        return vals, all(v >= 0 for v in vals)
    if chart_type == "hbar":
        vals = _recover_hbar_values(rgb, cal)
        return vals, all(v >= 0 for v in vals)
    if chart_type == "line":
        vals = _recover_line_values(rgb, cal)
        return vals, all(v >= 0 for v in vals)
    if chart_type == "pie":
        return _recover_pie_values(rgb, cal)
    raise ValueError(f"Unsupported chart_type in calibration: {chart_type}")


def verify(
    task: dict[str, Any],
    img_path: str,
    cal: dict[str, Any],
    data_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify rendered PNG pixels match task values and re-derived answer."""
    expected_data = data_override if data_override is not None else task["data"]
    expected_values: list[float] = [float(v) for v in expected_data["values"]]
    chart_type = task["chart_type"]
    axis_max = float(expected_data["axis_max"])

    pixel_tol = 1.5 if chart_type == "pie" else 0.02 * axis_max
    recovered_values, scan_ok = recover_values(img_path, cal)

    if len(recovered_values) != len(expected_values) or not scan_ok:
        return {
            "values_ok": False,
            "answer_ok": False,
            "max_err": float("inf"),
            "ok": False,
            "pixel_tol": round(pixel_tol, 4),
            "recovered_values": [round(v, 3) for v in recovered_values],
            "recovered_answer": None,
        }

    errs = [abs(r - e) for r, e in zip(recovered_values, expected_values)]
    max_err = max(errs) if errs else 0.0
    values_ok = max_err <= pixel_tol

    recovered_data = {
        **expected_data,
        "values": recovered_values,
    }
    recovered_answer = checks.recompute_answer(task, data_override=recovered_data)
    expected_answer = (
        checks.recompute_answer(task, data_override=expected_data)
        if data_override is not None
        else task["answer"]
    )

    answer_type = task["answer_type"]
    if answer_type == "number":
        if task["question_type"] == "count_above_threshold":
            answer_ok = int(recovered_answer) == int(expected_answer)
        else:
            answer_ok = abs(float(recovered_answer) - float(expected_answer)) <= 3.0 * pixel_tol
    else:
        answer_ok = recovered_answer == expected_answer

    return {
        "values_ok": bool(values_ok),
        "answer_ok": bool(answer_ok),
        "max_err": round(float(max_err), 4),
        "ok": bool(values_ok and answer_ok),
        "pixel_tol": round(pixel_tol, 4),
        "recovered_values": [round(float(v), 3) for v in recovered_values],
        "recovered_answer": recovered_answer,
    }
