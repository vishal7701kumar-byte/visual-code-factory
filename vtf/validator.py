"""End-to-end dataset validation: recompute, readability, render, pixel, negative control, repeatability, and variation."""

from __future__ import annotations

import copy
import json
import math
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from . import checks, pipeline, pixel_verify


def _normalized_entropy(counts: dict[str, int], num_classes: int | None = None) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    k = num_classes if num_classes is not None else len(counts)
    if k <= 1:
        return 1.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return round(h / math.log2(k), 4)


def _compute_variation(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(tasks)
    task_sigs: list[Any] = []
    dataset_sigs: list[Any] = []
    hashes: list[str] = []
    questions: list[str] = []
    cells: Counter[tuple[str, str, str]] = Counter()
    chart_counts: Counter[str] = Counter()
    diff_counts: Counter[str] = Counter()
    qtype_counts: Counter[str] = Counter()
    coverage_matrix: dict[str, dict[str, int]] = {}

    for t in tasks:
        data = t["data"]
        ds_sig = (tuple(data["labels"]), tuple(data["values"]), int(data["axis_max"]))
        t_sig = (
            t["chart_type"],
            t["difficulty"],
            t["question_type"],
            ds_sig,
            t["question"],
            t.get("ablation_variant"),
        )
        task_sigs.append(t_sig)
        dataset_sigs.append(ds_sig)
        hashes.append(t["image_hash"])
        questions.append(t["question"])

        c, d, q = t["chart_type"], t["difficulty"], t["question_type"]
        cells[(c, d, q)] += 1
        chart_counts[c] += 1
        diff_counts[d] += 1
        qtype_counts[q] += 1
        coverage_matrix.setdefault(c, {})
        coverage_matrix[c][d] = coverage_matrix[c].get(d, 0) + 1

    duplicate_tasks = n - len(set(task_sigs))
    cell_counts_str = {"|".join(k): v for k, v in cells.items()}
    total_valid_cells = len(pipeline.valid_cells())

    return {
        "total_tasks": n,
        "duplicate_tasks": duplicate_tasks,
        "unique_images": len(set(hashes)),
        "unique_questions": len(set(questions)),
        "unique_datasets": len(set(dataset_sigs)),
        "distribution": {
            "chart_type": dict(sorted(chart_counts.items())),
            "difficulty": dict(sorted(diff_counts.items())),
            "question_type": dict(sorted(qtype_counts.items())),
        },
        "normalized_entropy": {
            "chart_type": _normalized_entropy(dict(chart_counts), num_classes=max(len(chart_counts), 1)),
            "difficulty": _normalized_entropy(dict(diff_counts), num_classes=max(len(diff_counts), 1)),
            "question_type": _normalized_entropy(dict(qtype_counts), num_classes=max(len(qtype_counts), 1)),
            "cells": _normalized_entropy(cell_counts_str, num_classes=max(len(cell_counts_str), 1)),
        },
        "covered_cells": len(cells),
        "total_possible_cells": total_valid_cells,
        "coverage_matrix": coverage_matrix,
    }


def validate_dataset(tasks: list[dict[str, Any]], base_dir: str = ".") -> dict[str, Any]:
    """Run all 7 validation checks on a loaded list of task records."""
    n = len(tasks)
    if n == 0:
        raise ValueError("Cannot validate an empty task list.")

    recompute_ok = 0
    readability_ok = 0
    render_ok = 0
    pixel_ok = 0
    neg_detected = 0
    repeat_ok = 0
    repeat_render_ok = 0

    failures: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, task in enumerate(tasks):
            tid = task["id"]
            img_path = str(Path(base_dir) / task["image"]) if not Path(task["image"]).is_absolute() else task["image"]

            # 1. Answer recompute
            recomp = checks.recompute_answer(task)
            if recomp == task["answer"]:
                recompute_ok += 1
            else:
                failures.append({"id": tid, "check": "recompute", "got": recomp, "expected": task["answer"]})

            # 2. Readability
            r_ok, r_reasons = checks.readability(task)
            if r_ok:
                readability_ok += 1
            else:
                failures.append({"id": tid, "check": "readability", "reasons": r_reasons})

            # 3. Render-matches-data
            if task.get("render_check", {}).get("ok", False):
                render_ok += 1
            else:
                failures.append({"id": tid, "check": "render_check"})

            # 4. Pixel re-verification (reload PNG and verify again)
            p_res = pixel_verify.verify(task, img_path, task["pixel_cal"])
            if p_res["ok"]:
                pixel_ok += 1
            else:
                failures.append({"id": tid, "check": "pixel_verify", "res": p_res})

            # 5. Negative control: corrupt one value by 20% of axis_max (8 points for pie)
            corrupted = copy.deepcopy(task["data"])
            c_idx = idx % len(corrupted["values"])
            delta = 8 if task["chart_type"] == "pie" else int(round(0.20 * corrupted["axis_max"]))
            v0 = corrupted["values"][c_idx]
            corrupted["values"][c_idx] = v0 + delta if v0 + delta <= corrupted["axis_max"] else v0 - delta
            neg_res = pixel_verify.verify(task, img_path, task["pixel_cal"], data_override=corrupted)
            if not neg_res["ok"]:
                neg_detected += 1
            else:
                failures.append({"id": tid, "check": "negative_control", "res": neg_res})

            # 6. Repeatability: regenerate from seed in temp dir and compare hash, data, answer
            regen = pipeline.build_task_from_record(task, tmpdir)
            if regen.get("render_check", {}).get("ok", False):
                repeat_render_ok += 1
            if (
                regen["image_hash"] == task["image_hash"]
                and regen["data"] == task["data"]
                and regen["answer"] == task["answer"]
            ):
                repeat_ok += 1
            else:
                failures.append(
                    {
                        "id": tid,
                        "check": "repeatability",
                        "hash_match": regen["image_hash"] == task["image_hash"],
                        "data_match": regen["data"] == task["data"],
                        "answer_match": regen["answer"] == task["answer"],
                    }
                )

    variation = _compute_variation(tasks)

    return {
        "total_tasks": n,
        "answer_recompute_match_pct": round(100.0 * recompute_ok / n, 2),
        "readability_pass_pct": round(100.0 * readability_ok / n, 2),
        "render_matches_data_pct": round(100.0 * min(render_ok, repeat_render_ok) / n, 2),
        "pixel_reverification_pct": round(100.0 * pixel_ok / n, 2),
        "negative_control_detection_pct": round(100.0 * neg_detected / n, 2),
        "repeatability_pct": round(100.0 * repeat_ok / n, 2),
        "counts": {
            "recompute_ok": recompute_ok,
            "readability_ok": readability_ok,
            "render_ok": render_ok,
            "repeat_render_ok": repeat_render_ok,
            "pixel_ok": pixel_ok,
            "negative_control_detected": neg_detected,
            "repeatability_ok": repeat_ok,
        },
        "variation": variation,
        "failures": failures,
    }


def validate_all(data_dir: str = "data", base_dir: str = ".") -> dict[str, Any]:
    """Validate tasks.json and ablation.json (if present) and save validation_report.json."""
    data_path = Path(data_dir)
    report: dict[str, Any] = {}

    tasks_file = data_path / "tasks.json"
    if tasks_file.exists():
        tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
        report["main"] = validate_dataset(tasks, base_dir=base_dir)

    ablation_file = data_path / "ablation.json"
    if ablation_file.exists():
        ablation = json.loads(ablation_file.read_text(encoding="utf-8"))
        report["ablation"] = validate_dataset(ablation, base_dir=base_dir)

    if not report:
        raise FileNotFoundError(f"Neither tasks.json nor ablation.json found in {data_dir}")

    out_path = data_path / "validation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
