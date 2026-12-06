"""Task generation pipeline, balanced planning, and visual-factor ablation builder."""

from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any

from . import checks, pixel_verify
from .chart_gen import random_style, render
from .data_gen import CHART_TYPES, DIFFICULTIES, generate_data, make_rng
from .question_gen import COMMON_QUESTION_TYPES, QUESTION_TYPES, generate_question

ABLATION_CHARTS = ("bar", "hbar", "line")
ABLATION_VARIANTS = (
    "baseline",
    "value_labels_on",
    "gridlines_off",
    "rotation_60",
    "distractor_line_on",
)


def valid_cells() -> list[tuple[str, str, str]]:
    """Return all valid (chart_type, difficulty, question_type) cells.

    Ordered with chart_type varying fastest, then difficulty, then question_type.
    """
    cells: list[tuple[str, str, str]] = []
    for qtype in QUESTION_TYPES:
        for difficulty in DIFFICULTIES:
            for chart_type in CHART_TYPES:
                if qtype == "trend_direction" and chart_type != "line":
                    continue
                cells.append((chart_type, difficulty, qtype))
    return cells


def plan(count: int, base_seed: int = 1000) -> list[tuple[str, str, str, int]]:
    """Create a deterministic balanced task plan cycling chart fastest, then difficulty, then question_type."""
    cells = valid_cells()
    planned: list[tuple[str, str, str, int]] = []
    for idx in range(count):
        chart_type, difficulty, qtype = cells[idx % len(cells)]
        planned.append((chart_type, difficulty, qtype, base_seed + idx))
    return planned


def apply_ablation_variant(
    base_style: dict[str, Any],
    variant: str,
    data: dict[str, Any],
    args: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Apply a single controlled visual-factor change onto a baseline medium style."""
    style = copy.deepcopy(base_style)
    # Normalize controlled factors to baseline first
    style["value_labels"] = False
    style["gridlines"] = True
    style["label_rotation"] = 0
    style["distractor_line"] = False
    style["distractor_value"] = None
    style["legend_outside"] = False
    style["pie_legend"] = False

    if variant == "baseline":
        return style
    if variant == "value_labels_on":
        style["value_labels"] = True
        return style
    if variant == "gridlines_off":
        style["gridlines"] = False
        return style
    if variant == "rotation_60":
        style["label_rotation"] = 60
        return style
    if variant == "distractor_line_on":
        style["distractor_line"] = True
        axis_max = int(data["axis_max"])
        drng = random.Random(f"ablate_distractor|{seed}")
        dv = int(round(drng.uniform(0.28, 0.72) * axis_max))
        threshold = args.get("threshold")
        if threshold is not None and abs(dv - threshold) < 0.05 * axis_max:
            dv = int(round(0.25 * axis_max)) if threshold > 0.5 * axis_max else int(round(0.75 * axis_max))
        style["distractor_value"] = dv
        return style
    raise ValueError(f"Unknown ablation variant: {variant}")


def _build(
    chart_type: str,
    difficulty: str,
    question_type: str,
    seed: int,
    img_path: str,
    image_rel_path: str,
    task_id: str | None = None,
    ablation_variant: str | None = None,
    ablation_group: int | None = None,
    max_attempts: int = 300,
) -> dict[str, Any]:
    """Build and fully verify one task in up to `max_attempts` tries."""
    rng = make_rng(chart_type, difficulty, question_type, seed)
    resolved_id = task_id or (
        f"{chart_type}_{difficulty}_{question_type}_{seed}"
        + (f"_{ablation_variant}" if ablation_variant else "")
    )

    for _attempt in range(max_attempts):
        data = generate_data(chart_type, difficulty, question_type, rng)
        qu = generate_question(data, chart_type, difficulty, question_type, rng)
        style = random_style(rng, chart_type, difficulty, data)
        if ablation_variant is not None:
            style = apply_ablation_variant(style, ablation_variant, data, qu["args"], seed)

        candidate: dict[str, Any] = {
            "id": resolved_id,
            "chart_type": chart_type,
            "difficulty": difficulty,
            "seed": seed,
            "question_type": question_type,
            "question": qu["question"],
            "answer": qu["answer"],
            "answer_type": qu["answer_type"],
            "choices": qu["choices"],
            "tolerance": qu["tolerance"],
            "args": qu["args"],
            "data": data,
            "style": style,
            "difficulty_attributes": qu["difficulty_attributes"],
        }

        ok_read, _reasons = checks.readability(candidate)
        if not ok_read:
            continue

        # Cross-check independent answer recomputation
        if checks.recompute_answer(candidate) != candidate["answer"]:
            continue

        pixel_hash, render_check, calibration = render(candidate, img_path)
        if not render_check.get("ok", False):
            continue

        pixel_check = pixel_verify.verify(candidate, img_path, calibration)
        if not pixel_check.get("ok", False):
            continue

        candidate["image"] = image_rel_path.replace("\\", "/")
        candidate["image_hash"] = pixel_hash
        candidate["render_check"] = render_check
        candidate["pixel_cal"] = calibration
        candidate["pixel_check"] = pixel_check
        if ablation_variant is not None:
            candidate["ablation_variant"] = ablation_variant
        if ablation_group is not None:
            candidate["ablation_group"] = ablation_group
        return candidate

    raise RuntimeError(
        f"Failed to build valid task after {max_attempts} attempts: "
        f"({chart_type}, {difficulty}, {question_type}, seed={seed}, variant={ablation_variant})"
    )


def build_task_from_record(task: dict[str, Any], out_dir: str) -> dict[str, Any]:
    """Regenerate a task purely from its seed/spec into `out_dir` for repeatability validation."""
    img_name = os.path.basename(task["image"])
    img_path = os.path.join(out_dir, img_name)
    return _build(
        chart_type=task["chart_type"],
        difficulty=task["difficulty"],
        question_type=task["question_type"],
        seed=task["seed"],
        img_path=img_path,
        image_rel_path=task["image"],
        task_id=task["id"],
        ablation_variant=task.get("ablation_variant"),
        ablation_group=task.get("ablation_group"),
    )


def generate_dataset(
    count: int = 200,
    base_seed: int = 1000,
    data_dir: str = "data",
) -> list[dict[str, Any]]:
    """Generate `count` balanced verified tasks and save tasks.json + images."""
    data_path = Path(data_dir)
    images_dir = data_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    for idx, (chart_type, difficulty, qtype, seed) in enumerate(plan(count, base_seed)):
        task_id = f"vtf_{idx:04d}_{chart_type}_{difficulty}_{qtype}_{seed}"
        img_path = str(images_dir / f"{task_id}.png")
        img_rel = f"{data_dir}/images/{task_id}.png"
        task = _build(
            chart_type=chart_type,
            difficulty=difficulty,
            question_type=qtype,
            seed=seed,
            img_path=img_path,
            image_rel_path=img_rel,
            task_id=task_id,
        )
        tasks.append(task)

    out_json = data_path / "tasks.json"
    out_json.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    return tasks


def generate_ablation(
    groups: int = 12,
    base_seed: int = 5000,
    data_dir: str = "data",
) -> list[dict[str, Any]]:
    """Generate `groups` base tasks (bar/hbar/line, medium) x 5 controlled visual variants."""
    data_path = Path(data_dir)
    images_dir = data_path / "ablation_images"
    images_dir.mkdir(parents=True, exist_ok=True)

    all_tasks: list[dict[str, Any]] = []
    for g in range(groups):
        chart_type = ABLATION_CHARTS[g % len(ABLATION_CHARTS)]
        qtype = COMMON_QUESTION_TYPES[(g // len(ABLATION_CHARTS) + g % len(ABLATION_CHARTS)) % len(COMMON_QUESTION_TYPES)]
        difficulty = "medium"

        # Find a seed where all 5 variants pass render + pixel verification cleanly
        seed_found = None
        variant_results: list[dict[str, Any]] = []
        for offset in range(50):
            seed = base_seed + g * 100 + offset
            try:
                candidates: list[dict[str, Any]] = []
                for variant in ABLATION_VARIANTS:
                    task_id = f"abl_{g:02d}_{variant}_{chart_type}_{qtype}_{seed}"
                    img_path = str(images_dir / f"{task_id}.png")
                    img_rel = f"{data_dir}/ablation_images/{task_id}.png"
                    t = _build(
                        chart_type=chart_type,
                        difficulty=difficulty,
                        question_type=qtype,
                        seed=seed,
                        img_path=img_path,
                        image_rel_path=img_rel,
                        task_id=task_id,
                        ablation_variant=variant,
                        ablation_group=g,
                        max_attempts=1,
                    )
                    candidates.append(t)
                # Ensure all 5 share identical data, question, answer, and tolerance
                base = candidates[0]
                assert all(
                    c["data"] == base["data"]
                    and c["question"] == base["question"]
                    and c["answer"] == base["answer"]
                    and c["tolerance"] == base["tolerance"]
                    for c in candidates
                )
                seed_found = seed
                variant_results = candidates
                break
            except (RuntimeError, AssertionError):
                continue

        if seed_found is None:
            raise RuntimeError(f"Could not build valid ablation group {g}")
        all_tasks.extend(variant_results)

    out_json = data_path / "ablation.json"
    out_json.write_text(json.dumps(all_tasks, indent=2), encoding="utf-8")
    return all_tasks
