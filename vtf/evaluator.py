"""Evaluation runner with resume, manual CSV export/import, and JSONL dataset export."""

from __future__ import annotations

import csv
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from . import model_client, scorer


def safe_model_filename(model: str) -> str:
    """Sanitize a model string for use in output filenames."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip()).strip("_") or "model"


def results_path_for(model: str, dataset: str = "main", data_dir: str = "data") -> Path:
    """Compute results_<model>.json path (or _ablation.json for ablation set)."""
    safe = safe_model_filename(model)
    suffix = "_ablation" if dataset == "ablation" else ""
    return Path(data_dir) / f"results_{safe}{suffix}.json"


def _load_tasks(dataset: str, data_dir: str) -> list[dict[str, Any]]:
    fname = "tasks.json" if dataset == "main" else "ablation.json"
    path = Path(data_dir) / fname
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_model(
    model: str,
    sleep: float = 4.0,
    limit: int | None = None,
    dataset: str = "main",
    data_dir: str = "data",
    base_dir: str = ".",
) -> dict[str, Any]:
    """Run model inference with resume support and checkpoint saving every 10 tasks."""
    all_tasks = _load_tasks(dataset, data_dir)
    selected_tasks = all_tasks[:limit] if limit is not None else all_tasks
    out_path = results_path_for(model, dataset=dataset, data_dir=data_dir)

    raw_by_id: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for r in prev.get("records", []):
                raw_by_id[r["id"]] = {
                    "id": r["id"],
                    "raw_response": r.get("raw_response", ""),
                    "latency": r.get("latency"),
                }
        except json.JSONDecodeError:
            raw_by_id = {}

    pending = [t for t in selected_tasks if t["id"] not in raw_by_id]
    simulated = model_client.is_simulated(model)

    for idx, task in enumerate(pending):
        img_path = Path(task["image"])
        if not img_path.is_absolute():
            img_path = Path(base_dir) / img_path
        text, latency = model_client.ask_model(model, str(img_path), task)
        raw_by_id[task["id"]] = {
            "id": task["id"],
            "raw_response": text,
            "latency": latency,
        }

        if (idx + 1) % 10 == 0:
            ordered_raw = [raw_by_id[t["id"]] for t in selected_tasks if t["id"] in raw_by_id]
            partial = scorer.score_dataset(selected_tasks, ordered_raw, model=model, dataset_name=dataset)
            out_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")

        if (not simulated) and sleep > 0 and idx < len(pending) - 1:
            time.sleep(sleep)

    ordered_raw = [raw_by_id[t["id"]] for t in selected_tasks if t["id"] in raw_by_id]
    final_report = scorer.score_dataset(selected_tasks, ordered_raw, model=model, dataset_name=dataset)
    out_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    return final_report


def prepare_manual_pack(
    limit: int = 30,
    dataset: str = "main",
    data_dir: str = "data",
    base_dir: str = ".",
) -> tuple[Path, Path, int]:
    """Write data/manual/tasks.csv and copy images for manual chat-UI evaluation."""
    tasks = _load_tasks(dataset, data_dir)[:limit]
    manual_dir = Path(data_dir) / "manual"
    manual_imgs = manual_dir / "images"
    manual_imgs.mkdir(parents=True, exist_ok=True)
    csv_path = manual_dir / "tasks.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["id", "chart_type", "difficulty", "question_type", "image_file", "question", "choices", "model_answer"]
        )
        for task in tasks:
            src = Path(task["image"])
            if not src.is_absolute():
                src = Path(base_dir) / src
            dst_name = src.name
            shutil.copy2(src, manual_imgs / dst_name)
            choices_str = " | ".join(task["choices"]) if task.get("choices") else ""
            writer.writerow(
                [
                    task["id"],
                    task["chart_type"],
                    task["difficulty"],
                    task["question_type"],
                    f"images/{dst_name}",
                    task["question"],
                    choices_str,
                    "",
                ]
            )
    return csv_path, manual_imgs, len(tasks)


def import_manual_answers(
    model: str,
    csv_path: str,
    dataset: str = "main",
    data_dir: str = "data",
) -> dict[str, Any]:
    """Read answers from a manual CSV and score them into results_<model>.json."""
    tasks = _load_tasks(dataset, data_dir)
    raw_records: list[dict[str, Any]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = (row.get("id") or "").strip()
            ans = row.get("model_answer")
            if ans is None:
                ans = row.get("answer", "")
            if tid:
                raw_records.append({"id": tid, "raw_response": ans, "latency": None})

    scored = scorer.score_dataset(tasks, raw_records, model=model, dataset_name=dataset)
    out_path = results_path_for(model, dataset=dataset, data_dir=data_dir)
    out_path.write_text(json.dumps(scored, indent=2), encoding="utf-8")
    return scored


def export_jsonl(data_dir: str = "data") -> tuple[Path, int]:
    """Export tasks.json to data/dataset.jsonl."""
    tasks = _load_tasks("main", data_dir)
    out_path = Path(data_dir) / "dataset.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for t in tasks:
            record = {
                "image": t["image"],
                "question": t["question"],
                "answer": t["answer"],
                "choices": t["choices"],
                "tolerance": t["tolerance"],
                "metadata": {
                    "id": t["id"],
                    "chart_type": t["chart_type"],
                    "difficulty": t["difficulty"],
                    "question_type": t["question_type"],
                    "seed": t["seed"],
                    "answer_type": t["answer_type"],
                    "args": t["args"],
                    "difficulty_attributes": t["difficulty_attributes"],
                    "image_hash": t["image_hash"],
                    "style": t["style"],
                },
            }
            f.write(json.dumps(record) + "\n")
    return out_path, len(tasks)
