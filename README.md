# Visual Code Factory / Visual Task Factory

This repository contains two complementary, strictly separated layers:

1. **Deterministic Synthetic Chart Benchmark (`vtf/`, `main.py` CLI):** Generates synthetic charts (`bar`, `hbar`, `line`, `pie`) with ground-truth answers computed **exclusively in code** from underlying data and verified via independent recomputation, readability gating, Matplotlib artist geometry checks, and PNG pixel-recovery verification.
2. **Gemini Visual Studio Web App (`backend/`, `frontend/`):** A FastAPI + Google Gen AI SDK (`google-genai` Interactions API) web workbench for user-uploaded image understanding, chart/diagram extraction, image-grounded visual task generation, visual Q&A, structured answer verification/scoring, and evaluation history.

> **Benchmark Integrity:** The deterministic `vtf/` benchmark remains 100% independent of Gemini and never uses an AI model to generate ground-truth answers.

## Problem

Evaluating vision-language models on charts often fails due to unverified ground-truth labels, illegible or crowded plots, missing tolerance calibration on unlabeled axes, and silent rendering bugs. Visual Task Factory solves this by computing every answer strictly from the underlying data, rejecting unreadable data layouts, verifying rendered Matplotlib artist geometry, and recovering values back out of the saved PNG pixels before any task enters the benchmark.

## Pipeline Architecture

```text
[A] Deterministic CLI Benchmark (vtf/ — No AI Ground Truth)
Seeded RNG: random.Random(f"{chart}|{difficulty}|{qtype}|{seed}")
   -> data_gen.py + question_gen.py -> checks.py -> chart_gen.py -> pixel_verify.py
   -> pipeline.py / validator.py -> tasks.json, ablation.json, validation_report.json
   -> model_client.py + scorer.py -> report.py (data/report.html)

[B] Interactive Gemini Visual Studio (backend/ + frontend/)
Browser UI (frontend/) <---> FastAPI (backend/app.py)
   -> config.py (.env) + storage.py (data/web_uploads, data/web_history.json)
   -> Centralized GeminiService (backend/gemini_service.py, google-genai Interactions API)
```

## Windows 11 Setup & Run Steps

```powershell
# 1. Create and activate Python 3.12 virtual environment (if not already created)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure environment variables (copy .env.example -> .env and set GEMINI_API_KEY)
copy .env.example .env

# 3. Run all unit & API integration tests
python -m unittest -v

# 4. Launch the Gemini Visual Studio Web App (http://127.0.0.1:8000)
python main.py serve
# Or directly with uvicorn:
uvicorn backend.app:app --reload

# 5. Run the deterministic CLI offline demo (generate, ablate, validate, mock-sim evaluate, report)
python main.py demo

# 6. Step-by-step deterministic CLI commands
python main.py generate --count 200 --seed 1000
python main.py ablate --groups 12
python main.py validate
python main.py evaluate --model mock-sim --set main
python main.py evaluate --model mock-sim --set ablation
python main.py report
python main.py export

# 7. Live multimodal CLI evaluation (API keys come ONLY from .env or environment variables)
$env:GEMINI_API_KEY="your-key"
python main.py evaluate --model gemini:gemini-3.5-flash-lite --sleep 4 --limit 50

# 8. Manual chat-UI evaluation workflow
python main.py manual --limit 30
# Fill in the model_answer column in data/manual/tasks.csv, then score:
python main.py import-answers --model manual-chat --csv data/manual/tasks.csv
```

Supported providers in `vtf/model_client.py`:
- `gemini:<model>` (delegates to `backend/gemini_service.py` using `google-genai`, `.env` `GEMINI_API_KEY`, default `gemini-3.5-flash-lite`)
- `anthropic:<model>` (`ANTHROPIC_API_KEY`)
- `openai:<model>` (`OPENAI_API_KEY`)
- `openrouter:<model>` (`OPENROUTER_API_KEY`)
- `mock-sim` (offline **SIMULATED** baseline for pipeline testing only)

## Validation Results

Measured by `python main.py validate` (`data/validation_report.json`):

| Check | Main Set (`tasks.json`, n=200) | Ablation Set (`ablation.json`, n=60) |
| --- | ---: | ---: |
| Answer Recompute Match | 100.0% (200/200) | 100.0% (60/60) |
| Readability Pass Rate | 100.0% (200/200) | 100.0% (60/60) |
| Render-Matches-Data | 100.0% (200/200) | 100.0% (60/60) |
| Pixel Re-Verification (PNG reload) | 100.0% (200/200) | 100.0% (60/60) |
| Negative Control Detection (20% axis / 8pt pie corruption) | 100.0% (200/200) | 100.0% (60/60) |
| Seed Repeatability (temp dir regen) | 100.0% (200/200) | 100.0% (60/60) |
| Duplicate Tasks | 0 | 0 |
| Unique Images / Questions / Datasets | 200 / 155 / 200 | 60 / 12 / 12 |
| Covered `(chart, difficulty, question_type)` Cells | 111 / 111 | 12 / 111 |
| Normalized Entropy (`chart` / `diff` / `qtype`) | 0.9998 / 0.9997 / 0.9652 | 1.0000 / 1.0000 / 0.9513 |

## Variation Axes

1. **Chart Types (4):** `bar`, `hbar`, `line`, `pie`.
2. **Difficulties (3):**
   - `easy`: 4–5 items, min gap `0.20` (`0.10` line, `6` pts pie), value labels on, numeric tolerance `0`.
   - `medium`: 6–8 items, min gap `0.10` (`0.05` line, `3` pts pie), value labels off, numeric tolerance `4.5%` of axis max.
   - `hard`: 9–12 items, min gap `0.06` (`0.03` line, `2` pts pie), value labels off, numeric tolerance `4.5%` of axis max, plus outside legends, distractor dashed reference lines, and pie legends.
3. **Question Types (10):** `max_category`, `min_category`, `second_max`, `value_at`, `sum_of_two`, `difference`, `range_span`, `count_above_threshold`, `compare_yes_no`, and `trend_direction` (`line` only), each with 3 paraphrased templates per chart type.
4. **Visual Styling & Ablation Factors:** 4 high-contrast 12-color palettes, single vs multicolor bars, fonts, backgrounds, bar widths, tick label rotation (`0`, `30`, `45`, `60`), gridlines on/off, distractor benchmark lines, and controlled 5-variant ablations (`baseline`, `value_labels_on`, `gridlines_off`, `rotation_60`, `distractor_line_on`).

## Extending the Factory

- **Add a new question type:**
  1. Add the name and 3 chart-specific templates per chart type to `QUESTION_TYPES` and `TEMPLATES` in `vtf/question_gen.py`, and compute its `answer`, `answer_type`, and `args` in `generate_question`.
  2. Implement an independent computation branch for the new `question_type` in `vtf/checks.py:recompute_answer`, and add any task-specific legibility rules to `vtf/checks.py:readability`.
  3. Update `vtf/scorer.py` if it introduces a new `answer_type` or failure mode, and add unit tests in `tests/test_factory.py`.

- **Add a new chart type:**
  1. Register the chart type in `vtf/data_gen.py:CHART_TYPES` and implement its seeded data generation in `generate_data`.
  2. Add question templates in `vtf/question_gen.py:TEMPLATES` and readability/gap rules in `vtf/checks.py:readability`.
  3. Implement rendering, geometry checks (`_check_geometry`), and pixel calibration (`_compute_calibration`) in `vtf/chart_gen.py`.
  4. Implement PNG-only pixel recovery for the new geometry in `vtf/pixel_verify.py:recover_values`.

## Limitations

- **`mock-sim` is simulated:** Results produced with `--model mock-sim` are synthetic heuristics for offline pipeline verification only and do not reflect real multimodal AI performance.
- **Tolerance on unlabeled charts:** Medium and hard tasks intentionally hide numeric value labels, so numeric answers allow a `4.5%` of axis-max estimation tolerance (`0` tolerance on labeled `easy` charts).
- **Synthetic charts only:** Images are generated cleanly with Matplotlib (`Agg`, `8x5` in, `100` dpi) and do not cover noisy scanned documents, 3D charts, dual-axis plots, or stacked multi-series charts.
