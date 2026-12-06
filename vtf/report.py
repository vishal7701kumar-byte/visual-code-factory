"""Self-contained HTML report generator with inline CSS and base64-embedded chart images."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _img_data_uri(img_path: str, base_dir: str = ".") -> str:
    p = Path(img_path)
    if not p.is_absolute():
        p = Path(base_dir) / p
    if not p.exists():
        return ""
    raw = p.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _fmt_pct(val: float) -> str:
    return f"{100.0 * val:.1f}%"


def _fmt_ci(ci: list[float]) -> str:
    return f"[{100.0 * ci[0]:.1f}%, {100.0 * ci[1]:.1f}%]"


def _load_results(data_dir: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data_path = Path(data_dir)
    main_results: list[dict[str, Any]] = []
    ablation_results: list[dict[str, Any]] = []
    for fpath in sorted(data_path.glob("results_*.json")):
        obj = json.loads(fpath.read_text(encoding="utf-8"))
        if obj.get("dataset") == "ablation" or fpath.stem.endswith("_ablation"):
            ablation_results.append(obj)
        else:
            main_results.append(obj)
    return main_results, ablation_results


def _headline_findings(
    val_report: dict[str, Any],
    main_results: list[dict[str, Any]],
    ablation_results: list[dict[str, Any]],
) -> list[str]:
    findings: list[str] = []
    main_val = val_report.get("main")
    if main_val:
        v = main_val["variation"]
        findings.append(
            f"Generated {main_val['total_tasks']} verified tasks covering "
            f"{v['covered_cells']} of {v['total_possible_cells']} valid (chart, difficulty, question_type) cells "
            f"with {v['duplicate_tasks']} duplicate tasks and {v['unique_images']} unique images."
        )
        findings.append(
            f"Independent validation achieved {main_val['answer_recompute_match_pct']}% answer recompute match, "
            f"{main_val['pixel_reverification_pct']}% pixel re-verification, "
            f"{main_val['negative_control_detection_pct']}% negative-control corruption detection, "
            f"and {main_val['repeatability_pct']}% seed repeatability."
        )

    for res in main_results:
        sim_tag = " (SIMULATED — offline pipeline test only)" if res.get("simulated") else ""
        acc_str = _fmt_pct(res["accuracy"])
        ci_str = _fmt_ci(res["ci_95"])
        by_diff = res.get("by_difficulty", {})
        by_chart = res.get("by_chart_type", {})
        diff_note = ""
        if by_diff:
            easiest = max(by_diff.items(), key=lambda kv: kv[1]["accuracy"])
            hardest = min(by_diff.items(), key=lambda kv: kv[1]["accuracy"])
            diff_note = (
                f" Accuracy drops from {_fmt_pct(easiest[1]['accuracy'])} on {easiest[0]} "
                f"to {_fmt_pct(hardest[1]['accuracy'])} on {hardest[0]}."
            )
        chart_note = ""
        if by_chart:
            best_c = max(by_chart.items(), key=lambda kv: kv[1]["accuracy"])
            worst_c = min(by_chart.items(), key=lambda kv: kv[1]["accuracy"])
            chart_note = (
                f" Highest chart accuracy is on {best_c[0]} ({_fmt_pct(best_c[1]['accuracy'])}) "
                f"and lowest is on {worst_c[0]} ({_fmt_pct(worst_c[1]['accuracy'])})."
            )
        fm = res.get("failure_modes", {})
        top_fm = max(fm.items(), key=lambda kv: kv[1]["count"]) if fm else None
        fm_note = (
            f" Top failure mode: {top_fm[0]} ({top_fm[1]['count']} cases)."
            if top_fm and top_fm[1]["count"] > 0
            else ""
        )
        findings.append(
            f"Model {res['model']}{sim_tag} achieved {acc_str} overall accuracy (95% CI {ci_str}) "
            f"across {res['total']} tasks.{diff_note}{chart_note}{fm_note}"
        )

    for ares in ablation_results:
        sim_tag = " (SIMULATED)" if ares.get("simulated") else ""
        effects = ares.get("ablation_effects", {})
        non_base = {k: v for k, v in effects.items() if k != "baseline"}
        if non_base:
            best_f = max(non_base.items(), key=lambda kv: kv[1]["delta_vs_baseline"])
            worst_f = min(non_base.items(), key=lambda kv: kv[1]["delta_vs_baseline"])
            findings.append(
                f"Ablation for {ares['model']}{sim_tag}: {best_f[0]} shifted accuracy by "
                f"{100*best_f[1]['delta_vs_baseline']:+.1f} percentage points vs baseline, while "
                f"{worst_f[0]} shifted accuracy by {100*worst_f[1]['delta_vs_baseline']:+.1f} points."
            )

    return findings


def _render_validation_table(val_report: dict[str, Any]) -> str:
    rows = []
    for name in ("main", "ablation"):
        item = val_report.get(name)
        if not item:
            continue
        v = item["variation"]
        ent = v["normalized_entropy"]
        rows.append(
            f"<tr>"
            f"<td><strong>{_esc(name)}</strong></td>"
            f"<td>{item['total_tasks']}</td>"
            f"<td>{item['answer_recompute_match_pct']}%</td>"
            f"<td>{item['readability_pass_pct']}%</td>"
            f"<td>{item['render_matches_data_pct']}%</td>"
            f"<td>{item['pixel_reverification_pct']}%</td>"
            f"<td>{item['negative_control_detection_pct']}%</td>"
            f"<td>{item['repeatability_pct']}%</td>"
            f"<td>{v['covered_cells']}/{v['total_possible_cells']}</td>"
            f"<td>{v['duplicate_tasks']}</td>"
            f"<td>{v['unique_images']} / {v['unique_questions']} / {v['unique_datasets']}</td>"
            f"<td>chart={ent.get('chart_type', 0):.3f}, diff={ent.get('difficulty', 0):.3f}, q={ent.get('question_type', 0):.3f}</td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Split</th><th>N</th><th>Recompute</th><th>Readability</th><th>Render=Data</th>"
        "<th>Pixel Verify</th><th>Neg Control</th><th>Repeatability</th><th>Cells</th>"
        "<th>Duplicates</th><th>Unique Img/Q/Data</th><th>Normalized Entropy</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _render_coverage_matrix(val_report: dict[str, Any]) -> str:
    main_val = val_report.get("main")
    if not main_val:
        return "<p>No main validation data available.</p>"
    matrix = main_val["variation"].get("coverage_matrix", {})
    diffs = ("easy", "medium", "hard")
    rows = []
    for chart in ("bar", "hbar", "line", "pie"):
        c_row = matrix.get(chart, {})
        total_c = sum(c_row.get(d, 0) for d in diffs)
        rows.append(
            f"<tr><td><strong>{_esc(chart)}</strong></td>"
            + "".join(f"<td>{c_row.get(d, 0)}</td>" for d in diffs)
            + f"<td><strong>{total_c}</strong></td></tr>"
        )
    return (
        "<table><thead><tr><th>Chart Type</th><th>Easy</th><th>Medium</th><th>Hard</th><th>Total</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def _render_breakdown_tables(results: list[dict[str, Any]]) -> str:
    if not results:
        return "<p>No evaluation results found yet.</p>"
    sections: list[str] = []
    for res in results:
        badge = '<span class="badge sim">SIMULATED</span>' if res.get("simulated") else '<span class="badge real">LIVE API</span>'
        header = (
            f"<h3>{_esc(res['model'])} {badge} — Overall: "
            f"{_fmt_pct(res['accuracy'])} (95% CI {_fmt_ci(res['ci_95'])}, n={res['total']})</h3>"
        )
        blocks: list[str] = []
        for title, key in (
            ("By Chart Type", "by_chart_type"),
            ("By Difficulty", "by_difficulty"),
            ("By Question Type", "by_question_type"),
        ):
            grp = res.get(key, {})
            rows = "".join(
                f"<tr><td>{_esc(k)}</td><td>{v['correct']}/{v['n']}</td>"
                f"<td>{_fmt_pct(v['accuracy'])}</td><td>{_fmt_ci(v['ci_95'])}</td></tr>"
                for k, v in grp.items()
            )
            blocks.append(
                f"<div class='subtable'><h4>{title}</h4>"
                f"<table><thead><tr><th>Group</th><th>Correct/N</th><th>Accuracy</th><th>Wilson 95% CI</th></tr></thead>"
                f"<tbody>{rows}</tbody></table></div>"
            )
        sections.append(header + "<div class='grid-3'>" + "".join(blocks) + "</div>")
    return "".join(sections)


def _render_failure_mode_table(results: list[dict[str, Any]]) -> str:
    if not results:
        return "<p>No evaluation results found yet.</p>"
    blocks: list[str] = []
    for res in results:
        badge = '<span class="badge sim">SIMULATED</span>' if res.get("simulated") else ""
        fm = res.get("failure_modes", {})
        rows = "".join(
            f"<tr><td>{_esc(mode)}</td><td>{info['count']}</td>"
            f"<td>{info['pct_of_failures']:.1f}%</td><td>{info['pct_of_total']:.1f}%</td></tr>"
            for mode, info in fm.items()
        )
        blocks.append(
            f"<h3>{_esc(res['model'])} {badge}</h3>"
            f"<table><thead><tr><th>Failure Mode</th><th>Count</th><th>% of Failures</th><th>% of Total</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )
    return "".join(blocks)


def _render_ablation_table(ablation_results: list[dict[str, Any]]) -> str:
    if not ablation_results:
        return "<p>No ablation evaluation results found yet.</p>"
    blocks: list[str] = []
    for res in ablation_results:
        badge = '<span class="badge sim">SIMULATED</span>' if res.get("simulated") else ""
        effects = res.get("ablation_effects", {})
        order = ("baseline", "value_labels_on", "gridlines_off", "rotation_60", "distractor_line_on")
        rows = ""
        for variant in order:
            if variant not in effects:
                continue
            v = effects[variant]
            delta = f"{100.0 * v['delta_vs_baseline']:+.1f} pp"
            rows += (
                f"<tr><td><strong>{_esc(variant)}</strong></td><td>{v['correct']}/{v['n']}</td>"
                f"<td>{_fmt_pct(v['accuracy'])}</td><td>{_fmt_ci(v['ci_95'])}</td><td>{delta}</td></tr>"
            )
        blocks.append(
            f"<h3>{_esc(res['model'])} {badge} (Ablation Set, n={res['total']})</h3>"
            f"<table><thead><tr><th>Visual Factor</th><th>Correct/N</th><th>Accuracy</th><th>Wilson 95% CI</th><th>Delta vs Baseline</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )
    return "".join(blocks)


def _render_failure_examples(results: list[dict[str, Any]], base_dir: str, limit: int = 8) -> str:
    examples: list[tuple[str, bool, dict[str, Any]]] = []
    for res in results:
        for rec in res.get("records", []):
            if not rec.get("correct"):
                examples.append((res["model"], bool(res.get("simulated")), rec))
            if len(examples) >= limit:
                break
        if len(examples) >= limit:
            break

    if not examples:
        return "<p>No incorrect predictions recorded.</p>"

    cards: list[str] = []
    for model_name, sim, rec in examples[:limit]:
        uri = _img_data_uri(rec["image"], base_dir=base_dir)
        sim_note = " (SIMULATED)" if sim else ""
        cards.append(
            "<div class='example-card'>"
            + (f"<img src='{uri}' alt='{_esc(rec['id'])}' />" if uri else "")
            + "<div class='example-meta'>"
            f"<div class='pill'>{_esc(rec['chart_type'])} | {_esc(rec['difficulty'])} | {_esc(rec['question_type'])}</div>"
            f"<p><strong>Question:</strong> {_esc(rec['question'])}</p>"
            f"<p><strong>Correct Answer:</strong> <code>{_esc(rec['answer'])}</code> (tol={_esc(rec['tolerance'])})</p>"
            f"<p><strong>Model ({_esc(model_name)}{sim_note}):</strong> <code>{_esc(rec['raw_response'])}</code></p>"
            f"<p><strong>Failure Mode:</strong> <span class='badge warn'>{_esc(rec['failure_mode'])}</span></p>"
            "</div></div>"
        )
    return "<div class='examples-grid'>" + "".join(cards) + "</div>"


def generate_report(data_dir: str = "data", base_dir: str = ".") -> Path:
    """Generate a self-contained data/report.html combining validation and evaluation results."""
    data_path = Path(data_dir)
    val_file = data_path / "validation_report.json"
    val_report = json.loads(val_file.read_text(encoding="utf-8")) if val_file.exists() else {}
    main_results, ablation_results = _load_results(data_dir)

    findings = _headline_findings(val_report, main_results, ablation_results)
    findings_html = "".join(f"<li>{_esc(f)}</li>" for f in findings)
    has_sim = any(r.get("simulated") for r in main_results + ablation_results)
    sim_banner = (
        "<div class='banner-sim'><strong>Notice:</strong> Results labeled <code>SIMULATED</code> come from "
        "<code>mock-sim</code> for offline pipeline verification only and do not measure real AI model capability.</div>"
        if has_sim
        else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Visual Task Factory Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; line-height: 1.5; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  h1 {{ margin-top: 0; font-size: 1.9rem; border-bottom: 2px solid #cbd5e1; padding-bottom: 10px; }}
  h2 {{ margin-top: 32px; font-size: 1.35rem; color: #1e293b; border-left: 4px solid #2563eb; padding-left: 10px; }}
  h3 {{ margin-top: 20px; font-size: 1.1rem; }}
  h4 {{ margin: 0 0 8px 0; font-size: 0.95rem; color: #334155; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .banner-sim {{ background: #fef3c7; border: 1px solid #f59e0b; color: #92400e; padding: 12px 16px; border-radius: 6px; margin-bottom: 18px; }}
  .badge {{ display: inline-block; font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; vertical-align: middle; }}
  .badge.sim {{ background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; }}
  .badge.real {{ background: #dcfce7; color: #166534; border: 1px solid #22c55e; }}
  .badge.warn {{ background: #fee2e2; color: #991b1b; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }}
  .subtable {{ background: #f8fafc; padding: 10px; border-radius: 6px; border: 1px solid #e2e8f0; }}
  .examples-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  .example-card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }}
  .example-card img {{ width: 100%; height: auto; border-bottom: 1px solid #e2e8f0; display: block; }}
  .example-meta {{ padding: 12px 14px; font-size: 0.9rem; }}
  .example-meta p {{ margin: 6px 0; }}
  .pill {{ font-size: 0.78rem; color: #475569; font-weight: 600; text-transform: uppercase; margin-bottom: 6px; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 0.88em; }}
</style>
</head>
<body>
<div class="container">
  <h1>Visual Task Factory — Benchmark Validation &amp; Evaluation Report</h1>
  {sim_banner}

  <h2>1. Headline Findings</h2>
  <div class="card"><ul>{findings_html}</ul></div>

  <h2>2. Coverage Matrix</h2>
  <div class="card">{_render_coverage_matrix(val_report)}</div>

  <h2>3. Validation Evidence</h2>
  <div class="card">{_render_validation_table(val_report)}</div>

  <h2>4. Per-Model Accuracy (Wilson 95% CI)</h2>
  <div class="card">{_render_breakdown_tables(main_results)}</div>

  <h2>5. Failure Modes</h2>
  <div class="card">{_render_failure_mode_table(main_results)}</div>

  <h2>6. Visual Factor Ablation</h2>
  <div class="card">{_render_ablation_table(ablation_results)}</div>

  <h2>7. Failure Examples (up to 8)</h2>
  <div class="card">{_render_failure_examples(main_results or ablation_results, base_dir=base_dir, limit=8)}</div>
</div>
</body>
</html>
"""
    out_path = data_path / "report.html"
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
