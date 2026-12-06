"""Command dispatch handlers for main.py."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import evaluator, pipeline, report, validator


def dispatch(args: argparse.Namespace) -> int:
    cmd = args.command
    if cmd == "generate":
        tasks = pipeline.generate_dataset(count=args.count, base_seed=args.seed, data_dir=args.data_dir)
        print(f"Generated {len(tasks)} tasks -> {Path(args.data_dir) / 'tasks.json'}")
        return 0
    if cmd == "ablate":
        tasks = pipeline.generate_ablation(groups=args.groups, base_seed=args.seed, data_dir=args.data_dir)
        print(f"Generated {len(tasks)} ablation tasks ({args.groups} groups x 5) -> {Path(args.data_dir) / 'ablation.json'}")
        return 0
    if cmd == "validate":
        val_report = validator.validate_all(data_dir=args.data_dir)
        for name, res in val_report.items():
            v = res["variation"]
            print(
                f"[{name}] n={res['total_tasks']} | recompute={res['answer_recompute_match_pct']}% | "
                f"readability={res['readability_pass_pct']}% | render={res['render_matches_data_pct']}% | "
                f"pixel={res['pixel_reverification_pct']}% | neg_ctrl={res['negative_control_detection_pct']}% | "
                f"repeat={res['repeatability_pct']}% | cells={v['covered_cells']}/{v['total_possible_cells']} | "
                f"dups={v['duplicate_tasks']}"
            )
            if res["failures"]:
                raise RuntimeError(f"Validation failures in {name}: {res['failures'][:3]}")
        print(f"Saved validation report -> {Path(args.data_dir) / 'validation_report.json'}")
        return 0
    if cmd == "evaluate":
        res = evaluator.evaluate_model(
            model=args.model,
            sleep=args.sleep,
            limit=args.limit,
            dataset=args.dataset,
            data_dir=args.data_dir,
        )
        tag = " [SIMULATED]" if res["simulated"] else ""
        out_path = evaluator.results_path_for(args.model, dataset=args.dataset, data_dir=args.data_dir)
        print(
            f"Evaluated {res['model']}{tag} on {res['dataset']} ({res['total']} tasks): "
            f"accuracy={100*res['accuracy']:.1f}% (95% CI {100*res['ci_95'][0]:.1f}%-{100*res['ci_95'][1]:.1f}%) -> {out_path}"
        )
        return 0
    if cmd == "manual":
        csv_path, imgs_dir, count = evaluator.prepare_manual_pack(
            limit=args.limit,
            dataset=args.dataset,
            data_dir=args.data_dir,
        )
        print(f"Exported {count} manual tasks -> {csv_path} (images in {imgs_dir})")
        return 0
    if cmd == "import-answers":
        res = evaluator.import_manual_answers(
            model=args.model,
            csv_path=args.csv,
            dataset=args.dataset,
            data_dir=args.data_dir,
        )
        out_path = evaluator.results_path_for(args.model, dataset=args.dataset, data_dir=args.data_dir)
        print(
            f"Imported & scored {res['model']} ({res['total']} tasks): "
            f"accuracy={100*res['accuracy']:.1f}% -> {out_path}"
        )
        return 0
    if cmd == "export":
        out_path, count = evaluator.export_jsonl(data_dir=args.data_dir)
        print(f"Exported {count} records -> {out_path}")
        return 0
    if cmd == "report":
        out_path = report.generate_report(data_dir=args.data_dir)
        print(f"Generated self-contained report -> {out_path}")
        return 0
    if cmd == "demo":
        data_dir = args.data_dir
        # Clear any prior mock-sim result files so demo evaluates freshly on current seed
        for stale in (
            evaluator.results_path_for("mock-sim", dataset="main", data_dir=data_dir),
            evaluator.results_path_for("mock-sim", dataset="ablation", data_dir=data_dir),
        ):
            if stale.exists():
                stale.unlink()

        tasks = pipeline.generate_dataset(count=args.count, base_seed=args.seed, data_dir=data_dir)
        print(f"[1/5] Generated {len(tasks)} main tasks")
        ablation = pipeline.generate_ablation(groups=args.groups, base_seed=5000, data_dir=data_dir)
        print(f"[2/5] Generated {len(ablation)} ablation tasks ({args.groups} groups x 5)")
        val_report = validator.validate_all(data_dir=data_dir)
        for name, res in val_report.items():
            v = res["variation"]
            print(
                f"[3/5] Validated {name} (n={res['total_tasks']}): "
                f"recompute={res['answer_recompute_match_pct']}%, "
                f"readability={res['readability_pass_pct']}%, "
                f"render={res['render_matches_data_pct']}%, "
                f"pixel={res['pixel_reverification_pct']}%, "
                f"neg_ctrl={res['negative_control_detection_pct']}%, "
                f"repeat={res['repeatability_pct']}%, "
                f"cells={v['covered_cells']}/{v['total_possible_cells']}, "
                f"dups={v['duplicate_tasks']}"
            )
            if res["failures"]:
                raise RuntimeError(f"Validation failures in {name}: {res['failures'][:3]}")
        main_eval = evaluator.evaluate_model("mock-sim", sleep=0.0, dataset="main", data_dir=data_dir)
        abl_eval = evaluator.evaluate_model("mock-sim", sleep=0.0, dataset="ablation", data_dir=data_dir)
        print(
            f"[4/5] Evaluated mock-sim [SIMULATED]: main={100*main_eval['accuracy']:.1f}%, "
            f"ablation={100*abl_eval['accuracy']:.1f}%"
        )
        rep_path = report.generate_report(data_dir=data_dir)
        print(f"[5/5] Generated self-contained report -> {rep_path}")
        return 0
    if cmd == "serve":
        import uvicorn

        uvicorn.run("backend.app:app", host=args.host, port=args.port, reload=args.reload)
        return 0
    raise ValueError(f"Unknown command: {cmd}")
