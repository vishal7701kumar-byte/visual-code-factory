"""CLI and FastAPI ASGI entry point for Visual Task Factory."""

from __future__ import annotations

import argparse
from typing import Sequence

from backend.app import app as _backend_app

app = _backend_app


def main(argv: Sequence[str] | None = None) -> int:
    from vtf.vtf_cli import dispatch

    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Visual Task Factory: verified synthetic chart generation & AI evaluation",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate main benchmark dataset")
    p_gen.add_argument("--count", type=int, default=200)
    p_gen.add_argument("--seed", type=int, default=1000)
    p_gen.add_argument("--data-dir", default="data")

    p_abl = sub.add_parser("ablate", help="Generate controlled visual-factor ablation dataset")
    p_abl.add_argument("--groups", type=int, default=12)
    p_abl.add_argument("--seed", type=int, default=5000)
    p_abl.add_argument("--data-dir", default="data")

    p_val = sub.add_parser("validate", help="Run full validation suite on tasks.json and ablation.json")
    p_val.add_argument("--data-dir", default="data")

    p_eval = sub.add_parser("evaluate", help="Evaluate a multimodal model on tasks")
    p_eval.add_argument("--model", required=True, help="provider:name (e.g. gemini:..., mock-sim)")
    p_eval.add_argument("--sleep", type=float, default=4.0)
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument("--set", dest="dataset", choices=["main", "ablation"], default="main")
    p_eval.add_argument("--data-dir", default="data")

    p_man = sub.add_parser("manual", help="Export manual CSV + images for chat UI evaluation")
    p_man.add_argument("--limit", type=int, default=30)
    p_man.add_argument("--set", dest="dataset", choices=["main", "ablation"], default="main")
    p_man.add_argument("--data-dir", default="data")

    p_imp = sub.add_parser("import-answers", help="Import and score manual CSV answers")
    p_imp.add_argument("--model", required=True)
    p_imp.add_argument("--csv", required=True)
    p_imp.add_argument("--set", dest="dataset", choices=["main", "ablation"], default="main")
    p_imp.add_argument("--data-dir", default="data")

    p_exp = sub.add_parser("export", help="Export tasks to data/dataset.jsonl")
    p_exp.add_argument("--data-dir", default="data")

    p_rep = sub.add_parser("report", help="Generate self-contained data/report.html")
    p_rep.add_argument("--data-dir", default="data")

    p_demo = sub.add_parser("demo", help="Run generate, ablate, validate, mock-sim evaluate, and report")
    p_demo.add_argument("--count", type=int, default=200)
    p_demo.add_argument("--seed", type=int, default=1000)
    p_demo.add_argument("--groups", type=int, default=12)
    p_demo.add_argument("--data-dir", default="data")

    p_srv = sub.add_parser("serve", help="Start the FastAPI Gemini Web Studio server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")

    args = parser.parse_args(argv)
    return dispatch(args)


if __name__ == "__main__":
    raise SystemExit(main())
