"""Unit and API integration tests for the FastAPI + Gemini Web Studio."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx2
from fastapi import FastAPI
from PIL import Image

from backend.app import app as backend_app, create_app
from backend.config import DEFAULT_GEMINI_MODEL, load_settings, resolve_model_name
from backend.gemini_service import GeminiService, GeminiServiceError, validate_and_inspect_image
from backend.schemas import (
    ChartDiagramInfo,
    EvaluationPayload,
    GeneratedTasksPayload,
    ImageAnalysisPayload,
    QualityAssessment,
    SeriesPoint,
    VQAPayload,
    VisualElement,
    VisualTaskItem,
)
from vtf import model_client


def _make_png_bytes(size: tuple[int, int] = (240, 160), color: tuple[int, int, int] = (40, 120, 220)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    # Add a contrasting strip so image contrast is non-zero
    for x in range(10, min(80, size[0])):
        for y in range(10, min(60, size[1])):
            img.putpixel((x, y), (240, 240, 240))
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeGeminiService(GeminiService):
    """Deterministic fake Gemini service for testing FastAPI endpoints without live API calls."""

    def __init__(self) -> None:
        pass

    def probe_model(self) -> tuple[bool, str]:
        return True, "Verified fake probe"

    def analyze_image(self, image_bytes: bytes, mime_type: str):
        return (
            ImageAnalysisPayload(
                summary="Bar chart comparing two product categories.",
                image_type="chart",
                quality_assessment=QualityAssessment(clarity="high", issues=[], can_analyze=True),
                objects_and_elements=[
                    VisualElement(name="Bar A", category="bar", details="Height 80", location_hint="left")
                ],
                extracted_text=["Sales", "A", "B"],
                chart_or_diagram=ChartDiagramInfo(
                    detected=True,
                    chart_or_diagram_type="bar chart",
                    title="Sales",
                    axes_or_units="Units",
                    extracted_series=None if False else [],
                    extracted_values=[SeriesPoint(label="A", value="80"), SeriesPoint(label="B", value="40")],
                    relationships=["A is twice B"],
                    inconsistencies=[],
                ),
                uncertainties=[],
            ),
            0.12,
            DEFAULT_GEMINI_MODEL,
        )

    def generate_tasks(self, image_bytes: bytes, mime_type: str, *, count: int = 4, difficulty: str = "mixed", categories=None):
        items = [
            VisualTaskItem(
                task_id=f"vt_{i+1}",
                category="chart_interpretation",
                difficulty="medium",
                question=f"Which bar is tallest in test task {i+1}?",
                expected_answer="A",
                answer_type="short_text",
                choices=[],
                grounding_evidence="Bar A reaches 80 while B reaches 40.",
                confidence="high",
            )
            for i in range(count)
        ]
        return (
            GeneratedTasksPayload(image_context="Synthetic bar chart", tasks=items),
            0.15,
            DEFAULT_GEMINI_MODEL,
        )

    def answer_question(self, image_bytes: bytes, mime_type: str, question: str):
        return (
            VQAPayload(
                answer="A",
                reasoning_steps=["Observed bar A at 80", "Observed bar B at 40"],
                evidence_from_image=["Bar A is taller than Bar B"],
                confidence="high",
                is_ambiguous=False,
            ),
            0.11,
            DEFAULT_GEMINI_MODEL,
        )

    def evaluate_answer(self, image_bytes: bytes, mime_type: str, *, question: str, expected_answer: str, model_response: str):
        is_exact = model_response.strip().lower() == expected_answer.strip().lower()
        return (
            EvaluationPayload(
                evaluation_result="correct" if is_exact else "incorrect",
                score=1.0 if is_exact else 0.0,
                explanation="Matches expected answer and chart evidence." if is_exact else "Does not match chart.",
                missing_details=[] if is_exact else ["Correct category label A"],
                evidence_from_image=["Bar A is at 80"],
                confidence="high",
            ),
            0.09,
            DEFAULT_GEMINI_MODEL,
        )


class TestWebAndGeminiIntegration(unittest.TestCase):
    def test_model_resolution_and_missing_api_key(self) -> None:
        resolved, sub, warnings = resolve_model_name("gemini-2.5-flash")
        self.assertTrue(sub)
        self.assertEqual(resolved, DEFAULT_GEMINI_MODEL)
        self.assertTrue(warnings)

        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("GEMINI_API_KEY=your_gemini_api_key_here\nGEMINI_MODEL=gemini-3.8-flash\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GEMINI_MODEL": ""}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                os.environ.pop("GEMINI_MODEL", None)
                settings = load_settings(env_file=env_path, base_dir=td)
                self.assertFalse(settings.api_key_configured)
                svc = GeminiService(settings=settings)
                with self.assertRaises(GeminiServiceError) as ctx:
                    svc.analyze_image(_make_png_bytes(), "image/png")
                self.assertEqual(ctx.exception.status_code, 503)
                self.assertEqual(ctx.exception.error_code, "api_key_missing")

    def test_image_validation_limits_and_quality_hints(self) -> None:
        with self.assertRaises(GeminiServiceError) as ctx_bad:
            validate_and_inspect_image(b"not-an-image", max_bytes=1024 * 1024)
        self.assertEqual(ctx_bad.exception.status_code, 400)

        png_bytes = _make_png_bytes((60, 60))
        with self.assertRaises(GeminiServiceError) as ctx_big:
            validate_and_inspect_image(png_bytes, max_bytes=10)
        self.assertEqual(ctx_big.exception.status_code, 413)

        info = validate_and_inspect_image(png_bytes, max_bytes=1024 * 1024)
        self.assertEqual(info["mime_type"], "image/png")
        self.assertTrue(any("Low resolution" in h for h in info["quality_hints"]))

    def test_fastapi_endpoints_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Copy frontend files so index + static routes work in isolated test root
            shutil.copytree("frontend", root / "frontend")
            app = create_app(base_dir=root, service=_FakeGeminiService())

            async def _exercise() -> None:
                async with httpx2.AsyncClient(
                    transport=httpx2.ASGITransport(app=app),
                    base_url="http://testserver",
                ) as client:
                    r_index = await client.get("/")
                    self.assertEqual(r_index.status_code, 200)
                    self.assertIn("Visual Code Factory", r_index.text)

                    r_static = await client.get("/static/app.js")
                    self.assertEqual(r_static.status_code, 200)
                    self.assertEqual(r_static.headers.get("cache-control"), "no-store")
                    self.assertIn("AbortController", r_static.text)
                    self.assertIn("retryAlertBtn", r_index.text)
                    self.assertIn("cancelRequestBtn", r_index.text)

                    r_health = await client.get("/api/health?probe=true")
                    self.assertEqual(r_health.status_code, 200)
                    self.assertTrue(r_health.json()["live_probe_ok"])

                    # Upload invalid format
                    r_bad_up = await client.post(
                        "/api/images/upload",
                        files={"file": ("bad.txt", b"hello world", "text/plain")},
                    )
                    self.assertEqual(r_bad_up.status_code, 400)

                    # Upload valid PNG
                    png_bytes = _make_png_bytes()
                    r_up = await client.post(
                        "/api/images/upload",
                        files={"file": ("chart.png", png_bytes, "image/png")},
                    )
                    self.assertEqual(r_up.status_code, 200)
                    img_id = r_up.json()["image_id"]

                    # Analyze
                    r_an = await client.post("/api/analyze", json={"image_id": img_id})
                    self.assertEqual(r_an.status_code, 200)
                    self.assertEqual(r_an.json()["analysis"]["image_type"], "chart")

                    # Generate tasks
                    r_gen = await client.post(
                        "/api/tasks/generate",
                        json={"image_id": img_id, "count": 3, "difficulty": "medium"},
                    )
                    self.assertEqual(r_gen.status_code, 200)
                    self.assertEqual(len(r_gen.json()["tasks"]), 3)

                    # VQA
                    r_vqa = await client.post(
                        "/api/vqa",
                        json={"image_id": img_id, "question": "Which bar is tallest?"},
                    )
                    self.assertEqual(r_vqa.status_code, 200)
                    self.assertEqual(r_vqa.json()["result"]["answer"], "A")

                    # Evaluate (AI-answered + manual wrong)
                    r_ev1 = await client.post(
                        "/api/evaluate",
                        json={
                            "image_id": img_id,
                            "question": "Which bar is tallest?",
                            "expected_answer": "A",
                            "use_ai_answer": True,
                        },
                    )
                    self.assertEqual(r_ev1.status_code, 200)
                    self.assertEqual(r_ev1.json()["evaluation_result"], "correct")
                    self.assertEqual(r_ev1.json()["score"], 1.0)

                    r_ev2 = await client.post(
                        "/api/evaluate",
                        json={
                            "image_id": img_id,
                            "question": "Which bar is tallest?",
                            "expected_answer": "A",
                            "model_response": "B",
                            "use_ai_answer": False,
                        },
                    )
                    self.assertEqual(r_ev2.status_code, 200)
                    self.assertEqual(r_ev2.json()["evaluation_result"], "incorrect")
                    eval_id_2 = r_ev2.json()["id"]

                    # History
                    r_hist = await client.get("/api/history")
                    self.assertEqual(r_hist.status_code, 200)
                    self.assertEqual(r_hist.json()["total"], 2)
                    self.assertEqual(r_hist.json()["average_score"], 0.5)

                    # Delete one history record
                    r_del = await client.delete(f"/api/history/{eval_id_2}")
                    self.assertEqual(r_del.status_code, 200)
                    r_hist_after = await client.get("/api/history")
                    self.assertEqual(r_hist_after.json()["total"], 1)

            asyncio.run(_exercise())

    def test_vtf_model_client_delegates_to_centralized_gemini_service(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "sample.png"
            img_path.write_bytes(_make_png_bytes())
            task = {"question": "What is shown?", "choices": None}
            fake_svc = mock.MagicMock()
            fake_svc.ask_chart_text.return_value = ("42", 0.05)
            with mock.patch("backend.gemini_service.get_gemini_service", return_value=fake_svc):
                ans, lat = model_client.ask_model("gemini:gemini-3.8-flash", str(img_path), task)
            self.assertEqual(ans, "42")
            self.assertEqual(lat, 0.05)
            fake_svc.ask_chart_text.assert_called_once()

    def test_main_exposes_single_fastapi_app_entrypoint(self) -> None:
        from main import app as main_app

        self.assertIsInstance(main_app, FastAPI)
        self.assertIs(main_app, backend_app)
        route_paths = {getattr(r, "path", None) for r in main_app.routes}
        for expected_path in ("/docs", "/api/analyze", "/api/tasks/generate", "/api/vqa", "/api/evaluate"):
            self.assertIn(expected_path, route_paths)

    def test_vercel_readonly_filesystem_and_lazy_matplotlib_import(self) -> None:
        # Verify importing main:app does NOT load matplotlib/numpy during serverless cold start
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import sys, main; print('matplotlib' in sys.modules, 'numpy' in sys.modules)",
            ],
            text=True,
        ).strip()
        self.assertEqual(out, "False False")

        # Verify vercel.json & .vercelignore structure
        vcfg = json.loads(Path("vercel.json").read_text(encoding="utf-8"))
        self.assertIn("main.py", vcfg.get("functions", {}))
        vignore = Path(".vercelignore").read_text(encoding="utf-8")
        self.assertIn(".env", vignore)
        self.assertIn("venv", vignore)

        # Simulate Vercel read-only /var/task/data filesystem
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree("frontend", root / "frontend")
            orig_mkdir = Path.mkdir

            def ro_mkdir(path_self: Path, *args, **kwargs):
                if path_self == root / "data" or (root / "data") in path_self.parents:
                    raise OSError(30, "Read-only file system", str(path_self))
                return orig_mkdir(path_self, *args, **kwargs)

            with mock.patch.dict(os.environ, {"VERCEL": "1"}, clear=False):
                with mock.patch.object(Path, "mkdir", ro_mkdir):
                    app = create_app(base_dir=root, service=_FakeGeminiService())

                    async def _smoke() -> None:
                        async with httpx2.AsyncClient(
                            transport=httpx2.ASGITransport(app=app),
                            base_url="http://testserver",
                        ) as client:
                            self.assertEqual((await client.get("/")).status_code, 200)
                            self.assertEqual((await client.get("/docs")).status_code, 200)
                            h = await client.get("/api/health")
                            self.assertEqual(h.status_code, 200)
                            self.assertEqual(h.json()["max_upload_bytes"], 4 * 1024 * 1024)
                            up = await client.post(
                                "/api/images/upload",
                                files={"file": ("chart.png", _make_png_bytes(), "image/png")},
                            )
                            self.assertEqual(up.status_code, 200)
                            an = await client.post("/api/analyze", json={"image_id": up.json()["image_id"]})
                            self.assertEqual(an.status_code, 200)

                    asyncio.run(_smoke())


if __name__ == "__main__":
    unittest.main()
