"""FastAPI application for Visual Code Factory Gemini Web Studio."""

from __future__ import annotations

import json
import logging
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import ALLOWED_IMAGE_MIME_TYPES, SUPPORTED_GEMINI_MODELS, load_settings
from .gemini_service import GeminiService, GeminiServiceError, validate_and_inspect_image
from .schemas import (
    AnalyzeImageRequest,
    AnalyzeImageResponse,
    EvaluateAnswerRequest,
    EvaluationRecord,
    GenerateTasksRequest,
    GenerateTasksResponse,
    HealthResponse,
    HistoryResponse,
    ImageUploadResponse,
    VQARequest,
    VQAResponse,
)
from .storage import WebStorage

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _configure_logging(runtime_data_dir: Path, is_serverless: bool) -> None:
    """Attach safe console (and local file) logging for vtf.* without exposing secrets."""
    vtf_logger = logging.getLogger("vtf")
    vtf_logger.setLevel(logging.INFO)
    if vtf_logger.handlers:
        return
    fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    vtf_logger.addHandler(sh)
    if not is_serverless:
        try:
            runtime_data_dir.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(runtime_data_dir / "web_server.log", encoding="utf-8")
            fh.setFormatter(fmt)
            vtf_logger.addHandler(fh)
        except OSError:
            pass


def create_app(
    base_dir: str | Path = BASE_DIR,
    service: GeminiService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI app with dependency-injectable service and storage."""
    root = Path(base_dir)
    frontend_dir = root / "frontend"
    settings = load_settings(base_dir=root)
    _configure_logging(settings.runtime_data_dir, settings.is_serverless)
    storage = WebStorage(settings.upload_dir, settings.history_file)
    gemini = service or GeminiService(base_dir=root)

    app = FastAPI(
        title="Visual Code Factory — Gemini Visual Studio",
        description="Multimodal image understanding, grounded task generation, VQA, and evaluation.",
        version="1.0.0",
    )
    app.state.base_dir = root
    app.state.storage = storage
    app.state.gemini = gemini

    @app.middleware("http")
    async def _no_cache_frontend(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(GeminiServiceError)
    async def _gemini_error_handler(_request: Request, exc: GeminiServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
        )

    def _load_image_record(image_id: str) -> tuple[dict[str, Any], bytes]:
        meta = storage.get_image_meta(image_id)
        if not meta:
            raise HTTPException(status_code=404, detail=f"Image '{image_id}' not found.")
        img_path = storage.upload_dir / meta["stored_name"]
        if not img_path.exists():
            raise HTTPException(status_code=404, detail="Stored image file is missing.")
        return meta, img_path.read_bytes()

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(frontend_dir / "index.html")

    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/api/health", response_model=HealthResponse)
    def health(probe: bool = Query(default=False)) -> HealthResponse:
        live_settings = load_settings(base_dir=root)
        probe_ok = None
        probe_msg = None
        if probe:
            probe_ok, probe_msg = gemini.probe_model()
        return HealthResponse(
            status="ok" if live_settings.api_key_configured else "needs_api_key",
            api_key_configured=live_settings.api_key_configured,
            model=live_settings.gemini_model,
            requested_model=live_settings.requested_model,
            model_substituted=live_settings.model_substituted,
            supported_models=list(SUPPORTED_GEMINI_MODELS),
            warnings=list(live_settings.model_warnings),
            max_upload_bytes=live_settings.max_upload_bytes,
            allowed_mime_types=sorted(ALLOWED_IMAGE_MIME_TYPES),
            live_probe_ok=probe_ok,
            live_probe_message=probe_msg,
        )

    @app.post("/api/images/upload", response_model=ImageUploadResponse)
    async def upload_image(file: UploadFile = File(...)) -> ImageUploadResponse:
        live_settings = load_settings(base_dir=root)
        raw_bytes = await file.read(live_settings.max_upload_bytes + 1)
        info = validate_and_inspect_image(raw_bytes, live_settings.max_upload_bytes)

        image_id = uuid.uuid4().hex[:12]
        stored_name = f"{image_id}{info['ext']}"
        storage.upload_dir.mkdir(parents=True, exist_ok=True)
        (storage.upload_dir / stored_name).write_bytes(raw_bytes)

        safe_name = Path(file.filename or f"upload{info['ext']}").name
        record = {
            "image_id": image_id,
            "filename": safe_name,
            "stored_name": stored_name,
            "mime_type": info["mime_type"],
            "width": info["width"],
            "height": info["height"],
            "size_bytes": info["size_bytes"],
            "quality_hints": info["quality_hints"],
            "preview_url": f"/api/images/{image_id}",
            "created_at": _utc_now_iso(),
        }
        storage.save_image_meta(record)
        return ImageUploadResponse(**record)

    @app.get("/api/images", response_model=list[ImageUploadResponse])
    def list_images() -> list[ImageUploadResponse]:
        return [ImageUploadResponse(**m) for m in storage.list_images()]

    @app.get("/api/images/{image_id}")
    def get_image(image_id: str) -> FileResponse:
        meta = storage.get_image_meta(image_id)
        if not meta:
            raise HTTPException(status_code=404, detail="Image not found.")
        img_path = storage.upload_dir / meta["stored_name"]
        if not img_path.exists():
            raise HTTPException(status_code=404, detail="Image file not found.")
        return FileResponse(img_path, media_type=meta["mime_type"], filename=meta["filename"])

    @app.post("/api/analyze", response_model=AnalyzeImageResponse)
    def analyze_image(req: AnalyzeImageRequest) -> AnalyzeImageResponse:
        meta, raw_bytes = _load_image_record(req.image_id)
        analysis, latency, model_name = gemini.analyze_image(raw_bytes, meta["mime_type"])
        return AnalyzeImageResponse(
            image_id=req.image_id,
            model_used=model_name,
            latency_sec=latency,
            analysis=analysis,
        )

    @app.post("/api/tasks/generate", response_model=GenerateTasksResponse)
    def generate_tasks(req: GenerateTasksRequest) -> GenerateTasksResponse:
        meta, raw_bytes = _load_image_record(req.image_id)
        payload, latency, model_name = gemini.generate_tasks(
            raw_bytes,
            meta["mime_type"],
            count=req.count,
            difficulty=req.difficulty,
            categories=list(req.categories),
        )
        return GenerateTasksResponse(
            image_id=req.image_id,
            model_used=model_name,
            latency_sec=latency,
            image_context=payload.image_context,
            tasks=payload.tasks,
        )

    @app.post("/api/vqa", response_model=VQAResponse)
    def visual_qa(req: VQARequest) -> VQAResponse:
        meta, raw_bytes = _load_image_record(req.image_id)
        result, latency, model_name = gemini.answer_question(raw_bytes, meta["mime_type"], req.question)
        return VQAResponse(
            image_id=req.image_id,
            question=req.question,
            model_used=model_name,
            latency_sec=latency,
            result=result,
        )

    @app.post("/api/evaluate", response_model=EvaluationRecord)
    def evaluate_answer(req: EvaluateAnswerRequest) -> EvaluationRecord:
        meta, raw_bytes = _load_image_record(req.image_id)
        total_latency = 0.0
        candidate = (req.model_response or "").strip()

        if req.use_ai_answer or not candidate:
            vqa_res, vqa_lat, _ = gemini.answer_question(raw_bytes, meta["mime_type"], req.question)
            candidate = vqa_res.answer
            total_latency += vqa_lat

        eval_payload, eval_lat, model_name = gemini.evaluate_answer(
            raw_bytes,
            meta["mime_type"],
            question=req.question,
            expected_answer=req.expected_answer,
            model_response=candidate,
        )
        total_latency = round(total_latency + eval_lat, 4)

        rec = EvaluationRecord(
            id=f"eval_{uuid.uuid4().hex[:10]}",
            image_id=req.image_id,
            image_filename=meta["filename"],
            preview_url=meta["preview_url"],
            question=req.question,
            expected_answer=req.expected_answer,
            model_response=candidate,
            evaluation_result=eval_payload.evaluation_result,
            score=eval_payload.score,
            explanation=eval_payload.explanation,
            missing_details=eval_payload.missing_details,
            evidence_from_image=eval_payload.evidence_from_image,
            confidence=eval_payload.confidence,
            model_used=model_name,
            latency_sec=total_latency,
            created_at=_utc_now_iso(),
        )
        storage.append_history(rec.model_dump())
        return rec

    @app.get("/api/history", response_model=HistoryResponse)
    def get_history() -> HistoryResponse:
        items = [EvaluationRecord(**r) for r in storage.list_history()]
        n = len(items)
        avg = round(sum(r.score for r in items) / n, 4) if n else 0.0
        counts = dict(Counter(r.evaluation_result for r in items))
        return HistoryResponse(total=n, average_score=avg, counts=counts, items=items)

    @app.delete("/api/history/{eval_id}")
    def delete_history(eval_id: str) -> dict[str, Any]:
        deleted = storage.delete_history_item(eval_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Evaluation record not found.")
        return {"deleted": eval_id}

    @app.delete("/api/history")
    def clear_history() -> dict[str, int]:
        cleared = storage.clear_history()
        return {"cleared": cleared}

    @app.get("/api/benchmark/summary")
    def benchmark_summary() -> dict[str, Any]:
        """Expose read-only status of the independent deterministic CLI benchmark."""
        val_path = root / "data" / "validation_report.json"
        if not val_path.exists():
            return {"available": False}
        data = json.loads(val_path.read_text(encoding="utf-8"))
        main = data.get("main", {})
        return {
            "available": True,
            "main_tasks": main.get("total_tasks", 0),
            "recompute_pct": main.get("answer_recompute_match_pct"),
            "pixel_pct": main.get("pixel_reverification_pct"),
            "neg_ctrl_pct": main.get("negative_control_detection_pct"),
            "covered_cells": main.get("variation", {}).get("covered_cells"),
        }

    return app


app = create_app()
