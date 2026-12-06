"""Centralized Google Gemini AI service using the official google-genai Interactions API."""

from __future__ import annotations

import base64
import io
import json
import logging
import random
import time
import uuid
from pathlib import Path
from typing import Any, Type, TypeVar

from google import genai
from google.genai import types
from PIL import Image, ImageStat, UnidentifiedImageError
from pydantic import BaseModel, ValidationError

from .config import ALLOWED_IMAGE_MIME_TYPES, Settings, load_settings, resolve_model_name
from .schemas import (
    EvaluationPayload,
    GeneratedTasksPayload,
    ImageAnalysisPayload,
    VQAPayload,
)

TModel = TypeVar("TModel", bound=BaseModel)
logger = logging.getLogger("vtf.gemini")

FORMAT_TO_MIME = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
}

MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
}


class GeminiServiceError(Exception):
    """Sanitized service exception with HTTP status code and machine-readable code."""

    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        super().__init__(message)


def validate_and_inspect_image(raw_bytes: bytes, max_bytes: int) -> dict[str, Any]:
    """Validate uploaded bytes with Pillow, enforce size/format limits, and compute quality hints."""
    if not raw_bytes:
        raise GeminiServiceError(400, "empty_image", "Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise GeminiServiceError(
            413,
            "file_too_large",
            f"Image exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_verify:
            img_verify.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            mime_type = FORMAT_TO_MIME.get(fmt)
            if not mime_type or mime_type not in ALLOWED_IMAGE_MIME_TYPES:
                raise GeminiServiceError(
                    415,
                    "unsupported_image_format",
                    f"Unsupported image format '{fmt or 'unknown'}'. Allowed: PNG, JPEG, WEBP, GIF, BMP, TIFF.",
                )
            width, height = img.size
            gray = img.convert("L")
            stddev = float(ImageStat.Stat(gray).stddev[0])
    except GeminiServiceError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise GeminiServiceError(400, "invalid_image", "Uploaded file is not a valid image.") from exc

    quality_hints: list[str] = []
    if min(width, height) < 120:
        quality_hints.append(
            f"Low resolution ({width}x{height}px): small text or chart ticks may be difficult to read."
        )
    if stddev < 8.0:
        quality_hints.append("Very low visual contrast detected; details may be unclear or blank.")

    return {
        "mime_type": mime_type,
        "ext": MIME_TO_EXT[mime_type],
        "width": int(width),
        "height": int(height),
        "size_bytes": len(raw_bytes),
        "quality_hints": quality_hints,
    }


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_retryable(exc: Exception, status_code: int | None) -> bool:
    if status_code in (429, 500, 502, 503, 504):
        return True
    name = type(exc).__name__
    if name in ("RateLimitError", "InternalServerError", "APIConnectionError", "APITimeoutError", "ServerError"):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "rate limit", "resource_exhausted", "timed out", "temporarily unavailable"))


def _map_sdk_error(exc: Exception) -> GeminiServiceError:
    status_code = _extract_status_code(exc)
    name = type(exc).__name__
    raw_msg = str(exc)

    if status_code in (401, 403) or name in ("AuthenticationError", "PermissionDeniedError") or "api key" in raw_msg.lower():
        return GeminiServiceError(
            401,
            "invalid_api_key",
            "Gemini API key was rejected or lacks permission. Verify GEMINI_API_KEY in .env.",
        )
    if status_code == 429 or name == "RateLimitError" or "quota" in raw_msg.lower():
        return GeminiServiceError(
            429,
            "quota_or_rate_limit",
            "Gemini API rate limit or quota exceeded. Please wait briefly and try again.",
        )
    if name in ("APITimeoutError", "ContinuationInterruptedError") or "timeout" in raw_msg.lower():
        return GeminiServiceError(
            504,
            "gemini_timeout",
            "Gemini API request timed out before completing.",
        )
    if status_code == 404 or name == "NotFoundError":
        return GeminiServiceError(
            400,
            "model_not_found",
            "Configured Gemini model was not found or is unavailable for this API key.",
        )
    if status_code and 400 <= status_code < 500:
        return GeminiServiceError(
            400,
            "gemini_bad_request",
            "Gemini API rejected the request payload.",
        )
    return GeminiServiceError(
        502,
        "gemini_upstream_error",
        "Upstream Gemini API request failed temporarily.",
    )


def _extract_json_text(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class GeminiService:
    """Centralized multimodal Gemini client with retries, validation, and structured outputs."""

    def __init__(self, settings: Settings | None = None, base_dir: str | Path = ".") -> None:
        self._explicit_settings = settings
        self._base_dir = base_dir
        self.settings = settings or load_settings(base_dir=base_dir)

    def _active_settings(self) -> Settings:
        return self._explicit_settings if self._explicit_settings is not None else load_settings(base_dir=self._base_dir)

    def _create_client(self, settings: Settings) -> genai.Client:
        if not settings.api_key_configured:
            raise GeminiServiceError(
                503,
                "api_key_missing",
                "GEMINI_API_KEY is not configured. Add a valid key in .env or environment variables.",
            )
        return genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
                timeout=int(settings.gemini_timeout_seconds * 1000),
            ),
        )

    def probe_model(self) -> tuple[bool, str]:
        """Verify live Gemini API connectivity and model availability without exposing secrets."""
        settings = self._active_settings()
        try:
            client = self._create_client(settings)
            model_info = client.models.get(model=settings.gemini_model)
            name = getattr(model_info, "name", settings.gemini_model)
            return True, f"Verified live availability for {name}."
        except GeminiServiceError as exc:
            return False, exc.message
        except Exception as exc:
            mapped = _map_sdk_error(exc)
            logger.warning("Gemini model probe failed: code=%s", mapped.error_code)
            return False, mapped.message

    def _call_interaction(
        self,
        *,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
        system_instruction: str,
        response_schema: dict[str, Any] | None = None,
        model_override: str | None = None,
        max_output_tokens: int = 2048,
    ) -> tuple[str, float, str]:
        settings = self._active_settings()
        model_name, _, _ = resolve_model_name(model_override or settings.gemini_model)
        client = self._create_client(settings)
        b64_data = base64.b64encode(image_bytes).decode("ascii")

        kwargs: dict[str, Any] = {
            "model": model_name,
            "system_instruction": system_instruction,
            "input": [
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "data": b64_data,
                    "mime_type": mime_type,
                },
            ],
            "generation_config": {
                "thinking_level": "low",
                "max_output_tokens": max_output_tokens,
            },
            "store": False,
            "timeout": settings.gemini_timeout_seconds,
        }
        if response_schema is not None:
            kwargs["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": response_schema,
            }

        t0 = time.perf_counter()
        deadline = t0 + max(10.0, float(settings.gemini_timeout_seconds))
        last_exc: Exception | None = None
        for attempt in range(settings.gemini_max_retries + 1):
            remaining = deadline - time.perf_counter()
            if remaining <= 1.0:
                break
            try:
                per_call_timeout = min(float(settings.gemini_timeout_seconds), remaining)
                interaction = client.interactions.create(**{**kwargs, "timeout": per_call_timeout})
                text = getattr(interaction, "output_text", None) or ""
                if not text and getattr(interaction, "steps", None):
                    for step in reversed(interaction.steps):
                        if getattr(step, "type", None) == "model_output":
                            parts = getattr(step, "content", None) or []
                            text = "".join(getattr(p, "text", "") for p in parts if getattr(p, "text", None))
                            if text:
                                break
                latency = round(time.perf_counter() - t0, 4)
                logger.info(
                    "Gemini interaction ok model=%s latency=%.3fs chars=%d",
                    model_name,
                    latency,
                    len(text),
                )
                return text.strip(), latency, model_name
            except Exception as exc:
                last_exc = exc
                status_code = _extract_status_code(exc)
                delay = (1.5 * (2**attempt)) + random.uniform(0.0, 0.5)
                if attempt < settings.gemini_max_retries and _is_retryable(exc, status_code) and (time.perf_counter() + delay + 2.0 < deadline):
                    logger.warning(
                        "Gemini transient error (attempt %d/%d, status=%s), retrying in %.2fs",
                        attempt + 1,
                        settings.gemini_max_retries,
                        status_code,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                mapped = _map_sdk_error(exc)
                logger.error("Gemini interaction failed: code=%s status=%s", mapped.error_code, mapped.status_code)
                raise mapped from exc

        if last_exc is not None:
            raise _map_sdk_error(last_exc)
        raise GeminiServiceError(504, "gemini_timeout", "Gemini API request exceeded deadline.")

    def _call_structured(
        self,
        *,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
        system_instruction: str,
        schema_cls: Type[TModel],
        max_output_tokens: int = 2048,
    ) -> tuple[TModel, float, str]:
        raw_text, latency, model_name = self._call_interaction(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            system_instruction=system_instruction,
            response_schema=schema_cls.model_json_schema(),
            max_output_tokens=max_output_tokens,
        )
        cleaned = _extract_json_text(raw_text)
        try:
            parsed = schema_cls.model_validate_json(cleaned)
            return parsed, latency, model_name
        except (ValidationError, json.JSONDecodeError) as exc:
            logger.error("Structured JSON parse error from Gemini response: %s", type(exc).__name__)
            raise GeminiServiceError(
                502,
                "invalid_model_json",
                "Gemini returned malformed structured output that failed schema validation.",
            ) from exc

    def ask_chart_text(self, image_path: str, prompt: str, model: str | None = None) -> tuple[str, float]:
        """Lightweight multimodal text call used by vtf/model_client.py so no Gemini client code is duplicated."""
        p = Path(image_path)
        raw_bytes = p.read_bytes()
        info = validate_and_inspect_image(raw_bytes, max_bytes=20 * 1024 * 1024)
        text, latency, _ = self._call_interaction(
            prompt=prompt,
            image_bytes=raw_bytes,
            mime_type=info["mime_type"],
            system_instruction="Follow the user prompt precisely. Be concise and factual.",
            model_override=model,
            max_output_tokens=256,
        )
        return text, latency

    def analyze_image(self, image_bytes: bytes, mime_type: str) -> tuple[ImageAnalysisPayload, float, str]:
        """Perform comprehensive multimodal image, chart, and diagram understanding."""
        system_instruction = (
            "You are an expert multimodal visual analyst. Describe ONLY what is directly observable in the image. "
            "Never fabricate values, text, or objects. If details are blurry, occluded, or illegible, state that clearly "
            "in uncertainties and quality_assessment. If the image contains a chart, graph, or diagram, extract visible "
            "labels, values, relationships, and any visible inconsistencies (e.g. mismatched totals or distorted axes)."
        )
        prompt = (
            "Analyze this uploaded image thoroughly. Identify its type, assess image clarity/quality, list key objects "
            "or visual elements with locations, transcribe visible text/labels, and if a chart or diagram is present, "
            "extract its structure, values, relationships, and any inconsistencies."
        )
        return self._call_structured(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            system_instruction=system_instruction,
            schema_cls=ImageAnalysisPayload,
            max_output_tokens=2500,
        )

    def generate_tasks(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        count: int = 4,
        difficulty: str = "mixed",
        categories: list[str] | None = None,
    ) -> tuple[GeneratedTasksPayload, float, str]:
        """Generate diverse visual evaluation tasks strictly grounded in the uploaded image."""
        cat_text = (
            ", ".join(categories)
            if categories
            else (
                "object_identification, counting, spatial_reasoning, text_recognition, "
                "scene_understanding, chart_interpretation, visual_comparison, multi_step_reasoning"
            )
        )
        diff_text = (
            "a balanced mix of easy, medium, and hard"
            if difficulty == "mixed"
            else f"difficulty '{difficulty}'"
        )
        system_instruction = (
            "You are a benchmark designer creating grounded visual evaluation tasks. Every question MUST be directly "
            "answerable from the uploaded image without guessing or external assumptions. Keep expected_answer concise, "
            "accurate, and unambiguous. Cite exact visual grounding_evidence for each task. If the image lacks enough "
            "evidence for a category, skip that category and pick categories well-supported by the image."
        )
        prompt = (
            f"Generate exactly {count} distinct visual evaluation tasks grounded in this image using {diff_text}. "
            f"Draw from these relevant categories: {cat_text}. "
            "Provide unique short task_id strings (e.g. 'vt_1', 'vt_2'), clear questions, concise expected_answer values, "
            "answer_type, choices (non-empty list only if multiple_choice or yes_no), grounding_evidence, and confidence."
        )
        payload, latency, model_name = self._call_structured(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            system_instruction=system_instruction,
            schema_cls=GeneratedTasksPayload,
            max_output_tokens=2800,
        )
        # Ensure unique non-empty task IDs
        for idx, t in enumerate(payload.tasks):
            if not t.task_id.strip():
                t.task_id = f"vt_{idx + 1}_{uuid.uuid4().hex[:6]}"
        return payload, latency, model_name

    def answer_question(self, image_bytes: bytes, mime_type: str, question: str) -> tuple[VQAPayload, float, str]:
        """Answer a visual question with multi-step reasoning grounded in image observations."""
        system_instruction = (
            "You are a careful visual question answering assistant. Base every step of reasoning strictly on observable "
            "pixels in the image. If the image is ambiguous, cropped, low quality, or does not contain enough evidence "
            "to answer reliably, set confidence='insufficient_visual_evidence', is_ambiguous=true, and explain why "
            "without guessing or fabricating evidence."
        )
        prompt = (
            f"Answer the following question about the uploaded image using step-by-step visual reasoning:\n\n"
            f"Question: {question}"
        )
        return self._call_structured(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            system_instruction=system_instruction,
            schema_cls=VQAPayload,
            max_output_tokens=1600,
        )

    def evaluate_answer(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        question: str,
        expected_answer: str,
        model_response: str,
    ) -> tuple[EvaluationPayload, float, str]:
        """Evaluate a response against expected answer and observable image evidence."""
        system_instruction = (
            "You are an objective multimodal evaluation grader. Compare the candidate response against both the "
            "expected answer AND the actual uploaded image. Distinguish strictly between: "
            "'correct' (score 1.0, factually right and visually consistent), "
            "'partially_correct' (score between 0.25 and 0.75, captures main idea but misses key visual detail or precision), "
            "'incorrect' (score 0.0, contradicts expected answer or visual evidence), and "
            "'unverifiable' (score 0.0, image lacks sufficient clarity/evidence to confirm). "
            "Never fabricate visual evidence."
        )
        prompt = (
            f"Evaluate the response below using the image and expected answer.\n\n"
            f"Question: {question}\n"
            f"Expected Answer: {expected_answer}\n"
            f"Candidate Response: {model_response}"
        )
        return self._call_structured(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            system_instruction=system_instruction,
            schema_cls=EvaluationPayload,
            max_output_tokens=1600,
        )


_shared_service: GeminiService | None = None


def get_gemini_service() -> GeminiService:
    """Return the singleton centralized GeminiService instance."""
    global _shared_service
    if _shared_service is None:
        _shared_service = GeminiService()
    return _shared_service
