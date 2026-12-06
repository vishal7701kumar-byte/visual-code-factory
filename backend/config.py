"""Environment loading, validation, and safe configuration helpers."""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

SUPPORTED_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-neon",
)

DEPRECATED_MODEL_PREFIXES = ("gemini-1.0", "gemini-1.5", "gemini-2.0", "gemini-2.5")

ALLOWED_IMAGE_MIME_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
        "image/bmp",
        "image/tiff",
    }
)

PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "your_gemini_api_key_here",
        "your-api-key-here",
        "replace_me",
        "changeme",
        "none",
        "null",
    }
)

logger = logging.getLogger("vtf.web")


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings loaded from environment variables and .env."""

    gemini_api_key: str
    gemini_model: str
    requested_model: str
    model_substituted: bool
    model_warnings: tuple[str, ...]
    gemini_timeout_seconds: float
    gemini_max_retries: int
    max_upload_bytes: int
    is_serverless: bool
    runtime_data_dir: Path
    upload_dir: Path
    history_file: Path

    @property
    def api_key_configured(self) -> bool:
        return bool(self.gemini_api_key) and self.gemini_api_key.strip().lower() not in PLACEHOLDER_KEYS


def resolve_model_name(requested: str | None) -> tuple[str, bool, list[str]]:
    """Validate requested Gemini model and substitute deprecated legacy models safely."""
    warnings: list[str] = []
    raw = (requested or "").strip() or DEFAULT_GEMINI_MODEL
    lowered = raw.lower()
    if any(lowered.startswith(prefix) for prefix in DEPRECATED_MODEL_PREFIXES):
        warnings.append(
            f"Requested model '{raw}' is deprecated; substituted '{DEFAULT_GEMINI_MODEL}'."
        )
        return DEFAULT_GEMINI_MODEL, True, warnings
    if raw not in SUPPORTED_GEMINI_MODELS:
        warnings.append(
            f"Model '{raw}' is outside the primary tested list {SUPPORTED_GEMINI_MODELS}; using as configured."
        )
    return raw, False, warnings


def _safe_float(name: str, default: float, min_val: float = 1.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val >= min_val else default
    except ValueError:
        return default


def _safe_int(name: str, default: int, min_val: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val >= min_val else default
    except ValueError:
        return default


def _is_serverless_env() -> bool:
    return bool(
        os.environ.get("VERCEL")
        or os.environ.get("VERCEL_ENV")
        or os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
    )


def _resolve_runtime_data_dir(base: Path, is_serverless: bool) -> Path:
    """Use /tmp/vtf_runtime on Vercel/read-only filesystems, else local base/data."""
    if is_serverless:
        tmp_dir = Path(tempfile.gettempdir()) / "vtf_runtime"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir

    local_data = base / "data"
    try:
        local_data.mkdir(parents=True, exist_ok=True)
        probe = local_data / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return local_data
    except OSError:
        tmp_dir = Path(tempfile.gettempdir()) / "vtf_runtime"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir


def load_settings(env_file: str | Path | None = None, base_dir: str | Path = ".") -> Settings:
    """Read OS env vars and .env cleanly without mutating process os.environ."""
    base = Path(base_dir)
    is_serverless = _is_serverless_env()
    runtime_data_dir = _resolve_runtime_data_dir(base, is_serverless)
    dotenv_path = Path(env_file) if env_file is not None else (base / ".env")
    file_vals: dict[str, str] = {}
    if dotenv_path.exists():
        file_vals = {k: (v or "") for k, v in dotenv_values(dotenv_path).items()}

    def _get(name: str) -> str:
        env_v = os.environ.get(name, "").strip()
        return env_v if env_v else file_vals.get(name, "").strip()

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    file_key = file_vals.get("GEMINI_API_KEY", "").strip()
    api_key = env_key if (env_key and env_key.lower() not in PLACEHOLDER_KEYS) else file_key

    requested_model = _get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    resolved_model, substituted, warnings = resolve_model_name(requested_model)

    def _get_float(name: str, default: float, min_val: float) -> float:
        raw = _get(name)
        if not raw:
            return default
        try:
            v = float(raw)
            return v if v >= min_val else default
        except ValueError:
            return default

    def _get_int(name: str, default: int, min_val: int) -> int:
        raw = _get(name)
        if not raw:
            return default
        try:
            v = int(raw)
            return v if v >= min_val else default
        except ValueError:
            return default

    default_max_upload = (4 * 1024 * 1024) if is_serverless else (10 * 1024 * 1024)

    return Settings(
        gemini_api_key=api_key,
        gemini_model=resolved_model,
        requested_model=requested_model,
        model_substituted=substituted,
        model_warnings=tuple(warnings),
        gemini_timeout_seconds=_get_float("GEMINI_TIMEOUT_SECONDS", 45.0, min_val=5.0),
        gemini_max_retries=_get_int("GEMINI_MAX_RETRIES", 3, min_val=0),
        max_upload_bytes=_get_int("MAX_UPLOAD_BYTES", default_max_upload, min_val=1024),
        is_serverless=is_serverless,
        runtime_data_dir=runtime_data_dir,
        upload_dir=runtime_data_dir / "web_uploads",
        history_file=runtime_data_dir / "web_history.json",
    )
