"""Thread-safe local JSON storage for uploaded images and evaluation history."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


class WebStorage:
    """Persists uploaded image metadata and evaluation history safely on disk."""

    def __init__(self, upload_dir: Path, history_file: Path) -> None:
        self.upload_dir = upload_dir
        self.history_file = history_file
        self.index_file = upload_dir / "index.json"
        self._lock = threading.Lock()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.history_file.parent.mkdir(parents=True, exist_ok=True)

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return default

    def _write_json(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)

    def save_image_meta(self, meta: dict[str, Any]) -> None:
        with self._lock:
            index: dict[str, dict[str, Any]] = self._read_json(self.index_file, {})
            index[meta["image_id"]] = meta
            self._write_json(self.index_file, index)

    def get_image_meta(self, image_id: str) -> dict[str, Any] | None:
        with self._lock:
            index: dict[str, dict[str, Any]] = self._read_json(self.index_file, {})
            return index.get(image_id)

    def list_images(self) -> list[dict[str, Any]]:
        with self._lock:
            index: dict[str, dict[str, Any]] = self._read_json(self.index_file, {})
            items = list(index.values())
            items.sort(key=lambda item: item.get("created_at", ""), reverse=True)
            return items

    def append_history(self, record: dict[str, Any]) -> None:
        with self._lock:
            items: list[dict[str, Any]] = self._read_json(self.history_file, [])
            items.insert(0, record)
            self._write_json(self.history_file, items)

    def list_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_json(self.history_file, [])

    def delete_history_item(self, eval_id: str) -> bool:
        with self._lock:
            items: list[dict[str, Any]] = self._read_json(self.history_file, [])
            filtered = [r for r in items if r.get("id") != eval_id]
            if len(filtered) == len(items):
                return False
            self._write_json(self.history_file, filtered)
            return True

    def clear_history(self) -> int:
        with self._lock:
            items: list[dict[str, Any]] = self._read_json(self.history_file, [])
            count = len(items)
            self._write_json(self.history_file, [])
            return count
