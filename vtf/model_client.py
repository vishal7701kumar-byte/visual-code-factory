"""Multimodal model client (Gemini, Anthropic, OpenAI, OpenRouter, and SIMULATED mock-sim)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Any


def parse_model_spec(model: str) -> tuple[str, str]:
    """Split 'provider:name' into (provider, name). Defaults mock-sim to ('mock-sim', 'default')."""
    if ":" in model:
        provider, name = model.split(":", 1)
        return provider.strip().lower(), name.strip()
    return model.strip().lower(), "default"


def is_simulated(model: str) -> bool:
    """Return True when the model identifier is the offline simulator."""
    provider, _ = parse_model_spec(model)
    return provider == "mock-sim"


def build_prompt(task: dict[str, Any]) -> str:
    """Construct concise model prompt without leaking ground truth."""
    parts = ["Reply with ONLY the final answer.", task["question"]]
    choices = task.get("choices")
    if choices:
        parts.append(f"Choices: {', '.join(choices)}")
    return "\n".join(parts)


def _post_json_with_retry(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_retries: int = 4,
    base_delay: float = 2.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or 500 <= exc.code < 600:
                if attempt < max_retries:
                    time.sleep(base_delay * (2**attempt))
                    continue
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
        except urllib.error.URLError as exc:
            if attempt < max_retries:
                time.sleep(base_delay * (2**attempt))
                continue
            raise RuntimeError(f"Network error calling {url}: {exc.reason}") from exc
    raise RuntimeError(f"Exhausted retries calling {url}")


def _simulate_mock_response(model: str, task: dict[str, Any]) -> str:
    """Deterministic SIMULATED model prediction for offline pipeline testing ONLY."""
    digest = hashlib.sha256(f"{model}|{task['id']}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))

    diff = task["difficulty"]
    base_acc = {"easy": 0.90, "medium": 0.72, "hard": 0.52}[diff]
    chart_adj = {"bar": 0.04, "hbar": 0.02, "line": -0.02, "pie": -0.05}.get(task["chart_type"], 0.0)

    style = task.get("style", {})
    if diff != "easy" and style.get("value_labels"):
        base_acc += 0.16
    if not style.get("gridlines", True) and task["chart_type"] != "pie":
        base_acc -= 0.08
    if int(style.get("label_rotation", 0)) >= 60:
        base_acc -= 0.07
    if style.get("distractor_line"):
        base_acc -= 0.10
    if style.get("pie_legend"):
        base_acc -= 0.05

    p_correct = max(0.20, min(0.96, base_acc + chart_adj))
    answer = task["answer"]
    if rng.random() < p_correct:
        if task["answer_type"] == "number" and task["question_type"] != "count_above_threshold":
            # Simulate realistic formatted output on easy, slight estimation noise on unlabeled
            tol = float(task.get("tolerance", 0))
            if tol > 0 and rng.random() < 0.35:
                est = int(round(float(answer) + rng.uniform(-0.6 * tol, 0.6 * tol)))
                return str(est)
            if answer >= 1000 and rng.random() < 0.25:
                return f"{answer:,}"
        return str(answer)

    # Simulate realistic failure modes
    data = task["data"]
    labels: list[str] = data["labels"]
    values: list[int] = data["values"]
    qtype = task["question_type"]
    ranked = [labels[i] for i in sorted(range(len(values)), key=lambda i: values[i], reverse=True)]

    if rng.random() < 0.06:
        return "Unable to determine from the chart."

    if task["answer_type"] == "label":
        if qtype == "max_category" and len(ranked) > 1 and rng.random() < 0.65:
            return ranked[1]
        if qtype == "min_category" and len(ranked) > 1 and rng.random() < 0.65:
            return ranked[-2]
        if qtype == "second_max" and len(ranked) > 2 and rng.random() < 0.70:
            return rng.choice([ranked[0], ranked[2]])
        others = [lbl for lbl in labels if lbl != answer]
        return rng.choice(others)

    if task["answer_type"] == "choice":
        choices = task["choices"]
        return [c for c in choices if c != answer][0]

    # Numeric failures
    if qtype == "count_above_threshold":
        delta = rng.choice([-1, 1]) if rng.random() < 0.75 else rng.choice([-2, 2])
        return str(max(0, int(answer) + delta))

    axis_max = float(data["axis_max"])
    tol = float(task.get("tolerance", 0))
    if rng.random() < 0.6:
        # Small error just outside tolerance
        mag = max(tol + 2.0, 0.08 * axis_max)
        wrong = max(0, int(round(float(answer) + rng.choice([-1, 1]) * mag)))
    else:
        # Large error (e.g., misreading scale / distractor line)
        mag = 0.28 * axis_max
        wrong = max(0, int(round(float(answer) + rng.choice([-1, 1]) * mag)))
    return str(wrong)


def ask_model(model: str, image_path: str, task: dict[str, Any]) -> tuple[str, float]:
    """Query a multimodal model (or SIMULATED mock-sim) and return (response_text, latency_sec)."""
    provider, model_name = parse_model_spec(model)
    t0 = time.perf_counter()

    if provider == "mock-sim":
        text = _simulate_mock_response(model, task)
        latency = round(time.perf_counter() - t0 + 0.015, 4)
        return text, latency

    with open(image_path, "rb") as f:
        b64_img = base64.b64encode(f.read()).decode("ascii")
    prompt = build_prompt(task)

    if provider == "gemini":
        from backend.gemini_service import get_gemini_service

        requested = None if model_name == "default" else model_name
        return get_gemini_service().ask_chart_text(
            image_path=image_path,
            prompt=prompt,
            model=requested,
        )

    elif provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("Missing ANTHROPIC_API_KEY environment variable.")
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": model_name,
            "max_tokens": 128,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": b64_img},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        resp = _post_json_with_retry(url, headers, payload)
        blocks = resp.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()

    elif provider in ("openai", "openrouter"):
        env_var = "OPENAI_API_KEY" if provider == "openai" else "OPENROUTER_API_KEY"
        api_key = os.environ.get(env_var)
        if not api_key:
            raise EnvironmentError(f"Missing {env_var} environment variable.")
        url = (
            "https://api.openai.com/v1/chat/completions"
            if provider == "openai"
            else "https://openrouter.ai/api/v1/chat/completions"
        )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        payload = {
            "model": model_name,
            "temperature": 0,
            "max_tokens": 128,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                    ],
                }
            ],
        }
        resp = _post_json_with_retry(url, headers, payload)
        text = str(resp.get("choices", [{}])[0].get("message", {}).get("content", "")).strip()

    else:
        raise ValueError(
            f"Unsupported provider '{provider}'. Expected gemini, anthropic, openai, openrouter, or mock-sim."
        )

    latency = round(time.perf_counter() - t0, 4)
    return text, latency
