"""Ollama REST client tuned for local Qwen3.5-0.8B inference."""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL

T = TypeVar("T", bound=BaseModel)

THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_think(text: str) -> str:
    return THINK_TAG_RE.sub("", text).strip()


def check_ollama_health() -> tuple[bool, str]:
    """Check if Ollama server is running and the configured model is available."""
    try:
        resp = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        if any(OLLAMA_MODEL in m for m in models):
            return True, f"Connected ({OLLAMA_MODEL})"
        return False, f"Ollama is running, but model '{OLLAMA_MODEL}' was not found. Run: ollama pull {OLLAMA_MODEL}"
    except Exception as exc:
        return False, f"Cannot connect to Ollama at {OLLAMA_BASE_URL}: {exc}"


def chat(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    num_ctx: int = 4096,
    timeout: float = 120.0,
) -> str:
    """Send a chat completion request to Ollama and return cleaned text."""
    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    }
    resp = httpx.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    content = resp.json().get("message", {}).get("content", "")
    return _strip_think(content)


def chat_structured(
    system_prompt: str,
    user_prompt: str,
    schema_model: type[T],
    temperature: float = 0.1,
    num_ctx: int = 4096,
    timeout: float = 120.0,
) -> T:
    """Request JSON output conforming to a Pydantic schema from Ollama."""
    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
        "format": schema_model.model_json_schema(),
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    }
    resp = httpx.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    raw = _strip_think(resp.json().get("message", {}).get("content", ""))
    data = json.loads(raw)
    return schema_model.model_validate(data)
