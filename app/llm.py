"""One small wrapper for every LLM: generate(prompt, ...) -> str.

Switch models with environment variables (or the sidebar in the app):
    LLM_PROVIDER = none | gemini
    LLM_MODEL    = model name (defaults below)
    GEMINI_API_KEY

With LLM_PROVIDER=none the assistant runs fully offline using the rule-based
planner, so the prototype always works, even without a key or internet.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests


def _load_project_env() -> None:
    """Load simple KEY=value entries from the project-root .env without dependencies."""
    env_file = Path(__file__).resolve().parents[1] / ".env"
    try:
        lines = env_file.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if value[:1] == value[-1:] and value.startswith(("'", '"')):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


# Load the project-root .env for every entry point; .env.example is a template only.
_load_project_env()

DEFAULT_MODELS = {
    "gemini": "gemini-3.6-flash",
}


class LLMError(RuntimeError):
    pass


def current_provider() -> str:
    return os.getenv("LLM_PROVIDER", "none").lower()


def is_available(provider: str | None = None) -> bool:
    p = provider or current_provider()
    if p == "none":
        return False
    key = {"gemini": "GEMINI_API_KEY"}.get(p)
    return bool(key and os.getenv(key))


def generate(prompt: str, system: str = "", provider: str | None = None, model: str | None = None,
             json_mode: bool = False, temperature: float = 0.0, timeout: int | None = None) -> str:
    p = (provider or current_provider()).lower()
    m = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(p, "")
    timeout = timeout or int(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
    try:
        if p == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
            body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": temperature}}
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
            if json_mode:
                body["generationConfig"]["responseMimeType"] = "application/json"
            r = requests.post(
                url,
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json=body,
                timeout=timeout,
            )
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except requests.HTTPError as e:
        response = e.response
        if response is not None and response.status_code == 429:
            try:
                detail = response.json().get("error", {}).get("message", "")
            except (ValueError, AttributeError):
                detail = ""
            suffix = f": {detail}" if detail else ""
            raise LLMError(f"{p} rate limit or quota exceeded (HTTP 429){suffix}") from e
        raise LLMError(f"{p} request failed (HTTP {response.status_code if response is not None else 'error'})") from e
    except requests.ConnectionError as e:
        raise LLMError(f"{p} network connection failed; check internet, DNS, firewall, or proxy ({e})") from e
    except requests.Timeout as e:
        raise LLMError(f"{p} request timed out after {timeout}s ({e})") from e
    except (requests.RequestException, KeyError) as e:
        raise LLMError(f"{p} call failed: {e}") from e
    raise LLMError(f"Unknown provider '{p}'")


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (handles ```json fences)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise LLMError("No JSON object in reply")
    return json.loads(text[start:end + 1])
