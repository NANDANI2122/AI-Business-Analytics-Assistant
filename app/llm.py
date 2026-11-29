"""One small wrapper for every LLM: generate(prompt, ...) -> str.

Switch models with environment variables (or the sidebar in the app):
    LLM_PROVIDER = none | gemini | openai | groq | anthropic | ollama
    LLM_MODEL    = model name (defaults below)
    GEMINI_API_KEY / OPENAI_API_KEY / GROQ_API_KEY / ANTHROPIC_API_KEY
    OLLAMA_URL   = http://localhost:11434  (local, free, data never leaves the machine)

With LLM_PROVIDER=none the assistant runs fully offline using the rule-based
planner, so the prototype always works, even without a key or internet.
"""
from __future__ import annotations

import json
import os
import re

import requests

DEFAULT_MODELS = {
    "gemini": "gemini-2.0-flash",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "anthropic": "claude-haiku-4-5",
    "ollama": "qwen2.5-coder:7b",
}


class LLMError(RuntimeError):
    pass


def current_provider() -> str:
    return os.getenv("LLM_PROVIDER", "none").lower()


def is_available(provider: str | None = None) -> bool:
    p = provider or current_provider()
    if p == "none":
        return False
    if p == "ollama":
        return True
    key = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY",
           "groq": "GROQ_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}.get(p)
    return bool(key and os.getenv(key))


def generate(prompt: str, system: str = "", provider: str | None = None, model: str | None = None,
             json_mode: bool = False, temperature: float = 0.0, timeout: int = 60) -> str:
    p = (provider or current_provider()).lower()
    m = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(p, "")
    try:
        if p == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
            body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": temperature}}
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
            if json_mode:
                body["generationConfig"]["responseMimeType"] = "application/json"
            r = requests.post(url, params={"key": os.environ["GEMINI_API_KEY"]}, json=body, timeout=timeout)
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        if p in ("openai", "groq"):
            base = "https://api.openai.com/v1" if p == "openai" else "https://api.groq.com/openai/v1"
            key = os.environ["OPENAI_API_KEY" if p == "openai" else "GROQ_API_KEY"]
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            body = {"model": m, "messages": msgs, "temperature": temperature}
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            r = requests.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                              json=body, timeout=timeout)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        if p == "anthropic":
            body = {"model": m, "max_tokens": 1500, "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}]}
            if system:
                body["system"] = system
            r = requests.post("https://api.anthropic.com/v1/messages", json=body, timeout=timeout,
                              headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                                       "anthropic-version": "2023-06-01"})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])
        if p == "ollama":
            url = os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat"
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            body = {"model": m, "messages": msgs, "stream": False, "options": {"temperature": temperature}}
            if json_mode:
                body["format"] = "json"
            r = requests.post(url, json=body, timeout=timeout * 3)
            r.raise_for_status()
            return r.json()["message"]["content"]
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
