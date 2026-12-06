"""Language-model access for the support assistant.

Order of resolution for every call:
  1. the committed response cache (experiments/llm_responses.json), so anyone can re-run
     the evaluation and get identical numbers without an API key;
  2. the Groq chat-completions API (open-weight Qwen model, temperature 0), when a
     GROQ_API_KEY is available in the environment or in a local, git-ignored .env file;
  3. otherwise None, and each caller falls back to its deterministic stub.

The API key is read from the environment only; it is never written to disk or logs.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
MODEL_OPTIONS = {"reasoning_effort": "none"}      # answer directly, no hidden reasoning tokens
CACHE_PATH = Path("experiments/llm_responses.json")
SEED = 42

_cache = None
usage = {"cache": 0, "groq": 0, "unavailable": 0}


def _load_dotenv(path=".env"):
    """Minimal .env reader: KEY=VALUE lines, values not echoed anywhere."""
    if not os.path.exists(path):
        return
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _api_key():
    _load_dotenv()
    return os.environ.get("GROQ_API_KEY") or None


def live_calls_enabled():
    """Live calls need a key and are switched off with LLM_MODE=offline."""
    return os.environ.get("LLM_MODE", "auto") != "offline" and _api_key() is not None


def backend_name():
    return f"Groq {MODEL}" if live_calls_enabled() else "response cache / deterministic stub"


def _load_cache():
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    return _cache


def _save_cache():
    CACHE_PATH.parent.mkdir(exist_ok=True)
    tmp = CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(_cache, indent=1, sort_keys=True, ensure_ascii=False))
    tmp.replace(CACHE_PATH)


def _key(messages, max_tokens):
    blob = json.dumps({"model": MODEL, "options": MODEL_OPTIONS, "messages": messages, "max_tokens": max_tokens},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _call_groq(messages, max_tokens, retries=10):
    headers = {"Authorization": f"Bearer {_api_key()}"}
    body = {"model": MODEL, "messages": messages, "temperature": 0, "seed": SEED,
            "max_completion_tokens": max_tokens, **MODEL_OPTIONS}
    delay = 2.0
    for attempt in range(retries):
        try:
            resp = httpx.post(GROQ_URL, headers=headers, json=body, timeout=60)
        except httpx.HTTPError:
            resp = None
        if resp is not None and resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
        if resp is not None and resp.status_code not in (429, 500, 502, 503, 504):
            raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:200]}")
        wait = float(resp.headers.get("retry-after", delay)) if resp is not None else delay
        time.sleep(min(wait, 60))
        delay *= 2
    raise RuntimeError("Groq API did not respond after retries")


def complete(messages, purpose, max_tokens=200):
    """Return the model's reply for a list of chat messages, or None if no backend is available."""
    cache = _load_cache()
    key = _key(messages, max_tokens)
    if key in cache:
        usage["cache"] += 1
        return cache[key]["response"]
    if not live_calls_enabled():
        usage["unavailable"] += 1
        return None
    text = _call_groq(messages, max_tokens)
    cache[key] = {"purpose": purpose, "model": MODEL, "response": text}
    _save_cache()
    usage["groq"] += 1
    return text


def parse_json_object(text):
    """Extract the first {...} object from a model reply; None if there is none or it is invalid."""
    if not text:
        return None
    start, depth = text.find("{"), 0
    if start < 0:
        return None
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:pos + 1])
                except json.JSONDecodeError:
                    return None
    return None


def load_prompt(name):
    return Path("prompts", name).read_text()
