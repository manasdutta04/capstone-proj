"""Language-model access for the support assistant.

Two interchangeable backends, chosen with the LLM_BACKEND environment variable:
  - "groq" (default): the Groq chat-completions API serving an open-weight Qwen model at
    temperature 0; needs GROQ_API_KEY in the environment or in a local, git-ignored .env.
  - "local": Qwen 2.5 (0.5B instruct) run on CPU through Hugging Face transformers with
    greedy decoding (do_sample=False); free, no key, downloaded once (~1 GB) on first use.

Order of resolution for every call:
  1. the backend's response cache (experiments/llm_responses.json for Groq,
     experiments/llm_responses_local.json for the local model), so a re-run reproduces
     the same outputs without a key or a model download;
  2. a live call to the selected backend (switched off with LLM_MODE=offline);
  3. otherwise None, and each caller falls back to its deterministic stub.

The API key is read from the environment only; it is never written to disk or logs.
"""
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import httpx

BACKEND = os.environ.get("LLM_BACKEND", "groq").lower()
if BACKEND not in ("groq", "local"):
    raise ValueError(f"LLM_BACKEND must be 'groq' or 'local', not {BACKEND!r}")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

if BACKEND == "local":
    MODEL = LOCAL_MODEL
    MODEL_OPTIONS = {"do_sample": False}           # greedy decoding
    CACHE_PATH = Path("experiments/llm_responses_local.json")
else:
    MODEL = GROQ_MODEL
    MODEL_OPTIONS = {"reasoning_effort": "none"}   # answer directly, no hidden reasoning tokens
    CACHE_PATH = Path("experiments/llm_responses.json")
SEED = 42

_cache = None
usage = {"cache": 0, "groq": 0, "local": 0, "unavailable": 0}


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
    """Live calls are switched off with LLM_MODE=offline; the Groq backend also needs a key."""
    if os.environ.get("LLM_MODE", "auto") == "offline":
        return False
    return BACKEND == "local" or _api_key() is not None


def backend_name():
    if not live_calls_enabled():
        return "response cache / deterministic stub"
    return f"local {MODEL} (transformers, CPU)" if BACKEND == "local" else f"Groq {MODEL}"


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


@lru_cache(maxsize=1)
def _local_model():
    """Load the local model once; transformers downloads it on first use only."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL, dtype="auto")
    model.eval()
    return tokenizer, model


def _call_local(messages, max_tokens):
    """Greedy decoding with the chat template; returns only the newly generated text."""
    import torch
    tokenizer, model = _local_model()
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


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
    text = _call_local(messages, max_tokens) if BACKEND == "local" else _call_groq(messages, max_tokens)
    cache[key] = {"purpose": purpose, "model": MODEL, "response": text}
    _save_cache()
    usage[BACKEND] += 1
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
