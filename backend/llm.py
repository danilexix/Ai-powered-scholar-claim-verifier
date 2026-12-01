"""Client for any OpenAI-compatible chat API (Groq by default) with automatic model fallback."""
import asyncio
import json
import re

import httpx

from . import config


class LLMError(Exception):
    pass


_working: str | None = None     # last model that answered
_dead: set[str] = set()         # models the provider says are gone
_discovered: list[str] | None = None

PREFER = ("llama-3", "gpt-oss", "qwen", "mistral", "deepseek", "gemma", "kimi", "glm", "nemotron")
SKIP = ("embed", "rerank", "guard", "safety", "reward", "vision", "-vl", "clip", "ocr", "parse", "retriev",
        "whisper", "tts", "asr", "diffusion", "flux", "stable", "translate", "audio", "speech", "image",
        "compound", "orpheus", "playai")


async def discover(client: httpx.AsyncClient, headers: dict) -> list[str]:
    """Ask the provider which models this key can use, keeping likely chat models, best first."""
    global _discovered
    if _discovered is not None:
        return _discovered
    try:
        r = await client.get(f"{config.LLM_BASE_URL}/models", headers=headers, timeout=30)
        ids = [m["id"] for m in r.json().get("data", [])]
    except (httpx.HTTPError, ValueError, KeyError):
        ids = []
    ids = [i for i in ids if not any(s in i.lower() for s in SKIP)]
    ids.sort(key=lambda i: (next((n for n, k in enumerate(PREFER) if k in i.lower()), 99),
                            0 if ("instruct" in i.lower() or "versatile" in i.lower()) else 1))
    _discovered = ids
    return ids


async def _try(client, url, headers, model, messages, max_tokens, temperature):
    """Returns (content, error_text). Raises LLMError only for a rejected key."""
    payload = {"model": model, "messages": messages,
               "max_tokens": max(max_tokens, config.LLM_MIN_TOKENS), "temperature": temperature}
    err = "unknown"
    for attempt in range(4):
        try:
            r = await client.post(url, json=payload, headers=headers, timeout=120)
        except httpx.HTTPError as e:
            err = f"{model}: network error ({type(e).__name__})"
            await asyncio.sleep(1.5 * (attempt + 1))
            continue
        code = r.status_code
        if code in (429, 500, 502, 503, 504):
            err = f"{model}: HTTP {code} (busy or rate limited)"
            try:
                wait = float(r.headers.get("retry-after", 2 * (attempt + 1)))
            except ValueError:
                wait = 2 * (attempt + 1)
            await asyncio.sleep(min(max(wait, 1), 20))
            continue
        if code in (401, 403):
            raise LLMError(f"The provider rejected the API key (HTTP {code}). Check LLM_API_KEY in .env.")
        body = r.text.lower()
        if code in (404, 410) or (code == 400 and any(w in body for w in ("decommission", "does not exist", "not found"))):
            _dead.add(model)
            return None, f"{model}: retired or unavailable (HTTP {code})"
        if code != 200:
            return None, f"{model}: HTTP {code} {r.text[:100]}"
        content = (r.json()["choices"][0]["message"].get("content") or "").strip()
        if not content:
            return None, f"{model}: empty reply"
        return content, ""
    return None, err


async def chat(client: httpx.AsyncClient, messages, max_tokens=500, temperature=0.1) -> str:
    if not config.LLM_API_KEY:
        raise LLMError("LLM_API_KEY is not set. Add it to the .env file and restart the server.")
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY.strip()}", "Accept": "application/json"}
    url = f"{config.LLM_BASE_URL}/chat/completions"
    tried, errors = set(), []

    async def run(models):
        global _working
        for m in models:
            if not m or m in _dead or m in tried:
                continue
            tried.add(m)
            content, err = await _try(client, url, headers, m, messages, max_tokens, temperature)
            if content:
                _working = m
                return content
            errors.append(err)
        return None

    out = await run([_working, config.LLM_MODEL, *config.FALLBACK_MODELS])
    if out:
        return out
    out = await run((await discover(client, headers))[:8])
    if out:
        return out
    raise LLMError("No model answered. Tried: " + " | ".join(errors[-4:]))


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply, tolerating code fences and <think> blocks."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))
