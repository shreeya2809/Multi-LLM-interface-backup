import os
import re
import time
import asyncio
import httpx
from typing import Any

from adapters.registry import registry
from models import Message

# ── Shared HTTP client (connection reuse, no per-request TCP handshakes) ──────
_client: httpx.AsyncClient | None = None

def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=15.0)
    return _client

async def close_client() -> None:
    global _client
    if _client and not _client.is_closed:
        await _client.aclose()
        _client = None

# ── Simple TTL cache ──────────────────────────────────────────────────────────
_cache: dict[str, tuple[Any, float]] = {}

def _cache_get(key: str, ttl: float) -> Any | None:
    entry = _cache.get(key)
    if entry and (time.monotonic() - entry[1]) < ttl:
        return entry[0]
    return None

def _cache_set(key: str, value: Any) -> None:
    _cache[key] = (value, time.monotonic())

# ── Non-retryable HTTP status codes ──────────────────────────────────────────
_NO_RETRY_STATUSES = {401, 403, 422}
_RETRY_DELAYS = (0.5, 1.0)          # max ~1.5 s total wait vs old 6 s

# ── search_web ────────────────────────────────────────────────────────────────
async def search_web(query: str, max_results: int = 5) -> dict[str, Any]:
    """
    Search the web via Tavily. Results are cached for 10 minutes.
    Retries twice with short delays; skips retry on auth/validation errors.
    """
    cache_key = f"search:{query}:{max_results}"
    cached = _cache_get(cache_key, ttl=600)
    if cached is not None:
        return cached

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY environment variable is not set.")

    url = "https://api.tavily.com/search"
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "include_answer": False,
        "include_images": True,
        "max_results": max_results,
    }

    client = get_client()
    last_exc: Exception | None = None

    for attempt, delay in enumerate((*_RETRY_DELAYS, None)):
        try:
            response = await client.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            # Don't retry on client-side auth/validation errors
            if response.status_code in _NO_RETRY_STATUSES:
                response.raise_for_status()

            response.raise_for_status()
            data = response.json()

            result = {
                "results": [
                    {
                        "title": r.get("title", "No Title"),
                        "url": r.get("url", ""),
                        "content": r.get("content", "No Content"),
                    }
                    for r in data.get("results", [])
                ],
                "images": data.get("images", []),
            }
            _cache_set(cache_key, result)
            return result

        except httpx.HTTPStatusError as e:
            if e.response.status_code in _NO_RETRY_STATUSES:
                raise
            last_exc = e
        except httpx.HTTPError as e:
            last_exc = e

        if delay is not None:
            await asyncio.sleep(delay)

    print(f"search_web failed after retries: {last_exc}")
    return {"results": [], "images": []}


# ── Video detection (word-boundary regex, no false positives) ─────────────────
_VIDEO_PATTERN = re.compile(
    r"\b(video|youtube|tutorial|clip|reel|documentary|vlog|livestream|stream)\b",
    re.IGNORECASE,
)

def is_video_query(prompt: str) -> bool:
    """Returns True only when the prompt genuinely asks for video content."""
    return bool(_VIDEO_PATTERN.search(prompt))


# ── should_search_web ─────────────────────────────────────────────────────────
async def should_search_web(prompt: str) -> bool:
    """
    Fast router: returns True if the prompt needs live web data.
    Router decision is cached for 5 minutes.
    """
    cache_key = f"router:{prompt}"
    cached = _cache_get(cache_key, ttl=300)
    if cached is not None:
        return cached

    system_instruction = (
        "You are an intent classifier. Determine if the user's prompt strongly "
        "requires live, recent, or specifically obscure data from the internet.\n"
        "Return EXACTLY 'true' if the prompt contains words like 'news', 'latest', "
        "'today', 'current', 'recent', or asks for highly current events.\n"
        "Return EXACTLY 'false' if it is a general coding question, greeting, "
        "translation, creative writing, dictionary definition, or relies entirely "
        "on general or encyclopedic knowledge."
    )

    messages = [
        Message(role="system", content=system_instruction),
        Message(role="user", content=prompt),
    ]

    async def try_router(adapter_name: str, model_id: str) -> str | None:
        adapter = registry.get_adapter(adapter_name)
        if not adapter:
            return None
        output = ""
        try:
            async for event in adapter.stream(
                messages, model_id, "router_pane", temperature=0.0, max_tokens=20
            ):
                if event.type == "token":
                    output += event.data.token
                elif event.type == "final":
                    output = event.data.content
                    break
                elif event.type == "error":
                    raise Exception(event.data.message)
            return output
        except Exception as e:
            print(f"Smart router [{adapter_name}/{model_id}] failed: {e}")
            return None

    output = await try_router("groq", "llama-3.1-8b-instant")
    if output is None:
        print("Smart router falling back to Google adapter...")
        output = await try_router("google", "gemini-flash-latest")

    decision = bool(output and "true" in output.lower())
    _cache_set(cache_key, decision)
    return decision