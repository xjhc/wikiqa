"""Wikipedia retrieval backed by the live MediaWiki Action API.

Single capability: search (titles + snippets). The agent never fetches
article bodies — search results are its entire evidence channel.

Testing limitations
-------------------
* **Network dependency** — every call hits the live API, making tests slow
  (~200–500 ms each), flaky on network hiccups, and broken in air-gapped CI.
  Use an HTTP-level mock (e.g. ``respx`` for ``httpx``) with canned responses
  to avoid this.
* **Non-deterministic content** — Wikipedia articles change; exact-string
  assertions against snippets or extracts can break after unrelated edits.
* **Untestable error paths** — rate-limit retries and server-error handling in
  ``WikiClient._get`` cannot be exercised against the live API; they require
  mocked 429/5xx responses.
* **Rate limit risk at scale** — running many concurrent requests (as
  ``run_eval.py`` does) can exhaust Wikipedia's rate limits mid-run and
  contaminate results with 429 errors.
* **Result-count instability** — ``srlimit`` is an upper bound; the actual
  number of results varies with Wikipedia's index state, so
  ``len(results) == N`` assertions are unreliable.
"""

from __future__ import annotations

import asyncio
import random
import re

import httpx

API_URL = "https://en.wikipedia.org/w/api.php"
# Wikipedia's API etiquette requires a descriptive User-Agent.
USER_AGENT = "WikiQA-Eval/0.1 (local research project)"

_TAG_RE = re.compile(r"<[^>]+>")


class WikiClient:
    def __init__(self, max_concurrency: int = 3) -> None:
        self._http = httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT}, timeout=30.0, follow_redirects=True
        )
        # Be polite to the MediaWiki API regardless of how many agents run.
        self._sem = asyncio.Semaphore(max_concurrency)

    async def close(self) -> None:
        await self._http.aclose()

    async def _get(self, params: dict) -> httpx.Response:
        """GET with backoff on rate limits and transient server errors."""
        delay = 1.0
        for attempt in range(5):
            async with self._sem:
                resp = await self._http.get(API_URL, params=params)
            if resp.status_code not in (429, 500, 502, 503):
                resp.raise_for_status()
                return resp
            retry_after = resp.headers.get("retry-after")
            wait = float(retry_after) if retry_after else delay
            await asyncio.sleep(wait + random.uniform(0, 0.5))
            delay = min(delay * 2, 16)
        resp.raise_for_status()
        return resp

    async def search(self, query: str, limit: int = 8) -> str:
        resp = await self._get(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            },
        )
        hits = resp.json().get("query", {}).get("search", [])
        if not hits:
            return f"No Wikipedia results for query: {query!r}. Try different terms."
        lines = []
        for h in hits:
            snippet = _TAG_RE.sub("", h.get("snippet", ""))
            lines.append(f"- {h['title']}: {snippet}")
        return "\n".join(lines)

def search_wikipedia(query: str, limit: int = 8) -> str:
    """Search Wikipedia and return a newline-separated list of titles with snippets.

    Synchronous convenience wrapper around :meth:`WikiClient.search`.
    Creates a short-lived HTTP client, runs the query, and closes it.

    .. note::
        Uses :func:`asyncio.run`, which raises ``RuntimeError`` if an event
        loop is already running (pytest-asyncio, Jupyter, anyio).  In those
        environments call ``await WikiClient().search(query)`` directly.

    Args:
        query: Keywords or a short phrase to search for.
        limit: Maximum number of results to return (1–500, default 8).

    Returns:
        A string where each line is ``"- <Title>: <snippet>"``, or a
        message explaining that no results were found.
    """

    async def _run() -> str:
        wiki = WikiClient()
        try:
            return await wiki.search(query, limit=limit)
        finally:
            await wiki.close()

    return asyncio.run(_run())
