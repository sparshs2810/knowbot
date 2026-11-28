"""Live web search for chat, used only when the user asks for it ("search the web", "google it", typos included).

Search: Brave Search API when KB_BRAVE_API_KEY is set (whole web), otherwise Wikipedia's search API (no key).
Search-engine result pages (DuckDuckGo, Google, Bing) are never scraped: they block bots and their terms do not allow it.
Pages are fetched politely (robots.txt, short timeouts, size limit), read once for this answer, and NOT saved to the
knowledge base, so nobody's site gets copied into the local store.
"""
from __future__ import annotations

import concurrent.futures
import time
from urllib.parse import urlparse

import httpx

from . import vectorstore
from .config import BRAVE_API_KEY, USER_AGENT
from .connectors import WIKI_API, Http, _extract_html, _WIKI_DROP

_TIMEOUT = httpx.Timeout(8, connect=4)
_MAX_BYTES = 2_000_000
_robots = Http()  # only used for its robots.txt cache


def provider() -> str:
    return "brave" if BRAVE_API_KEY else "wikipedia"


def search(query: str, n: int = 6) -> list[dict]:
    """[{title, url, snippet}] from the configured provider."""
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=_TIMEOUT, follow_redirects=True) as c:
        if BRAVE_API_KEY:
            r = c.get("https://api.search.brave.com/res/v1/web/search", params={"q": query, "count": n, "safesearch": "moderate"},
                      headers={"X-Subscription-Token": BRAVE_API_KEY, "Accept": "application/json"})
            r.raise_for_status()
            return [{"title": x.get("title", ""), "url": x["url"], "snippet": x.get("description", "")}
                    for x in r.json().get("web", {}).get("results", [])[:n] if x.get("url")]
        r = c.get(WIKI_API, params={"action": "query", "list": "search", "srsearch": query, "srlimit": n, "format": "json",
                                    "formatversion": 2})
        r.raise_for_status()
        return [{"title": s["title"], "url": "https://en.wikipedia.org/wiki/" + s["title"].replace(" ", "_"), "snippet": ""}
                for s in r.json().get("query", {}).get("search", [])]


def _read(hit: dict) -> dict | None:
    """Fetches one result and returns {title, url, text}, or None if not allowed / unreadable."""
    url = hit["url"]
    try:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=_TIMEOUT, follow_redirects=True) as c:
            if "wikipedia.org/wiki/" in url:  # Wikipedia: use the API (plain text, allowed for bots)
                title = url.rsplit("/wiki/", 1)[-1].replace("_", " ")
                r = c.get(WIKI_API, params={"action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
                                            "redirects": 1, "format": "json", "formatversion": 2})
                pages = r.json().get("query", {}).get("pages", [])
                text = _WIKI_DROP.sub("", pages[0].get("extract", "")) if pages else ""
                return {"title": pages[0]["title"] if pages else title, "url": url, "text": text} if text else None
            if urlparse(url).scheme not in ("http", "https") or not _robots.allowed(url):
                return None
            with c.stream("GET", url) as r:
                if r.status_code >= 400 or "html" not in r.headers.get("content-type", ""):
                    return None
                raw = b""
                for part in r.iter_bytes():
                    raw += part
                    if len(raw) > _MAX_BYTES:
                        break
            title, text = _extract_html(raw.decode(r.encoding or "utf-8", errors="replace"), url)
            text = text if len(text) >= 200 else (hit.get("snippet") or "")
            return {"title": hit.get("title") or title, "url": url, "text": text} if text else None
    except Exception:
        return {"title": hit["title"], "url": url, "text": hit["snippet"]} if hit.get("snippet") else None


def retrieve(query: str, k: int = 5, per_page: int = 2, rank_by: str | None = None) -> tuple[list[dict], dict]:
    """Searches with `query` (keywords), reads the top pages in parallel, and returns the k passages most similar to
    `rank_by` (the full question; defaults to the query) — same shape as rag.retrieve chunks, plus "web": True."""
    t0 = time.time()
    hits = search(query)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        pages = [p for p in ex.map(_read, hits) if p]
    # Whole pages, not just their start: the answer is often near the end (e.g. the latest year in a list).
    passages = [{"title": p["title"], "url": p["url"], "text": ch} for p in pages for ch in vectorstore.chunk_text(p["text"])[:80]][:400]
    if not passages:
        return [], {"provider": provider(), "results": len(hits), "pages_read": 0, "seconds": round(time.time() - t0, 1)}
    qv = vectorstore.embed_query(rank_by or query)
    dv = vectorstore.embed_docs([p["text"] for p in passages])
    for p, v in zip(passages, dv):
        p["similarity"] = sum(a * b for a, b in zip(qv, v)) / ((sum(a * a for a in qv) ** 0.5) * (sum(b * b for b in v) ** 0.5) or 1)
    passages.sort(key=lambda p: p["similarity"], reverse=True)
    out, per = [], {}
    for p in passages:
        if per.get(p["url"], 0) >= per_page:
            continue
        per[p["url"]] = per.get(p["url"], 0) + 1
        out.append({**p, "web": True, "document_id": None})
        if len(out) >= k:
            break
    return out, {"provider": provider(), "results": len(hits), "pages_read": len(pages), "seconds": round(time.time() - t0, 1)}
