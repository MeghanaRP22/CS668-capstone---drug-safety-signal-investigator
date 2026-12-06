"""A small SQLite cache with per-host rate limiting for every outside request.

Every request is cached by URL, so re-running an experiment never re-queries openFDA, DailyMed or PubMed.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from urllib.parse import urlparse

import httpx

from .config import CACHE_DIR, NCBI_API_KEY

_DB = CACHE_DIR / "http_cache.sqlite"
_lock = threading.Lock()
_last_call: dict[str, float] = {}
# Minimum seconds between calls per host (openFDA allows 240/min; NCBI 3/s without a key, 10/s with one).
_MIN_GAP = {"api.fda.gov": 0.3, "eutils.ncbi.nlm.nih.gov": 0.12 if NCBI_API_KEY else 0.4,
            "dailymed.nlm.nih.gov": 0.2}


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(_DB, timeout=30)
    c.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, url TEXT, status INTEGER, body BLOB, fetched REAL)")
    return c


def _key(url: str, params: dict | None) -> tuple[str, str]:
    full = str(httpx.URL(url, params=params or {}))
    return hashlib.sha256(full.encode()).hexdigest(), full


def _throttle(host: str) -> None:
    gap = _MIN_GAP.get(host, 0.2)
    with _lock:
        wait = _last_call.get(host, 0) + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[host] = time.monotonic()


def get(url: str, params: dict | None = None, *, secret_params: dict | None = None, retries: int = 4) -> tuple[int, bytes]:
    """GET with caching. `secret_params` (API keys) are sent but never stored in the cache key or URL column."""
    key, full = _key(url, params)
    with _conn() as c:
        row = c.execute("SELECT status, body FROM cache WHERE key=?", (key,)).fetchone()
    if row:
        return row[0], row[1]
    host = urlparse(url).netloc
    send = dict(params or {}) | {k: v for k, v in (secret_params or {}).items() if v}
    for attempt in range(retries):
        _throttle(host)
        try:
            r = httpx.get(url, params=send, timeout=60, follow_redirects=True)
        except httpx.HTTPError:
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt * 2)
            continue
        # 404 is a real answer for openFDA ("no matches"), so it is cached too.
        if r.status_code in (200, 404):
            with _conn() as c:
                c.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)", (key, full, r.status_code, r.content, time.time()))
        return r.status_code, r.content
    raise RuntimeError(f"Request failed after {retries} tries: {full}")
