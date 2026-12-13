"""Shared HTTP helper: polite, retried, never sends personal details unless the caller configured them."""
from __future__ import annotations

import os
import time
from typing import Dict, Optional

import requests

GENERIC_UA = "market-datastore/1.0 (python-requests)"


class SourceUnavailable(Exception):
    pass


def sec_headers() -> Dict[str, str]:
    """SEC asks automated clients to identify themselves ("Name contact@domain"). Set SEC_USER_AGENT yourself;
    it is never guessed here."""
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua:
        raise SourceUnavailable("set SEC_USER_AGENT (e.g. 'Your Name you@example.com') before pulling from sec.gov; "
                                "the SEC blocks clients that do not identify themselves")
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}


def get(url: str, *, headers: Optional[Dict[str, str]] = None, params: Optional[dict] = None, timeout: int = 60,
        retries: int = 4, pause: float = 0.0, allow_404: bool = False,
        missing_codes: tuple = (404,)) -> Optional[requests.Response]:
    """GET with exponential back-off on 429/5xx and network errors. Returns None on a "not there" status when
    ``allow_404`` (``missing_codes``: some CDNs answer 403 for a file that does not exist)."""
    h = {"User-Agent": GENERIC_UA}
    h.update(headers or {})
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=h, params=params, timeout=timeout)
            if allow_404 and r.status_code in missing_codes:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise SourceUnavailable(f"{r.status_code} from {url}")
            r.raise_for_status()
            if pause:
                time.sleep(pause)
            return r
        except (requests.RequestException, SourceUnavailable) as e:
            last = e
            time.sleep(min(60, 2 ** attempt * 2))
    raise SourceUnavailable(f"gave up on {url}: {last}")
