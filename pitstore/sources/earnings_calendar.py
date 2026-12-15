"""Expected (upcoming) earnings dates: who is scheduled to report on each of the next days, from Nasdaq's public
earnings calendar (one request per calendar day, every listed company; no key).

The store's other earnings table holds dates a company DID report (SEC 8-K). This one holds what the calendar SAID
would happen, with the day we first and last saw each entry, so a backtest can ask "what was expected as of day X"
without reading a date that was only announced later. History starts the day this was first run: there is no
archive of past calendars.

Table ``earnings_calendar/expected.parquet``: symbol, date (expected report day), session (bmo / amc / unknown),
first_seen, last_seen. An entry that disappears from the calendar keeps its last_seen (the date moved or was
confirmed elsewhere); readers ignore entries not seen recently.
"""
from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from typing import Dict, List, Optional

import pandas as pd

from .. import config, store
from . import http

logger = logging.getLogger(__name__)
URL = "https://api.nasdaq.com/api/calendar/earnings?date={day}"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json"}
DAYS_AHEAD = 45
KEYS = ["symbol", "date"]
_SESSIONS = {"time-pre-market": "bmo", "time-after-hours": "amc"}


def path():
    return config.table_path("earnings_calendar", "expected")


def parse_day(payload: dict, day: date) -> List[dict]:
    """One calendar day's JSON -> rows. Share classes use a dash here (BRK.B -> BRK-B), like the rest of the store."""
    rows = ((payload or {}).get("data") or {}).get("rows") or []
    out = []
    for r in rows:
        sym = str(r.get("symbol") or "").strip().upper().replace(".", "-").replace("/", "-")
        if not sym:
            continue
        out.append({"symbol": sym, "date": pd.Timestamp(day), "session": _SESSIONS.get(r.get("time"), "unknown")})
    return out


def merge(old: Optional[pd.DataFrame], rows: List[dict], seen: date) -> pd.DataFrame:
    """Add today's sighting: new entries get first_seen = last_seen = ``seen``; known ones move last_seen forward."""
    new = pd.DataFrame(rows, columns=["symbol", "date", "session"]).drop_duplicates(KEYS, keep="last")
    new["first_seen"] = pd.Timestamp(seen)
    new["last_seen"] = pd.Timestamp(seen)
    if old is None or not len(old):
        return new.sort_values(KEYS).reset_index(drop=True)
    both = old.merge(new, on=KEYS, how="outer", suffixes=("", "_new"))
    both["first_seen"] = both["first_seen"].fillna(both["first_seen_new"])
    both["last_seen"] = both[["last_seen", "last_seen_new"]].max(axis=1)
    both["session"] = both["session_new"].where(both["session_new"].notna(), both["session"])
    return both[["symbol", "date", "session", "first_seen", "last_seen"]].sort_values(KEYS).reset_index(drop=True)


def fetch_calendar(days_ahead: int = DAYS_AHEAD, today: Optional[date] = None, pause: float = 0.4,
                   get=None) -> Dict[str, object]:
    """Read the next ``days_ahead`` calendar days (weekdays only) and merge them into the table."""
    today = today or date.today()
    get = get or (lambda url: http.get(url, headers=HEADERS).json())
    rows, failed = [], 0
    for i in range(days_ahead + 1):
        day = today + timedelta(days=i)
        if day.weekday() >= 5:
            continue
        try:
            rows.extend(parse_day(get(URL.format(day=day.isoformat())), day))
        except Exception as e:
            failed += 1
            logger.warning("earnings calendar %s failed: %s", day, e)
        if pause:
            time.sleep(pause)
    if not rows:
        return {"rows": 0, "failed_days": failed}
    df = merge(store.read_parquet(path()), rows, today)
    store.write_parquet(df, path())
    store.log_run("earnings_calendar", "nasdaq", rows=len(rows), failed_days=failed, total=len(df))
    return {"rows": len(rows), "symbols": len({r["symbol"] for r in rows}), "failed_days": failed, "total": len(df)}
