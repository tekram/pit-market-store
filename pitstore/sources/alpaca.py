"""Alpaca market data: years of intraday bars (the free plan serves the consolidated tape for anything older
than 15 minutes, back to 2016). Yahoo forgets 5-minute bars after 60 days; this does not.

Needs ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY in the environment (a free account's key works; the key is
only ever sent to data.alpaca.markets). Stored under two source names from one download:

  alpaca       regular session only (09:30-16:00 New York), the same hours the Yahoo intraday bars cover
  alpaca_ext   every bar including pre-market and after-hours

Prices are split-adjusted as of the download and restated when a later split arrives, like the Yahoo intraday
bars. Hourly bars are not taken from here: Alpaca's start on the clock hour, Yahoo's at half past; build them
from the 5-minute bars instead.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Dict, Iterable, List, Optional

import pandas as pd

from .. import config, store
from . import http

logger = logging.getLogger(__name__)

SOURCE, SOURCE_EXT = "alpaca", "alpaca_ext"
URL = "https://data.alpaca.markets/v2/stocks/{sym}/bars"
TIMEFRAMES = {"1m": "1Min", "5m": "5Min", "15m": "15Min", "30m": "30Min"}
FIRST_DAY = "2016-01-01"
DELAY_MINUTES = 20          # the free plan refuses the consolidated tape for the last 15 minutes
PAGE = 10000


def credentials() -> Optional[Dict[str, str]]:
    k = os.environ.get("ALPACA_API_KEY_ID", "").strip()
    s = os.environ.get("ALPACA_API_SECRET_KEY", "").strip()
    if not (k and s):
        try:        # a .env in or above the working folder: read these two names only, nothing else is loaded
            from dotenv import dotenv_values, find_dotenv
            vals = dotenv_values(find_dotenv(usecwd=True))
            k = k or (vals.get("ALPACA_API_KEY_ID") or "").strip()
            s = s or (vals.get("ALPACA_API_SECRET_KEY") or "").strip()
        except Exception:
            pass
    return {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s} if k and s else None


def _last_stored(freq: str, sym: str) -> Optional[pd.Timestamp]:
    old = store.read_parquet(config.bars_path(freq, SOURCE_EXT, sym), columns=["ts"])
    if old is None or not len(old):
        return None
    return pd.to_datetime(old["ts"], utc=True).max()


def pull(sym: str, freq: str, start: pd.Timestamp, end: pd.Timestamp, headers: Dict[str, str],
         feed: str = "sip", pause: float = 0.33) -> pd.DataFrame:
    rows: List[dict] = []
    token = None
    while True:
        params = {"timeframe": TIMEFRAMES[freq], "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": PAGE, "adjustment": "split", "feed": feed}
        if token:
            params["page_token"] = token
        r = http.get(URL.format(sym=sym.replace("-", ".")), headers=headers, params=params, retries=5, pause=pause)
        j = r.json()
        rows += j.get("bars") or []
        token = j.get("next_page_token")
        if not token:
            break
    if not rows:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows).rename(columns={"t": "ts", "o": "open", "h": "high", "l": "low", "c": "close",
                                            "v": "volume"})
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df[["ts", "open", "high", "low", "close", "volume"]].sort_values("ts").reset_index(drop=True)


def regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """Bars that start inside 09:30-16:00 New York."""
    if not len(df):
        return df
    local = df["ts"].dt.tz_convert("America/New_York")
    minutes = local.dt.hour * 60 + local.dt.minute
    return df[(minutes >= 9 * 60 + 30) & (minutes < 16 * 60)].reset_index(drop=True)


def fetch_intraday(symbols: Iterable[str], freq: str = "5m", *, start: Optional[str] = None,
                   end: Optional[str] = None, feed: str = "sip", pause: float = 0.33,
                   progress: Optional[callable] = None) -> Dict[str, int]:
    """Download ``freq`` bars for each symbol and append them to the store. Resumes after the last stored bar
    of each symbol, so a second run only adds what is new (and an interrupted run loses nothing)."""
    if freq not in TIMEFRAMES:
        raise ValueError(f"freq must be one of {sorted(TIMEFRAMES)}")
    headers = credentials()
    if headers is None:
        raise http.SourceUnavailable("set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY")
    stop = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=DELAY_MINUTES)
    first = pd.Timestamp(start or FIRST_DAY, tz="UTC")
    syms = sorted({s.upper() for s in symbols})
    out = {"symbols": 0, "bars": 0, "failed": 0}
    for i, sym in enumerate(syms, 1):
        last = _last_stored(freq, sym)
        begin = max(first, last + pd.Timedelta(seconds=1)) if last is not None else first
        if begin >= stop:
            continue
        try:
            df = pull(sym, freq, begin, stop, headers, feed=feed, pause=pause)
        except Exception as e:      # one bad symbol (unknown to Alpaca, network) never stops the run
            logger.warning("alpaca %s %s: %s", sym, freq, e)
            out["failed"] += 1
            continue
        if len(df):
            store.write_intraday(freq, SOURCE_EXT, sym, df)
            reg = regular_session(df)
            if len(reg):
                store.write_intraday(freq, SOURCE, sym, reg)
            out["symbols"] += 1
            out["bars"] += len(df)
        if progress and i % 25 == 0:
            progress(i, len(syms), out)
    store.log_run(f"bars_{freq}", SOURCE, requested=len(syms), **out)
    return out


def stored_symbols(freq: str = "5m") -> List[str]:
    return store.list_symbols(freq, SOURCE_EXT)


def top_up(freqs: Iterable[str] = ("5m",)) -> Dict[str, object]:
    """Nightly: append new bars for the symbols already stored from Alpaca. No key or nothing stored = no work."""
    if credentials() is None:
        return {"skipped": "no key"}
    out: Dict[str, object] = {}
    for freq in freqs:
        syms = stored_symbols(freq)
        if syms:
            out[freq] = fetch_intraday(syms, freq)
    return out
