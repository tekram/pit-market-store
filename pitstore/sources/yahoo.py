"""Yahoo Finance (yfinance): daily bars with splits and dividends, plus intraday that accrues over time.

What Yahoo is good for: current listings, ETFs, indexes, futures, crypto. What it is NOT: it has no bars for most
delisted companies, so a Yahoo-only store is survivorship-biased. Load a delisted-inclusive vendor (tiingo,
sharadar, vendor) for that; those sources win automatically on read.

Yahoo's unadjusted OHLC is already split-restated (basis "split"), and its dividends are on the same basis.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from .. import config, store

logger = logging.getLogger(__name__)
SOURCE = "yahoo"
ET = ZoneInfo("America/New_York")
# (interval, yfinance period): the longest look-back Yahoo serves for each.
INTRADAY_PERIODS = {"1h": "730d", "30m": "60d", "15m": "60d", "5m": "60d", "1m": "7d"}
RESTATE_TOLERANCE = 0.002


def bulk_pull_allowed(now: Optional[datetime] = None) -> bool:
    """False on weekdays 09:00-16:15 ET. The live paper/real-money bots share this machine's Yahoo rate limit;
    a bulk pull in market hours once cost them their quotes for 95 minutes (2026-12)."""
    now = now or datetime.now(ET)
    if now.weekday() >= 5:
        return True
    minutes = now.hour * 60 + now.minute
    return not (9 * 60 <= minutes < 16 * 60 + 15)


def wait_until_allowed(force: bool = False, poll: int = 300) -> None:
    """Block while a bulk pull is not allowed (a run that started late, or ran long into the next session)."""
    while not force and not bulk_pull_allowed():
        logger.info("yahoo: market hours, bulk pull paused")
        time.sleep(poll)


def _download(symbols: List[str], **kwargs) -> Dict[str, pd.DataFrame]:
    import yfinance as yf

    raw = yf.download(symbols, auto_adjust=False, actions=True, group_by="ticker", threads=True, progress=False,
                      **kwargs)
    out: Dict[str, pd.DataFrame] = {}
    if raw is None or len(raw) == 0:
        return out
    if not isinstance(raw.columns, pd.MultiIndex):
        raw = pd.concat({symbols[0]: raw}, axis=1)
    level0 = set(raw.columns.get_level_values(0))
    for sym in symbols:
        if sym not in level0:
            continue
        df = raw[sym].dropna(how="all")
        if "Close" in df.columns:
            df = df[df["Close"].notna()]
        if len(df):
            out[sym] = df
    return out


def _batches(items: List[str], n: int) -> Iterable[List[str]]:
    for i in range(0, len(items), n):
        yield items[i:i + n]


def fetch_daily_full(symbols: Iterable[str], *, batch: int = 40, pause: float = 4.0, start: str = "1990-01-01",
                     force: bool = False) -> Tuple[int, List[str]]:
    """Full history for each symbol, replacing the stored file. Returns (written, failed symbols)."""
    wait_until_allowed(force)
    syms = sorted({s.upper() for s in symbols})
    written, failed = 0, []
    for chunk in _batches(syms, batch):
        wait_until_allowed(force)
        got: Dict[str, pd.DataFrame] = {}
        for attempt in range(3):
            try:
                got = _download(chunk, start=start)
                break
            except Exception as e:  # yfinance raises many things; a batch failure must not kill the run
                logger.warning("yahoo batch failed (%s), retry %d", e, attempt + 1)
                time.sleep(20 * (attempt + 1))
        for sym in chunk:
            df = got.get(sym)
            if df is None or len(df) < 2:
                failed.append(sym)
                continue
            old = store.read_daily(SOURCE, sym)
            try:
                n = store.write_daily(SOURCE, sym, df, merge=False)
            except store.TruncatedReplacement as e:
                logger.warning("%s", e)
                failed.append(sym)
                continue
            _restate_intraday_if_new_split(sym, old, df)
            written += 1 if n else 0
        time.sleep(pause)
    store.log_run("bars_1d", SOURCE, mode="full", requested=len(syms), written=written, failed=len(failed))
    return written, failed


def _restate_intraday_if_new_split(sym: str, old: Optional[pd.DataFrame], new_raw: pd.DataFrame) -> None:
    if old is None or not len(old):
        return
    new = store.normalize_daily(new_raw)
    fresh = new[(new["split"] > 0) & (new["date"] > old["date"].max())]
    for r in fresh.itertuples():
        for src in store.intraday_sources(sym):
            store.rescale_intraday_for_split(src, sym, r.date, float(r.split))


def update_daily(symbols: Optional[Iterable[str]] = None, *, batch: int = 100, pause: float = 3.0,
                 force: bool = False) -> Dict[str, int]:
    """Nightly top-up: pull the last month for every stored symbol and append.

    If the overlap disagrees with what is stored (Yahoo restated history for a split or a correction), or a split
    appears in the new window, that symbol is refetched in full instead, so files never mix two bases.
    """
    wait_until_allowed(force)
    syms = sorted({s.upper() for s in symbols}) if symbols is not None else store.list_symbols(config.DAILY, SOURCE)
    appended, restated, empty = 0, [], []
    for chunk in _batches(syms, batch):
        wait_until_allowed(force)
        got = {}
        for attempt in range(3):
            try:
                got = _download(chunk, period="1mo")
                break
            except Exception as e:
                logger.warning("yahoo update batch failed (%s), retry %d", e, attempt + 1)
                time.sleep(20 * (attempt + 1))
        for sym in chunk:
            raw = got.get(sym)
            if raw is None or not len(raw):
                empty.append(sym)
                continue
            new = store.normalize_daily(raw)
            old = store.read_daily(SOURCE, sym)
            if old is None or not len(old):
                restated.append(sym)
                continue
            last = old["date"].max()
            if (new.loc[new["date"] > last, "split"] > 0).any() or new["date"].min() > last:
                restated.append(sym)       # new split, or a hole between the file and the window
                continue
            both = old.merge(new, on="date", suffixes=("_o", "_n"))
            both = both[both["date"] < last]          # the last stored bar may have been saved mid-session
            if len(both) and ((both["close_n"] / both["close_o"] - 1).abs() > RESTATE_TOLERANCE).any():
                restated.append(sym)
                continue
            store.write_daily(SOURCE, sym, new, merge=True)
            appended += 1
        time.sleep(pause)
    refetched = 0
    if restated:
        refetched, still_bad = fetch_daily_full(restated, force=force)
        if still_bad:       # refused as truncated, or no answer: keep the stored file, but say so loudly
            logger.warning("yahoo: %d restated symbols could not be refetched: %s", len(still_bad),
                           ", ".join(still_bad[:20]))
            (config.root() / "_manifest" / "yahoo_refetch_refused.txt").write_text("\n".join(still_bad))
    # Names that answered nothing tonight: delisted, renamed, or a failed batch. Listed, not just counted.
    (config.root() / "_manifest").mkdir(parents=True, exist_ok=True)
    (config.root() / "_manifest" / "yahoo_update_no_data.txt").write_text("\n".join(empty))
    stats = {"symbols": len(syms), "appended": appended, "refetched": refetched, "no_data": len(empty)}
    store.log_run("bars_1d", SOURCE, mode="update", **stats)
    return stats


TOPUP_PERIODS = {"1h": "1mo", "30m": "1mo", "15m": "1mo", "5m": "1mo", "1m": "5d"}
TOPUP_SAFE_DAYS = {"1h": 21, "30m": 21, "15m": 21, "5m": 21, "1m": 3}    # older than this: the window would leave a hole


def missing_universe_symbols(max_retry: int = 400) -> List[str]:
    """Names the store should hold but does not: members of the newest ``screen_daily`` snapshot and current
    ``sp500`` with no Yahoo file, then (up to ``max_retry``) names that returned nothing at the last full fetch.
    The nightly run fetches these, so a symbol that failed once or listed last week is not missing forever."""
    have = set(store.list_symbols(config.DAILY, SOURCE))
    want: List[str] = []
    for name in ("screen_daily", "sp500"):
        df = store.read_parquet(config.universe_path(name))
        if df is None or not len(df):
            continue
        if "start" in df.columns:
            cur = df.loc[df["end"].isna(), "symbol"]
        else:
            cur = df.loc[df["date"] == df["date"].max(), "symbol"]
        want += [s for s in sorted(set(cur)) if s not in have]
    failed = config.root() / "_manifest" / "yahoo_no_data.txt"
    retry = [s for s in failed.read_text().split() if s not in have] if failed.exists() else []
    out, seen = [], set()
    for s in want + retry[:max_retry]:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def update_intraday(symbols: Iterable[str], freq: str = "5m", *, batch: int = 25, pause: float = 5.0,
                    force: bool = False, topup: bool = False) -> int:
    """Append the newest intraday bars. Run it on a schedule and the store keeps what Yahoo later forgets.
    ``topup=True`` asks only for the recent window (nightly); the default asks for all Yahoo will give.
    A top-up still asks for everything for a symbol with no stored bars or whose last bar is older than the
    recent window covers: otherwise a new name would never get the two years of hourly bars Yahoo holds today,
    and a paused task would leave a hole that can no longer be filled once Yahoo forgets it."""
    if freq not in INTRADAY_PERIODS:
        raise ValueError(f"freq must be one of {sorted(INTRADAY_PERIODS)}")
    wait_until_allowed(force)
    syms = sorted({s.upper() for s in symbols})
    written = 0
    runs = [(syms, INTRADAY_PERIODS[freq])]
    if topup:
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=TOPUP_SAFE_DAYS[freq])
        fresh = []
        for sym in syms:
            old = store.read_parquet(config.bars_path(freq, SOURCE, sym), columns=["ts"])
            if old is not None and len(old) and pd.to_datetime(old["ts"], utc=True).max() >= cutoff:
                fresh.append(sym)
        stale = [x for x in syms if x not in set(fresh)]
        runs = [(stale, INTRADAY_PERIODS[freq]), (fresh, TOPUP_PERIODS[freq])]
    for group, period in runs:
        for chunk in _batches(group, batch):
            wait_until_allowed(force)
            try:
                got = _download(chunk, period=period, interval=freq, prepost=False)
            except Exception as e:
                logger.warning("yahoo intraday batch failed: %s", e)
                got = {}
            for sym, df in got.items():
                df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
                df.index.name = "ts"
                written += 1 if store.write_intraday(freq, SOURCE, sym, df.reset_index()) else 0
            time.sleep(pause)
    store.log_run(f"bars_{freq}", SOURCE, requested=len(syms), written=written)
    return written
