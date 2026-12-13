"""Delisted-inclusive price vendors. Yahoo cannot fix survivorship bias; one of these can.

  tiingo    API, raw prices + divCash + splitFactor, keeps delisted tickers. Free: 50 requests/hour and 500
            symbols/month; paid tiers lift that. Needs TIINGO_API_KEY. Its supported-tickers file (no key) lists
            every ticker with start and end date, which gives a free list of delisted names.
  sharadar  Nasdaq Data Link bulk export (SEP prices + ACTIONS). Load the exported CSVs with ``import_long_csv``.
  vendor    any other bundle (Norgate export, FirstRate, EODHD dump) as a long CSV.

None of these has been run against a live paid account from this repo yet: the parsers are unit-tested on the
vendors' documented formats; check the first real load with ``python -m pitstore reconcile``.
"""
from __future__ import annotations

import io
import logging
import os
import time
import zipfile
from typing import Dict, Iterable, List, Optional

import pandas as pd

from .. import config, store
from . import http

logger = logging.getLogger(__name__)
TIINGO_TICKERS_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
TIINGO_PRICES_URL = "https://api.tiingo.com/tiingo/daily/{sym}/prices"
US_EXCHANGES = {"NYSE", "NASDAQ", "AMEX", "NYSE ARCA", "NYSE MKT", "BATS"}


def fetch_tiingo_ticker_list() -> pd.DataFrame:
    """Every ticker Tiingo has ever carried, with first and last price date. No key needed."""
    r = http.get(TIINGO_TICKERS_URL, retries=3)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]))
    df = df.rename(columns={"ticker": "symbol", "assetType": "asset_type", "priceCurrency": "currency",
                            "startDate": "start", "endDate": "end"})
    df["symbol"] = df["symbol"].astype(str).str.upper()
    for c in ("start", "end"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df.dropna(subset=["start", "end"])
    store.write_parquet(df, config.table_path("meta", "tiingo_tickers"))
    store.log_run("meta", "tiingo", table="tiingo_tickers", rows=len(df))
    return df


def delisted_candidates(min_last: str = "2000-01-01", stale_days: int = 30) -> pd.DataFrame:
    """US stocks whose prices stopped: the names a Yahoo-only store is missing."""
    df = store.read_parquet(config.table_path("meta", "tiingo_tickers"))
    if df is None:
        df = fetch_tiingo_ticker_list()
    newest = df["end"].max()
    dead = df[(df["asset_type"] == "Stock") & (df["currency"] == "USD") & df["exchange"].isin(US_EXCHANGES)
              & (df["end"] < newest - pd.Timedelta(days=stale_days)) & (df["end"] >= pd.Timestamp(min_last))]
    # A recycled ticker appears once per company; keep each (symbol, start) row.
    return dead.sort_values("end", ascending=False).reset_index(drop=True)


def parse_tiingo_prices(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    if "date" not in df.columns or "close" not in df.columns:
        return pd.DataFrame()
    return df[["date", "open", "high", "low", "close", "volume", "divCash", "splitFactor"]]


def fetch_tiingo(symbols: Iterable[str], *, start: str = "1990-01-01", per_hour: int = 45,
                 skip_existing: bool = True) -> Dict[str, int]:
    """Raw daily bars with actions. ``per_hour`` paces the free tier (50/hour); raise it on a paid plan."""
    token = os.environ.get("TIINGO_API_KEY", "").strip()
    if not token:
        raise http.SourceUnavailable("set TIINGO_API_KEY (free at tiingo.com) to pull delisted-inclusive prices")
    pause = 3600.0 / max(per_hour, 1)
    stats = {"written": 0, "empty": 0, "skipped": 0}
    for sym in sorted({s.upper() for s in symbols}):
        if skip_existing and config.bars_path(config.DAILY, "tiingo", sym).exists():
            stats["skipped"] += 1
            continue
        r = http.get(TIINGO_PRICES_URL.format(sym=sym), allow_404=True, retries=3,
                     params={"startDate": start, "format": "csv", "resampleFreq": "daily", "token": token})
        df = parse_tiingo_prices(r.text) if r is not None else pd.DataFrame()
        if len(df):
            store.write_daily("tiingo", sym, df, merge=False)
            stats["written"] += 1
        else:
            stats["empty"] += 1
        time.sleep(pause)
    store.log_run("bars_1d", "tiingo", **stats)
    return stats


# Column names seen in vendor exports -> store names.
_ALIASES = {"ticker": "symbol", "symbol": "symbol", "date": "date", "open": "open", "high": "high", "low": "low",
            "close": "close", "volume": "volume", "dividend": "dividend", "dividends": "dividend",
            "divcash": "dividend", "split": "split", "splitfactor": "split", "stock_splits": "split"}


def import_long_csv(path: str, source: str = "vendor", *, actions_path: Optional[str] = None,
                    chunksize: int = 2_000_000) -> Dict[str, int]:
    """Load a long CSV (one row per symbol per day) into ``bars/1d/<source>/``.

    Sharadar: ``path`` = the SEP export (ticker,date,open,high,low,close,volume,closeadj,closeunadj; prices
    split-adjusted) and ``actions_path`` = the ACTIONS export (date,action,ticker,value...), from which splits and
    dividends are taken. Reads in chunks, so a multi-GB export fits in memory.
    """
    if source not in config.SOURCE_BASIS:
        raise store.StoreError(f"unknown source {source!r}")
    if source == "sharadar" and not actions_path:
        raise store.StoreError("a Sharadar SEP file carries no split or dividend columns: pass the ACTIONS export "
                               "as actions_path, or the raw and total views would be silently wrong")
    actions = _read_actions(actions_path) if actions_path else None
    pending: Dict[str, List[pd.DataFrame]] = {}
    rows = 0
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        chunk.columns = [str(c).strip().lower() for c in chunk.columns]
        chunk = chunk.rename(columns={k: v for k, v in _ALIASES.items() if k in chunk.columns})
        keep = [c for c in ("symbol", "date", "open", "high", "low", "close", "volume", "dividend", "split")
                if c in chunk.columns]
        chunk = chunk[keep]
        chunk["symbol"] = chunk["symbol"].astype(str).str.upper()
        rows += len(chunk)
        for sym, g in chunk.groupby("symbol", sort=False):
            pending.setdefault(sym, []).append(g.drop(columns="symbol"))
    for sym, parts in pending.items():
        df = pd.concat(parts, ignore_index=True)
        if actions is not None and sym in actions:
            a = actions[sym]
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.drop(columns=[c for c in ("dividend", "split") if c in df.columns]).merge(a, on="date", how="left")
        store.write_daily(source, sym, df, merge=True)
    stats = {"rows": rows, "symbols": len(pending)}
    store.log_run("bars_1d", source, file=os.path.basename(path), **stats)
    return stats


def _read_actions(path: str) -> Dict[str, pd.DataFrame]:
    a = pd.read_csv(path, low_memory=False)
    a.columns = [str(c).strip().lower() for c in a.columns]
    a["date"] = pd.to_datetime(a["date"], errors="coerce")
    a["ticker"] = a["ticker"].astype(str).str.upper()
    a["value"] = pd.to_numeric(a["value"], errors="coerce")
    a["action"] = a["action"].astype(str).str.lower()
    out: Dict[str, pd.DataFrame] = {}
    for sym, g in a[a["action"].isin(["split", "dividend"])].groupby("ticker"):
        wide = g.pivot_table(index="date", columns="action", values="value", aggfunc="sum").reset_index()
        for c in ("split", "dividend"):
            if c not in wide.columns:
                wide[c] = 0.0
        out[sym] = wide[["date", "dividend", "split"]].fillna(0.0)
    return out
