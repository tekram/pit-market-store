"""Low-level reads and writes. Atomic, schema-checked, logged in the manifest."""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from . import config

DAILY_COLS = ["date", "open", "high", "low", "close", "volume", "dividend", "split"]
INTRADAY_COLS = ["ts", "open", "high", "low", "close", "volume"]
PRICE_COLS = ["open", "high", "low", "close"]


class StoreError(Exception):
    pass


# ── Normalising ───────────────────────────────────────────────────────────────────────────────────────────────
def to_naive_dates(values) -> pd.Series:
    """Anything date-like -> midnight naive datetime64 (a trading DAY, no time zone)."""
    s = pd.to_datetime(pd.Series(values).reset_index(drop=True), errors="coerce", utc=False)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_localize(None)
    return s.dt.normalize()


def normalize_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce to the daily schema: one row per date, ascending, floats, dividend 0 / split 0 when none.

    ``split`` is the ratio new/old shares on that date (4.0 for 4-for-1, 0.1 for a 1-for-10 reverse), 0 = none.
    ``dividend`` is cash per share on the ex-date, in the same basis as the prices of that source.
    """
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=DAILY_COLS)
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    if "date" not in out.columns:
        out = out.reset_index().rename(columns={out.index.name or "index": "date"})
        out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    renames = {"dividends": "dividend", "stock_splits": "split", "splits": "split", "divcash": "dividend",
               "splitfactor": "split"}
    out = out.rename(columns={k: v for k, v in renames.items() if k in out.columns and v not in out.columns})
    out["date"] = to_naive_dates(out["date"]).values
    for c in PRICE_COLS + ["volume"]:
        out[c] = pd.to_numeric(out[c], errors="coerce") if c in out.columns else np.nan
    for c in ("dividend", "split"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0) if c in out.columns else 0.0
    out.loc[out["split"] == 1.0, "split"] = 0.0          # Tiingo writes 1.0 for "no split"
    out = out.dropna(subset=["date"])
    out = out[out["close"].notna()]                         # a bar with no close is not a bar
    out = out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    out["volume"] = out["volume"].fillna(0.0)
    return out[DAILY_COLS].astype({c: "float64" for c in DAILY_COLS if c != "date"})


def normalize_intraday(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce to the intraday schema: ``ts`` = bar START in UTC."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=INTRADAY_COLS)
    out = df.copy()
    if not {"ts", "datetime", "date", "time"} & {str(c).strip().lower() for c in out.columns}:
        out = out.reset_index()
    out.columns = [str(c).strip().lower() for c in out.columns]
    out = out.rename(columns={"datetime": "ts", "date": "ts", "index": "ts", "time": "ts"})
    ts = pd.to_datetime(out["ts"], errors="coerce", utc=True)
    out["ts"] = ts
    for c in PRICE_COLS + ["volume"]:
        out[c] = pd.to_numeric(out[c], errors="coerce") if c in out.columns else np.nan
    out = out.dropna(subset=["ts"])
    out = out[out["close"].notna()]
    out = out.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
    return out[INTRADAY_COLS]


# ── Atomic file IO ────────────────────────────────────────────────────────────────────────────────────────────
def sweep_tmp(max_age_hours: float = 24.0) -> int:
    """Delete temp files a crashed write left behind."""
    n, cutoff = 0, time.time() - max_age_hours * 3600
    for p in config.root().rglob(".*.tmp"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                n += 1
        except OSError:
            pass
    return n


def data_version() -> str:
    """Short stamp of the store's state: changes whenever any ingest or derive run is logged. Record it with every
    backtest result, so a number can be tied to the data it was computed on (history is restated over time)."""
    import hashlib
    path = config.root() / "_manifest" / "runs.jsonl"
    if not path.exists():
        return "empty"
    data = path.read_bytes()
    last = data.strip().splitlines()[-1].decode("utf-8", "replace") if data.strip() else ""
    at = last.split('"at": "')[1][:19] if '"at": "' in last else "?"
    return f"{at}/{hashlib.sha1(data).hexdigest()[:10]}"


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write to a temp file in the same folder, then swap. A crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:      # Windows: a reader has the file open for a moment
            time.sleep(0.2 * (attempt + 1))
    os.replace(tmp, path)


def read_parquet(path: Path, columns: Optional[List[str]] = None) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return pd.read_parquet(path, columns=columns)


# ── Bars ──────────────────────────────────────────────────────────────────────────────────────────────────────
class TruncatedReplacement(StoreError):
    """A full replacement would throw away stored history (the upstream answered with a short or late series)."""


def write_daily(source: str, symbol: str, df: pd.DataFrame, *, merge: bool = False, force: bool = False) -> int:
    """Store daily bars. ``merge=False`` replaces the file (full refetch); ``merge=True`` appends new dates and
    lets incoming rows win on overlap. Returns the row count now on disk.

    A replacement that starts more than 30 days later than the stored file, or has under 90% of its rows, is
    refused (TruncatedReplacement) unless ``force``: a cut-off download must never erase decades of history.
    The file being replaced is kept next to it as ``<name>.prev``."""
    if source not in config.SOURCE_BASIS:
        raise StoreError(f"unknown source {source!r}; add it to config.SOURCE_BASIS with its price basis")
    new = normalize_daily(df)
    path = config.bars_path(config.DAILY, source, symbol)
    if not merge and path.exists():
        old = read_parquet(path, columns=["date"])
        if old is not None and len(old) and not force:
            late = len(new) == 0 or new["date"].min() > old["date"].min() + pd.Timedelta(days=30)
            short = len(new) > 0 and new["date"].max() < old["date"].max() - pd.Timedelta(days=5)
            if late or short or len(new) < 0.9 * len(old):
                raise TruncatedReplacement(
                    f"{source}/{symbol}: refusing to replace {len(old)} bars from {old['date'].min().date()} with "
                    f"{len(new)} bars" + (f" from {new['date'].min().date()}" if len(new) else ""))
        if len(new):
            try:        # copy, not move: if the write below dies, the current file is still in place
                shutil.copy2(path, path.with_suffix(".prev"))
            except OSError:
                pass
    if merge:
        old = read_parquet(path)
        if old is not None and len(old):
            new = pd.concat([old[~old["date"].isin(new["date"])], new]).sort_values("date").reset_index(drop=True)
    if len(new) == 0:
        return 0
    write_parquet(new, path)
    return len(new)


def read_daily(source: str, symbol: str) -> Optional[pd.DataFrame]:
    return read_parquet(config.bars_path(config.DAILY, source, symbol))


def write_intraday(freq: str, source: str, symbol: str, df: pd.DataFrame) -> int:
    """Append-only: intraday history accrues here past the upstream's look-back cap (Yahoo: 60 days of 5m)."""
    new = normalize_intraday(df)
    path = config.bars_path(freq, source, symbol)
    old = read_parquet(path)
    if old is not None and len(old):
        new = pd.concat([old[~old["ts"].isin(new["ts"])], new]).sort_values("ts").reset_index(drop=True)
    if len(new) == 0:
        return 0
    write_parquet(new, path)
    return len(new)


def read_intraday(freq: str, source: str, symbol: str) -> Optional[pd.DataFrame]:
    return read_parquet(config.bars_path(freq, source, symbol))


def intraday_sources(symbol: str) -> List[str]:
    """Every source holding intraday bars of this symbol, at any bar size."""
    out = set()
    for freq in config.INTRADAY_FREQS:
        out.update(sources_for(symbol, freq))
    return sorted(out)


def rescale_intraday_for_split(source: str, symbol: str, split_date, ratio: float) -> None:
    """A split happened: stored intraday bars before it are on the old share count. Restate them."""
    if not ratio or ratio <= 0 or ratio == 1.0:
        return
    cutoff = pd.Timestamp(split_date).tz_localize("America/New_York").tz_convert("UTC")
    for freq in config.INTRADAY_FREQS:
        path = config.bars_path(freq, source, symbol)
        df = read_parquet(path)
        if df is None or not len(df):
            continue
        before = df["ts"] < cutoff
        if not before.any():
            continue
        df.loc[before, PRICE_COLS] = df.loc[before, PRICE_COLS] / ratio
        df.loc[before, "volume"] = df.loc[before, "volume"] * ratio
        write_parquet(df, path)


def list_symbols(freq: str = config.DAILY, source: Optional[str] = None) -> List[str]:
    sources = [source] if source else [p.name for p in (config.root() / "bars" / freq).glob("*") if p.is_dir()]
    out = set()
    for s in sources:
        d = config.bars_dir(freq, s)
        if d.exists():
            out.update(config.filename_to_symbol(p.stem) for p in d.glob("*.parquet"))
    return sorted(out)


def sources_for(symbol: str, freq: str = config.DAILY) -> List[str]:
    """Sources holding this symbol, best first."""
    have = [s for s in config.source_priority() if config.bars_path(freq, s, symbol).exists()]
    extra = [p.name for p in (config.root() / "bars" / freq).glob("*")
             if p.is_dir() and p.name not in have and config.bars_path(freq, p.name, symbol).exists()]
    return have + sorted(extra)


# ── Generic tables (series, universe, earnings, ...) ──────────────────────────────────────────────────────────
def upsert(path: Path, df: pd.DataFrame, keys: Iterable[str], sort: Optional[Iterable[str]] = None) -> int:
    """Insert rows; on a key clash the incoming row replaces the stored one."""
    keys = list(keys)
    old = read_parquet(path)
    if old is not None and len(old):
        df = pd.concat([old, df], ignore_index=True)
    df = df.drop_duplicates(keys, keep="last").sort_values(list(sort or keys)).reset_index(drop=True)
    write_parquet(df, path)
    return len(df)


# ── Manifest: what was loaded, when, from where ───────────────────────────────────────────────────────────────
def log_run(dataset: str, source: str, **stats) -> None:
    """Append one line per ingest run to ``_manifest/runs.jsonl`` (plain text, so it survives anything)."""
    path = config.root() / "_manifest" / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec: Dict = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": dataset,
                 "source": source, **stats}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def read_runs() -> pd.DataFrame:
    path = config.root() / "_manifest" / "runs.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(rows)
