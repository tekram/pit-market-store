"""Where the store lives and how its files are named."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

ENV_ROOT = "PITSTORE_DIR"

# What an upstream's delivered prices already have applied.
#   raw   = as traded on the day (no split, no dividend adjustment)
#   split = restated for every later split, dividends not applied
#   total = restated for splits and dividends (cannot be undone; kept only for legacy imports)
BASIS_RAW, BASIS_SPLIT, BASIS_TOTAL = "raw", "split", "total"

SOURCE_BASIS: Dict[str, str] = {
    "tiingo": BASIS_RAW,
    "sharadar": BASIS_SPLIT,
    "vendor": BASIS_SPLIT,      # any purchased CSV bundle loaded with import-csv
    "cboe": BASIS_RAW,          # index levels: no corporate actions
    "yahoo": BASIS_SPLIT,
    "legacy_total": BASIS_TOTAL,
}

# Best first when the caller does not name a source. Paid, delisted-inclusive vendors win over Yahoo;
# the exchange's own index file wins over Yahoo's copy of it.
DEFAULT_SOURCE_PRIORITY: Tuple[str, ...] = ("sharadar", "tiingo", "vendor", "cboe", "yahoo", "legacy_total")

DAILY = "1d"
INTRADAY_FREQS: Tuple[str, ...] = ("1h", "30m", "15m", "5m", "1m")

_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                     *(f"LPT{i}" for i in range(1, 10))}


def root() -> Path:
    """Store root. ``PITSTORE_DIR`` wins; default is ``~/market-data`` (outside any repo)."""
    env = os.environ.get(ENV_ROOT)
    return Path(env).expanduser() if env else Path.home() / "market-data"


def source_priority() -> Tuple[str, ...]:
    env = os.environ.get("PITSTORE_SOURCE_PRIORITY")
    if env:
        return tuple(s.strip() for s in env.split(",") if s.strip())
    return DEFAULT_SOURCE_PRIORITY


def symbol_to_filename(symbol: str) -> str:
    """Ticker -> safe file stem. PRN, CON, AUX... are real tickers and illegal Windows file names."""
    s = symbol.strip().upper().replace("/", "%2F")
    if s.split(".")[0] in _WINDOWS_RESERVED:
        s = "@" + s
    return s


def filename_to_symbol(stem: str) -> str:
    s = stem[1:] if stem.startswith("@") else stem
    return s.replace("%2F", "/")


def bars_dir(freq: str, source: str) -> Path:
    return root() / "bars" / freq / source


def bars_path(freq: str, source: str, symbol: str) -> Path:
    return bars_dir(freq, source) / f"{symbol_to_filename(symbol)}.parquet"


def series_path(name: str) -> Path:
    return root() / "series" / f"{symbol_to_filename(name)}.parquet"


def universe_path(name: str) -> Path:
    return root() / "universe" / f"{name}.parquet"


def table_path(table: str, part: str = "") -> Path:
    """Other tables: earnings, fundamentals, short_volume, ftd, meta. ``part`` splits big ones (e.g. by year)."""
    base = root() / table
    return base / f"{part}.parquet" if part else base.with_suffix(".parquet")
