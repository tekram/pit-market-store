"""Which tickers the first load pulls."""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Set

import pandas as pd

from .. import config, store

# Index ETFs, sectors, rates, credit, commodities, volatility and the indexes themselves.
REFERENCE_SYMBOLS = (
    "SPY", "QQQ", "IWM", "DIA", "RSP", "MDY", "HYG", "SHY", "IEF", "TLT", "LQD", "AGG", "GLD", "SLV", "USO", "UUP",
    "XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC", "SPHB", "SPLV", "SMH", "XBI", "KRE",
    "TQQQ", "SQQQ", "SSO", "UPRO", "SVXY", "VIXY", "EFA", "EEM",
    "^GSPC", "^NDX", "^RUT", "^DJI", "^SP500TR", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^SKEW", "^TNX", "^FVX", "^IRX",
    "^TYX", "DX-Y.NYB", "GC=F", "CL=F", "HG=F", "SI=F", "ES=F", "NQ=F", "BTC-USD", "ETH-USD",
)
_TICKER_RE = re.compile(r"^[\^A-Z][A-Z0-9.\-=^]{0,14}$")


def seed_symbols(symbols_file: str = "") -> List[str]:
    """Reference set + every member any stored universe ever had (S&P 500 since 1996 after ``fetch free``) +
    what is already stored + your own list (one ticker per line)."""
    found: Set[str] = set(REFERENCE_SYMBOLS) | set(store.list_symbols(config.DAILY, "yahoo"))
    folder = config.root() / "universe"
    for p in folder.glob("*.parquet") if folder.exists() else []:
        found.update(str(s) for s in pd.read_parquet(p, columns=["symbol"])["symbol"].unique())
    if symbols_file:
        found.update(line.strip().upper() for line in Path(symbols_file).read_text().splitlines())
    return sorted(s for s in found if _TICKER_RE.match(s))
