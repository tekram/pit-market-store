"""Price adjustment on read.

Stored bars carry that day's ``split`` ratio and ``dividend``. From those three views are built:

  raw    what printed on the tape that day (use for "price > $5" liquidity rules and dollar volume)
  split  restated for all splits known up to ``as_of`` (use for chart patterns, stops, targets)
  total  split view with dividends reinvested (use for returns over months, buy-and-hold comparisons)

Every ratio in the ``split`` column scales price AND volume, including the odd ratios Yahoo writes for spin-offs
(GE 1.281, T 1.324) and stock dividends (1.05). Measured 2026-12-13 against FINRA's unadjusted daily volume: across
those dates Yahoo's stored volume steps by its own ratio (T 1.329 measured vs 1.324 reported, MMM 1.217 vs 1.196,
NVDA 9.80 vs 10), so undoing the same ratio is what recovers the shares that really traded.

``as_of`` matters: a split AFTER ``as_of`` must not restate the series a backtest sees on ``as_of``, or the
backtest's price levels would not match what a trader saw then. Returns are unaffected; levels are.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from . import config

PRICE_COLS = ["open", "high", "low", "close"]
VIEWS = ("raw", "split", "total")


def _future_split_factor(split: pd.Series) -> np.ndarray:
    """For each row, the product of split ratios on LATER rows (1.0 where none)."""
    ratio = split.where(split > 0, 1.0).to_numpy(dtype="float64")
    after = np.ones(len(ratio))
    if len(ratio) > 1:
        after[:-1] = np.cumprod(ratio[::-1])[::-1][1:]
    return after


def _dividend_factor(close: np.ndarray, dividend: np.ndarray) -> np.ndarray:
    """For each row, the total-return factor from LATER dividends: prod(1 - div_t / close_{t-1})."""
    n = len(close)
    step = np.ones(n)
    if n > 1:
        prev = close[:-1]
        d = dividend[1:]
        ok = (d > 0) & (prev > 0) & (d < prev)        # a "dividend" >= the price is a data error, not a payout
        step[1:][ok] = 1.0 - d[ok] / prev[ok]
    after = np.ones(n)
    if n > 1:
        after[:-1] = np.cumprod(step[::-1])[::-1][1:]
    return after


def adjust(df: pd.DataFrame, basis: str, view: str = "split", as_of: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Return ``df`` (daily schema, stored on ``basis``) restated to ``view``, cut at ``as_of``."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    if df is None or len(df) == 0:
        return df
    full = df.sort_values("date").reset_index(drop=True)
    cut = full if as_of is None else full[full["date"] <= pd.Timestamp(as_of)].reset_index(drop=True)
    if len(cut) == 0:
        return cut
    out = cut.copy()

    if basis == config.BASIS_TOTAL:
        if view != "total":
            raise ValueError("this source is stored dividend-adjusted and cannot be un-adjusted; "
                             "read it with adjust='total' or load the symbol from a raw/split source")
        return out

    # Step 1: get to "raw" (as traded).
    if basis == config.BASIS_SPLIT:
        # Stored prices are restated for EVERY split in the file, including ones after as_of.
        all_after = _future_split_factor(full["split"])[: len(cut)]
        raw_px = out[PRICE_COLS].to_numpy() * all_after[:, None]
        raw_vol = out["volume"].to_numpy() / all_after
        raw_div = out["dividend"].to_numpy() * all_after
    elif basis == config.BASIS_RAW:
        raw_px, raw_vol, raw_div = out[PRICE_COLS].to_numpy(), out["volume"].to_numpy(), out["dividend"].to_numpy()
    else:
        raise ValueError(f"unknown basis {basis!r}")

    if view == "raw":
        out[PRICE_COLS], out["volume"], out["dividend"] = raw_px, raw_vol, raw_div
        return out

    # Step 2: restate for splits known by as_of only.
    known_after = _future_split_factor(out["split"])
    split_px = raw_px / known_after[:, None]
    split_vol = raw_vol * known_after
    split_div = raw_div / known_after
    out[PRICE_COLS], out["volume"], out["dividend"] = split_px, split_vol, split_div
    if view == "split":
        return out

    # Step 3: reinvest dividends known by as_of.
    f = _dividend_factor(split_px[:, 3], split_div)
    out[PRICE_COLS] = split_px * f[:, None]
    return out
