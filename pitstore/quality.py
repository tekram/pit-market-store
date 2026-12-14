"""Data checks. ``clean`` is applied on read; ``check_daily`` reports problems without changing anything."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

PRICE_COLS = ["open", "high", "low", "close"]
# A one-day move this large with no split recorded is more often a missed split or a bad print than a real move.
JUMP_LIMIT = 0.60
COMMON_SPLITS = (2, 3, 4, 5, 7, 8, 10, 15, 20, 25, 30, 40, 50, 100, 1.5, 2.5)


def is_index_like(symbol: str) -> bool:
    """Indexes, yields and futures: no share volume, and a value at or below zero can be real (WTI crude settled
    at -$37 on 2020-04-20; 3-month T-bill yields went negative in March 2020)."""
    return symbol.startswith("^") or symbol.endswith("=F")


def clean(df: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
    """Drop rows no backtest should trade on.

    * any OHLC missing or <= 0, or high < low
    * the leading run of FLAT zero-volume bars (open = high = low = close, volume 0): the placeholders Yahoo
      back-fills before a listing. A zero-volume bar with a real range is kept: after big reverse splits Yahoo
      rounds restated volume down to 0 for years of genuine history (XXII 2011-2024), and that must not vanish.
    Index series (``^VIX``) have no volume, so the volume rule is skipped for them.
    """
    if df is None or len(df) == 0:
        return df
    px = df[PRICE_COLS]
    ok = px.notna().all(axis=1) & (df["high"] >= df["low"])
    if not is_index_like(symbol):
        ok &= (px > 0).all(axis=1)
    out = df[ok]
    if len(out) and not is_index_like(symbol) and "volume" in out.columns:
        placeholder = ((out["volume"] <= 0) & (out["high"] == out["low"])).to_numpy()
        real = ~placeholder
        if real.any():
            out = out.iloc[int(np.argmax(real)):]
    return out.reset_index(drop=True)


def _looks_like_split(ratio: float) -> Optional[float]:
    for s in COMMON_SPLITS:
        for cand in (s, 1.0 / s):
            if abs(ratio / cand - 1.0) < 0.03:
                return cand
    return None


def check_daily(df: pd.DataFrame, symbol: str = "") -> List[Dict]:
    """Return a list of issues: ``{"symbol", "check", "severity", "date", "detail"}``. Empty list = clean file."""
    issues: List[Dict] = []

    def add(check, severity, date=None, detail=""):
        issues.append({"symbol": symbol, "check": check, "severity": severity,
                       "date": None if date is None else pd.Timestamp(date).date().isoformat(), "detail": detail})

    if df is None or len(df) == 0:
        add("empty", "error", detail="no rows")
        return issues
    d = df.sort_values("date").reset_index(drop=True)
    if d["date"].duplicated().any():
        add("duplicate_dates", "error", d.loc[d["date"].duplicated(), "date"].iloc[0])
    px = d[PRICE_COLS]
    bad = px.isna().any(axis=1) | ((px <= 0).any(axis=1) & (not is_index_like(symbol)))
    if bad.any():
        add("non_positive_price", "error", d.loc[bad, "date"].iloc[0], f"{int(bad.sum())} rows")
    hl = d["high"] < d["low"]
    if hl.any():
        add("high_below_low", "error", d.loc[hl, "date"].iloc[0], f"{int(hl.sum())} rows")
    tol = 1e-6 + 0.001 * d["close"].abs()
    outside = (d["close"] > d["high"] + tol) | (d["close"] < d["low"] - tol) | \
              (d["open"] > d["high"] + tol) | (d["open"] < d["low"] - tol)
    if outside.any():
        add("open_close_outside_range", "warn", d.loc[outside, "date"].iloc[0], f"{int(outside.sum())} rows")
    wk = d["date"].dt.dayofweek >= 5
    if wk.any():
        add("weekend_bar", "warn", d.loc[wk, "date"].iloc[0], f"{int(wk.sum())} rows")

    # Missing stretches: more than 7 calendar days between bars (the longest real closure was 9/11: 6 days).
    gap = d["date"].diff().dt.days
    long_gap = gap > 7
    if long_gap.any():
        i = int(np.argmax(long_gap.to_numpy()))
        add("date_gap", "warn", d["date"].iloc[i], f"{int(long_gap.sum())} gaps, largest {int(gap.max())} days")

    # Jumps with no recorded split.
    ret = d["close"] / d["close"].shift(1)
    no_split = d["split"].fillna(0) == 0
    jump = ((ret > 1 + JUMP_LIMIT) | (ret < 1 / (1 + JUMP_LIMIT))) & no_split
    for i in np.flatnonzero(jump.fillna(False).to_numpy())[:5]:
        guess = _looks_like_split(float(1.0 / ret.iloc[i]))
        # A warning, not an error: on small caps most of these are real moves (trial results, buyouts) that
        # happen to land near a split ratio. They are a list to eyeball, not proof of bad data.
        add("unexplained_jump", "warn", d["date"].iloc[i],
            f"close x{ret.iloc[i]:.3f}" + (f", possible missed {guess:g}-for-1 split" if guess else ""))

    if not is_index_like(symbol):
        first_traded = int(np.argmax((d["volume"] > 0).to_numpy())) if (d["volume"] > 0).any() else len(d)
        if first_traded > 0:
            add("leading_zero_volume", "info", d["date"].iloc[0], f"{first_traded} bars before first trade")
        body = d.iloc[first_traded:]
        if len(body) > 20:
            zero = float((body["volume"] <= 0).mean())
            if zero > 0.05:
                add("zero_volume_days", "warn", detail=f"{zero:.0%} of bars after listing")
        flat = (body["close"].diff() == 0)
        run = flat.groupby((~flat).cumsum()).cumsum()
        if len(run) and run.max() >= 10:
            add("stale_prices", "warn", body["date"].iloc[int(np.argmax(run.to_numpy()))],
                f"close unchanged {int(run.max())} days in a row")
    return issues


def history_vs_filings(first_bar: Dict[str, object], first_filing: Dict[str, object],
                        min_gap_days: int = 365) -> List[Dict]:
    """Symbols whose stored prices start more than ``min_gap_days`` after the company's first earnings filing.

    Yahoo sometimes returns only the recent part of a history (PSNL: 7 bars in December 2026 for a company
    listed since 2019; UTZ: 89 bars). It also happens honestly when a company re-lists after bankruptcy or a
    ticker passes to a new company, so this is a warning to look at, not an error. ``first_bar`` and
    ``first_filing`` map symbol -> date."""
    issues: List[Dict] = []
    for sym, bar in first_bar.items():
        filed = first_filing.get(sym)
        if bar is None or filed is None or pd.isna(bar) or pd.isna(filed):
            continue
        gap = (pd.Timestamp(bar).normalize() - pd.Timestamp(filed).tz_localize(None).normalize()).days
        if gap > min_gap_days:
            issues.append({"symbol": sym, "check": "history_starts_after_filings", "severity": "warn",
                           "date": pd.Timestamp(bar).date().isoformat(),
                           "detail": f"first bar {gap} days after first earnings filing "
                                     f"({pd.Timestamp(filed).date().isoformat()})"})
    return issues


def reconcile(a: pd.DataFrame, b: pd.DataFrame, tolerance: float = 0.005) -> Dict:
    """Compare two sources' closes on the same view. Returns counts and the worst disagreeing dates."""
    if a is None or b is None or not len(a) or not len(b):
        return {"overlap": 0, "mismatch": 0, "mismatch_pct": None, "worst": []}
    m = a[["date", "close"]].merge(b[["date", "close"]], on="date", suffixes=("_a", "_b"))
    if not len(m):
        return {"overlap": 0, "mismatch": 0, "mismatch_pct": None, "worst": []}
    m["diff"] = (m["close_a"] / m["close_b"] - 1.0).abs()
    bad = m[m["diff"] > tolerance]
    worst = bad.nlargest(5, "diff")
    return {"overlap": int(len(m)), "mismatch": int(len(bad)), "mismatch_pct": float(len(bad) / len(m)),
            "worst": [(r.date.date().isoformat(), round(float(r.diff), 4)) for r in worst.itertuples()]}
