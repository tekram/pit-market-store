"""Data computed from the stored bars: the security master, a rebuilt liquid-stock universe by date, and
market breadth (percent above the 50/200-day average, new highs and lows, advance/decline, McClellan)."""
from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from . import adjust as _adjust
from . import config, quality, store

logger = logging.getLogger(__name__)
NON_STOCK_MARKERS = ("^", "=F", "-USD", ".NYB")


def is_stock_like(symbol: str) -> bool:
    return not any(m in symbol for m in NON_STOCK_MARKERS)


def known_funds() -> set:
    """Tickers the Tiingo ticker list marks as ETF or mutual fund (the engine's screen is stocks only). Empty
    when that list has not been fetched (``fetch tiingo-list``, no key needed)."""
    t = store.read_parquet(config.table_path("meta", "tiingo_tickers"))
    if t is None or not len(t):
        return set()
    newest = t.sort_values("end").drop_duplicates("symbol", keep="last")
    return set(newest.loc[newest["asset_type"].isin(["ETF", "Mutual Fund"]), "symbol"])


def build_security_master() -> pd.DataFrame:
    """One row per symbol: best source, first/last bar, bar count, status. ``delisted`` = bars stop more than
    10 days before the newest bar in the store."""
    rows = []
    for sym in store.list_symbols(config.DAILY):
        srcs = store.sources_for(sym)
        df = store.read_parquet(config.bars_path(config.DAILY, srcs[0], sym), columns=["date"])
        if df is None or not len(df):
            continue
        rows.append({"symbol": sym, "source": srcs[0], "all_sources": ",".join(srcs),
                     "first_date": df["date"].min(), "last_date": df["date"].max(), "bars": len(df)})
    m = pd.DataFrame(rows)
    if not len(m):
        return m
    newest = m["last_date"].max()
    m["status"] = np.where(m["last_date"] < newest - pd.Timedelta(days=10), "delisted", "active")
    for extra, cols in (("sec_companies", ["symbol", "cik", "name", "sic", "sic_description"]),
                        ("sec_tickers", ["symbol", "cik", "name"])):
        t = store.read_parquet(config.table_path("meta", extra))
        if t is not None and len(t):
            m = m.merge(t[[c for c in cols if c in t.columns]].drop_duplicates("symbol"), on="symbol", how="left",
                        suffixes=("", "_dup"))
            m = m[[c for c in m.columns if not c.endswith("_dup")]]
            break
    store.write_parquet(m, config.table_path("meta", "securities"))
    store.log_run("meta", "derived", table="securities", rows=len(m),
                  delisted=int((m["status"] == "delisted").sum()))
    return m


def load_wide(symbols: Iterable[str], view: str = "split") -> Dict[str, pd.DataFrame]:
    """close / volume (and raw close) as wide frames, cleaned. One pass over the files."""
    close, volume, raw_close = {}, {}, {}
    for sym in symbols:
        srcs = store.sources_for(sym)
        if not srcs:
            continue
        df = store.read_daily(srcs[0], sym)
        basis = config.SOURCE_BASIS.get(srcs[0], config.BASIS_SPLIT)
        if df is None or len(df) < 30 or basis == config.BASIS_TOTAL:
            continue
        adj = quality.clean(_adjust.adjust(df, basis, view), sym)
        if len(adj) < 30:
            continue
        idx = adj["date"]
        close[sym] = pd.Series(adj["close"].to_numpy(dtype="float32"), index=idx)
        volume[sym] = pd.Series(adj["volume"].to_numpy(dtype="float32"), index=idx)
        raw = _adjust.adjust(df, basis, "raw")
        raw_close[sym] = pd.Series(raw["close"].to_numpy(dtype="float32"), index=raw["date"]).reindex(idx)
    return {"close": pd.DataFrame(close).sort_index(), "volume": pd.DataFrame(volume).sort_index(),
            "raw_close": pd.DataFrame(raw_close).sort_index()}


def liquid_universe_history(wide: Dict[str, pd.DataFrame], *, min_price: float = 5.0,
                            min_avg_volume: float = 500_000, window: int = 20,
                            name: str = "liquid_us") -> pd.DataFrame:
    """Rebuild the engine's screen (price > $5, average volume > 500K) for every past month-end from stored bars,
    using the price as it traded then (raw), so a stock that later split 10-for-1 is judged on its real price.
    Stored as a monthly snapshot universe, dated the month's last session and computed from that day's close: use
    it from the NEXT session on. Funds are dropped using the vendor ticker list's current asset type."""
    raw_close, volume = wide["raw_close"], wide["volume"]
    funds = known_funds()
    cols = [c for c in raw_close.columns if is_stock_like(c) and c not in funds]
    raw_close = raw_close[cols]
    # Stored volume is split-restated; turn it back into shares as traded on the day.
    ratio = (wide["close"][cols] / raw_close).replace([np.inf, -np.inf], np.nan)
    raw_volume = volume[cols] * ratio
    avg_vol = raw_volume.rolling(window, min_periods=window).mean()
    ok = (raw_close > min_price) & (avg_vol > min_avg_volume)
    month_ends = ok.groupby([ok.index.year, ok.index.month]).tail(1)
    rows = [{"date": day, "symbol": sym} for day, row in month_ends.iterrows() for sym in row.index[row.to_numpy()]]
    out = pd.DataFrame(rows)
    if len(out):
        store.write_parquet(out, config.universe_path(name))
        store.log_run("universe", "derived", name=name, rows=len(out), snapshots=int(out["date"].nunique()))
    return out


def breadth(wide: Dict[str, pd.DataFrame], members: Optional[pd.DataFrame] = None, *, prefix: str = "breadth",
            min_names: int = 200, nominal_size: Optional[int] = None) -> pd.DataFrame:
    """Daily breadth over a universe.

    ``members``: optional boolean frame (dates x symbols) saying who is in the universe each day (use
    ``membership_mask``). Without it, every symbol counts from its first bar.
    Columns: n, advancing, declining, adv_dec_net, pct_above_sma50, pct_above_sma200, new_highs, new_lows,
    nh_nl_net, nh_nl_net_10d_sum, mco (EMA19 - EMA39 of net advances), mcsi (running sum of mco).
    """
    close = wide["close"]
    close = close[[c for c in close.columns if is_stock_like(c)]]
    live = close.notna()
    if members is not None:
        live &= members.reindex(index=close.index, columns=close.columns).fillna(False).astype(bool)
    chg = close.diff()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    hi = close.rolling(252, min_periods=200).max()
    lo = close.rolling(252, min_periods=200).min()
    n = live.sum(axis=1)
    out = pd.DataFrame({"n": n})
    out["advancing"] = ((chg > 0) & live).sum(axis=1)
    out["declining"] = ((chg < 0) & live).sum(axis=1)
    out["adv_dec_net"] = out["advancing"] - out["declining"]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["pct_above_sma50"] = 100.0 * ((close > sma50) & live).sum(axis=1) / (sma50.notna() & live).sum(axis=1)
        out["pct_above_sma200"] = 100.0 * ((close > sma200) & live).sum(axis=1) / (sma200.notna() & live).sum(axis=1)
    out["new_highs"] = ((close >= hi) & live).sum(axis=1)
    out["new_lows"] = ((close <= lo) & live).sum(axis=1)
    out["nh_nl_net"] = out["new_highs"] - out["new_lows"]
    out["nh_nl_net_10d_sum"] = out["nh_nl_net"].rolling(10, min_periods=10).sum()
    out = out[out["n"] >= min_names]
    # Ratio-adjusted net advances (per 1000 issues) so the oscillator is comparable as the universe grows.
    rana = 1000.0 * out["adv_dec_net"] / (out["advancing"] + out["declining"]).replace(0, np.nan)
    out["mco"] = rana.ewm(span=19, adjust=False).mean() - rana.ewm(span=39, adjust=False).mean()
    out["mcsi"] = out["mco"].cumsum()
    # Plain-count version (EMA19 - EMA39 of advancing minus declining): the scale the live engine's McClellan
    # thresholds were set on. Only comparable across time for a universe of fixed size (the S&P 500).
    # ``nominal_size`` (500 for the S&P 500): scale each day's count up to the full index, so a day on which the
    # store holds only 350 of the 500 members is not read as a weaker market. ``coverage`` says how much was held.
    net = out["adv_dec_net"].astype(float)
    if nominal_size:
        out["coverage"] = (out["n"] / float(nominal_size)).clip(upper=1.0)
        net = net * float(nominal_size) / out["n"].clip(lower=1)
    out["mco_raw"] = net.ewm(span=19, adjust=False).mean() - net.ewm(span=39, adjust=False).mean()
    out["mcsi_raw"] = out["mco_raw"].cumsum()
    out = out.replace([np.inf, -np.inf], np.nan)
    for col in out.columns:
        s = out[col].dropna().rename("value").reset_index().rename(columns={"index": "date"})
        s.columns = ["date", "value"]
        s["available"], s["source"] = s["date"], "derived"
        store.write_parquet(s, config.series_path(f"{prefix}_{col}"))
    store.log_run("series", "derived", prefix=prefix, days=len(out))
    return out


def membership_mask(universe_name: str, index: pd.DatetimeIndex, columns: Iterable[str]) -> pd.DataFrame:
    """Boolean dates x symbols frame from a stored universe (interval or snapshot kind)."""
    df = store.read_parquet(config.universe_path(universe_name))
    cols = list(columns)
    mask = pd.DataFrame(False, index=index, columns=cols)
    if df is None or not len(df):
        return mask
    if "start" in df.columns:
        for r in df[df["symbol"].isin(cols)].itertuples():
            end = r.end if pd.notna(r.end) else index.max() + pd.Timedelta(days=1)
            mask.loc[(index >= r.start) & (index < end), r.symbol] = True
        return mask
    # Snapshot universe: each snapshot holds until the next one.
    snaps = sorted(df["date"].unique())
    by_day = {d: set(g) for d, g in df.groupby("date")["symbol"]}
    pos = np.searchsorted(np.array(snaps, dtype="datetime64[ns]"), index.to_numpy(), side="right") - 1
    col_pos = {c: i for i, c in enumerate(cols)}
    arr = np.zeros((len(index), len(cols)), dtype=bool)
    for k, snap in enumerate(snaps):
        rows = np.flatnonzero(pos == k)
        hit = [col_pos[c] for c in by_day[snap] if c in col_pos]
        if len(rows) and hit:
            arr[np.ix_(rows, hit)] = True
    return pd.DataFrame(arr, index=index, columns=cols)
