"""Company reference data as it was known on a past day, computed from SEC filings in the store.

``sector_from_sic``      SIC code -> one of 11 sector names (the company's CURRENT code: no sector history)
``quarters(symbol)``     quarterly revenue, margins, EPS, net income with the date each became public
                         (first-reported values; Q4 = full year minus three quarters, visible at the 10-K)
``snapshot(symbol, day, raw_close)``   market cap, float, year-over-year growth, ROE as of ``day``
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import api, config, store

logger = logging.getLogger(__name__)

REVENUE_TAGS = ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet")
SHARES_TAGS = ("EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding")

# SIC code ranges -> 11 familiar sector names. First match wins; order matters.
_SIC_SECTORS = (
    ((6798, 6798), "Real Estate"), ((6500, 6599), "Real Estate"),
    ((6000, 6799), "Financial"),
    ((4900, 4991), "Utilities"),
    ((1300, 1399), "Energy"), ((2900, 2999), "Energy"), ((4600, 4619), "Energy"), ((1200, 1299), "Energy"),
    ((2833, 2836), "Healthcare"), ((3841, 3851), "Healthcare"), ((8000, 8099), "Healthcare"),
    ((8731, 8734), "Healthcare"), ((5912, 5912), "Healthcare"), ((6324, 6324), "Healthcare"),
    ((4800, 4899), "Communication Services"), ((2710, 2741), "Communication Services"),
    ((7810, 7841), "Communication Services"),
    ((3570, 3579), "Technology"), ((3660, 3679), "Technology"), ((3690, 3699), "Technology"),
    ((7370, 7379), "Technology"), ((3810, 3829), "Technology"),
    ((1000, 1099), "Basic Materials"), ((1400, 1499), "Basic Materials"), ((2600, 2699), "Basic Materials"),
    ((2800, 2899), "Basic Materials"), ((3300, 3399), "Basic Materials"), ((800, 899), "Basic Materials"),
    ((100, 299), "Consumer Defensive"), ((2000, 2199), "Consumer Defensive"), ((5140, 5149), "Consumer Defensive"),
    ((5400, 5499), "Consumer Defensive"), ((5331, 5331), "Consumer Defensive"), ((2840, 2844), "Consumer Defensive"),
    ((2200, 2399), "Consumer Cyclical"), ((2500, 2599), "Consumer Cyclical"), ((3000, 3199), "Consumer Cyclical"),
    ((3630, 3659), "Consumer Cyclical"), ((3710, 3716), "Consumer Cyclical"), ((3940, 3949), "Consumer Cyclical"),
    ((5200, 5399), "Consumer Cyclical"), ((5500, 5999), "Consumer Cyclical"), ((7000, 7099), "Consumer Cyclical"),
    ((7900, 7999), "Consumer Cyclical"), ((1520, 1531), "Consumer Cyclical"),
    ((1500, 1799), "Industrials"), ((3400, 3569), "Industrials"), ((3580, 3629), "Industrials"),
    ((3720, 3799), "Industrials"), ((4000, 4799), "Industrials"), ((5000, 5199), "Industrials"),
    ((7300, 7399), "Industrials"), ((8700, 8799), "Industrials"), ((2400, 2499), "Industrials"),
)


MIN_PLAUSIBLE_CAP, MAX_PLAUSIBLE_CAP = 5e6, 6e12


def sector_from_sic(sic) -> Optional[str]:
    try:
        code = int(str(sic).strip())
    except (TypeError, ValueError):
        return None
    for (lo, hi), name in _SIC_SECTORS:
        if lo <= code <= hi:
            return name
    return None


def company_profiles() -> Dict[str, Dict[str, Any]]:
    df = store.read_parquet(config.table_path("meta", "sec_companies"))
    if df is None or not len(df):
        return {}
    out = {}
    for r in df.itertuples():
        out[r.symbol] = {"sector": sector_from_sic(r.sic), "industry": getattr(r, "sic_description", None),
                         "sic": r.sic}
    return out


def _facts_path(symbol: str):
    return config.root() / "fundamentals" / f"{config.symbol_to_filename(symbol.upper())}.parquet"


def _facts_stamp(symbol: str) -> Optional[int]:
    """Changes whenever the company's filings file is rewritten (None = no file)."""
    try:
        return _facts_path(symbol).stat().st_mtime_ns
    except OSError:
        return None


_FACTS: Dict[str, tuple] = {}          # symbol -> (file stamp, frame): a replay asks for the same file every day
_INSTANTS: Dict[tuple, tuple] = {}     # (symbol, tags) -> (file stamp, filed days, values)


def _facts(symbol: str) -> Optional[pd.DataFrame]:
    sym = symbol.upper()
    stamp = _facts_stamp(sym)
    if stamp is None:
        return None
    hit = _FACTS.get(sym)
    if hit is None or hit[0] != stamp:
        if len(_FACTS) > 6000:
            _FACTS.clear()
            _INSTANTS.clear()
        df = store.read_parquet(_facts_path(sym))
        hit = _FACTS[sym] = (stamp, df if df is not None and len(df) else None)
    return hit[1]


def _first_reported(df: pd.DataFrame) -> pd.DataFrame:
    """For each (concept, period) keep the FIRST filing: the number the market saw on the day, not a later
    restatement. ``filed`` of that row is the day it became public."""
    return df.sort_values("filed").drop_duplicates(["concept", "period_start", "period_end"], keep="first")


def _flows(df: pd.DataFrame, tags) -> pd.DataFrame:
    """Duration facts for the first tag (by priority) that has each period: period_start, period_end, value,
    filed, days."""
    f = df[df["concept"].isin(tags) & df["period_start"].notna()].copy()
    if not len(f):
        return f
    f["prio"] = f["concept"].map({t: i for i, t in enumerate(tags)})
    f = f.sort_values(["period_start", "period_end", "prio", "filed"]) \
         .drop_duplicates(["period_start", "period_end"], keep="first")
    f["days"] = (f["period_end"] - f["period_start"]).dt.days
    return f[["period_start", "period_end", "value", "filed", "days"]]


def quarterly_values(df: pd.DataFrame, tags) -> pd.DataFrame:
    """One row per fiscal quarter: period_end, value, filed. Companies report Q1-Q3 as quarters but the fourth
    quarter only inside the annual figure, so Q4 = full year - the three quarters, public when the annual report
    was filed."""
    f = _flows(_first_reported(df), tags)
    if not len(f):
        return pd.DataFrame(columns=["period_end", "value", "filed"])
    q = f[(f["days"] >= 80) & (f["days"] <= 100)][["period_start", "period_end", "value", "filed"]]
    rows = [q[["period_end", "value", "filed"]]]
    have = set(q["period_end"])
    for y in f[(f["days"] >= 350) & (f["days"] <= 380)].itertuples():
        if y.period_end in have:
            continue
        inside = q[(q["period_start"] >= y.period_start - pd.Timedelta(days=5)) & (q["period_end"] < y.period_end)]
        if len(inside) == 3:
            rows.append(pd.DataFrame({"period_end": [y.period_end], "value": [y.value - inside["value"].sum()],
                                      "filed": [max(y.filed, inside["filed"].max())]}))
    out = pd.concat(rows, ignore_index=True)
    return out.drop_duplicates("period_end").sort_values("period_end").reset_index(drop=True)


def quarters(symbol: str) -> List[Dict[str, Any]]:
    """Quarter rows in the shape ``features["fq_quarters"]`` expects (revenue, gross_margin, operating_margin,
    eps, net_income, period_end, visible_from). Margins in percent."""
    df = _facts(symbol)
    if df is None:
        return []
    rev = quarterly_values(df, REVENUE_TAGS).rename(columns={"value": "revenue"})
    if not len(rev):
        return []
    out = rev
    for name, tags in (("gross_profit", ("GrossProfit",)), ("operating_income", ("OperatingIncomeLoss",)),
                       ("net_income", ("NetIncomeLoss",)), ("eps", ("EarningsPerShareDiluted",
                                                                    "EarningsPerShareBasic"))):
        v = quarterly_values(df, tags).rename(columns={"value": name, "filed": f"filed_{name}"})
        out = out.merge(v, on="period_end", how="left")
    filed_cols = [c for c in out.columns if c.startswith("filed")]
    # a metric the company never reports leaves an all-empty column of the wrong type: force dates before max
    out["visible_from"] = out[filed_cols].apply(pd.to_datetime, errors="coerce").max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["gross_margin"] = 100.0 * out["gross_profit"] / out["revenue"].where(out["revenue"] != 0)
        out["operating_margin"] = 100.0 * out["operating_income"] / out["revenue"].where(out["revenue"] != 0)
    rows = []
    for r in out.itertuples():
        rows.append({"period_end": r.period_end.date().isoformat(), "visible_from": r.visible_from.date().isoformat(),
                     **{k: (None if pd.isna(getattr(r, k)) else float(getattr(r, k)))
                        for k in ("revenue", "gross_margin", "operating_margin", "eps", "net_income")}})
    return rows


def _quarters_cache_path():
    return config.root() / "_cache" / "quarters_v1.parquet"


def quarters_cached(symbols) -> Dict[str, List[Dict[str, Any]]]:
    """``quarters`` for many symbols, kept on disk between runs (building one takes a fraction of a second;
    a replay asks for a few thousand). A company whose filings file changed since is rebuilt."""
    import json
    path = _quarters_cache_path()
    old = store.read_parquet(path)
    have: Dict[str, tuple] = {}
    if old is not None and len(old):
        have = {s: (int(m), r) for s, m, r in zip(old["symbol"], old["stamp"], old["rows"])}
    out: Dict[str, List[Dict[str, Any]]] = {}
    fresh = []
    for sym in sorted({s.upper() for s in symbols}):
        stamp = _facts_stamp(sym)
        if stamp is None:
            out[sym] = []
            continue
        hit = have.get(sym)
        if hit is not None and hit[0] == stamp:
            out[sym] = json.loads(hit[1])
            continue
        out[sym] = quarters(sym)
        fresh.append({"symbol": sym, "stamp": stamp, "rows": json.dumps(out[sym])})
    if fresh:
        store.upsert(path, pd.DataFrame(fresh), ["symbol"])
    return out


def visible(rows: List[Dict[str, Any]], day: date, max_quarters: int = 16) -> List[Dict[str, Any]]:
    iso = day.isoformat()
    return [r for r in rows if r["visible_from"] <= iso][-max_quarters:]


def _yoy(vis: List[Dict[str, Any]], key: str) -> Optional[float]:
    """Newest visible quarter vs the quarter ending about a year before it, in percent."""
    have = [r for r in vis if r.get(key) is not None]
    if not have:
        return None
    last = have[-1]
    end = pd.Timestamp(last["period_end"])
    for r in have[:-1]:
        if abs((end - pd.Timestamp(r["period_end"])).days - 365) <= 20:
            base = r[key]
            # A fourth quarter is the annual figure minus three quarters: a true zero can come out as 1e-17,
            # and growth over it as 1e18 percent. Below half a cent (EPS) or a dollar there is no base.
            if base and base > (0.005 if key == "eps" else 1.0):
                return 100.0 * (last[key] / base - 1.0)
    return None


def _newest_period(f: pd.DataFrame) -> pd.DataFrame:
    """Rows in filing order, each carrying the value of the newest PERIOD filed so far. "Latest filed" alone is
    wrong: an amended annual report filed a year late restates an old figure and would replace the current one."""
    f = f.sort_values(["filed", "period_end"], kind="stable")
    pe = pd.to_datetime(f["period_end"]).to_numpy()
    val = f["value"].to_numpy(dtype=float)
    best_val, best_pe = np.empty(len(f)), np.empty(len(f), dtype=pe.dtype)
    cur = -1
    for i in range(len(f)):
        if cur < 0 or pe[i] >= pe[cur]:
            cur = i
        best_val[i], best_pe[i] = val[cur], pe[cur]
    return pd.DataFrame({"filed": pd.to_datetime(f["filed"]).to_numpy(), "value": best_val, "period_end": best_pe})


def _latest_instant_row(df: pd.DataFrame, tags, day: pd.Timestamp, symbol: Optional[str] = None):
    """(value, period_end) of the newest period of ``tags`` among facts filed on or before ``day``, or None.
    With ``symbol`` the prepared rows are kept between calls (a replay asks the same company every day)."""
    if symbol is None:
        t = _newest_period(df[df["concept"].isin(tags)])
    else:
        key, stamp = (symbol.upper(), tuple(tags)), _facts_stamp(symbol)
        hit = _INSTANTS.get(key)
        if hit is None or hit[0] != stamp:
            hit = _INSTANTS[key] = (stamp, _newest_period(df[df["concept"].isin(tags)]))
        t = hit[1]
    n = int(np.searchsorted(t["filed"].to_numpy(), np.datetime64(pd.Timestamp(day)), side="right"))
    if not n:
        return None
    return float(t["value"].iloc[n - 1]), pd.Timestamp(t["period_end"].iloc[n - 1])


def _latest_instant(df: pd.DataFrame, tags, day: pd.Timestamp, symbol: Optional[str] = None) -> Optional[float]:
    got = _latest_instant_row(df, tags, day, symbol)
    return None if got is None else got[0]


def float_shares_at_measurement(dollars: float, measured: pd.Timestamp, raw: Optional[pd.DataFrame],
                                day) -> Optional[float]:
    """The 10-K's public float is dollars at the price of its measurement day (the end of the second fiscal
    quarter). Shares = dollars / the raw close of THAT day, carried to ``day`` through any split since.
    ``raw``: unadjusted daily bars (close, split). None when the price of that day is not stored."""
    if raw is None or not len(raw) or not dollars or dollars <= 0:
        return None
    idx = pd.to_datetime(raw["date"] if "date" in raw.columns else raw.index)
    close, split = raw["close"].to_numpy(dtype=float), raw["split"].to_numpy(dtype=float)
    upto = np.flatnonzero(idx <= measured)
    if not len(upto) or (measured - idx[upto[-1]]).days > 10 or not close[upto[-1]] > 0:
        return None
    k = 1.0
    for s in split[(idx > measured) & (idx <= pd.Timestamp(day))]:
        if s > 0 and s != 1.0:
            k *= s
    return dollars / close[upto[-1]] * k


MAX_PLAUSIBLE_ROE_PCT = 1000.0      # beyond this the equity figure is a sliver or a mis-tag, not a return


def snapshot(symbol: str, day: date, raw_close: Optional[float], quarter_rows: Optional[List[dict]] = None,
             raw: Optional[pd.DataFrame] = None
             ) -> Dict[str, Any]:
    """The feature keys the stock rules read, as known on ``day``. Missing inputs leave the key out, so the rule
    says "no data" instead of guessing."""
    df = _facts(symbol)
    out: Dict[str, Any] = {}
    if df is None:
        return out
    ts = pd.Timestamp(day)
    vis = visible(quarter_rows if quarter_rows is not None else quarters(symbol), day)
    if vis:
        out["fq_quarters"] = vis
    shares = _latest_instant(df, SHARES_TAGS, ts, symbol)
    # Filers mis-scale share counts (thousands, millions) and foreign issuers report ordinary shares while the US
    # line trades in depositary receipts: an implausible market cap is left out rather than fed to a rule.
    if shares and raw_close and not (MIN_PLAUSIBLE_CAP <= shares * raw_close <= MAX_PLAUSIBLE_CAP):
        shares = None
    if shares and raw_close:
        out["market_cap"] = out["fv_market_cap"] = shares * raw_close
        out["fv_shares_outstanding"] = shares
    public_float = _latest_instant(df, ("EntityPublicFloat",), ts, symbol)
    if public_float and raw_close and shares:
        # Reported once a year in dollars at the price of the report's measurement date. With the raw bars the
        # share count uses that day's price; without them, today's price (rough when the stock has moved).
        fact = _latest_instant_row(df, ("EntityPublicFloat",), ts, symbol) if raw is not None else None
        exact = float_shares_at_measurement(fact[0], fact[1], raw, day) if fact else None
        out["float_shares"] = out["fv_float_shares"] = min(exact if exact else public_float / raw_close, shares)
    for key, src in (("fv_eps_growth_qoq", "eps"), ("fv_sales_growth_qoq", "revenue")):
        g = _yoy(vis, src)
        if g is not None:
            out[key] = g
    ni = [r["net_income"] for r in vis[-4:] if r.get("net_income") is not None]
    equity = _latest_instant(df, ("StockholdersEquity",), ts, symbol)
    if len(ni) == 4 and equity and equity > 0 and abs(100.0 * sum(ni) / equity) <= MAX_PLAUSIBLE_ROE_PCT:
        out["fv_roe_pct"] = 100.0 * sum(ni) / equity
    if out:
        out["fv_as_of"] = day          # computed for this very day from filings public by then
        out["fv_source"] = "sec_filings"
    return out
