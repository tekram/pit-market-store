"""Read API. Every function takes ``as_of`` and returns nothing dated after it.

    from pitstore import api
    px   = api.bars(["AAPL", "MSFT"], start="2015-01-01", adjust="split")      # {symbol: DataFrame}
    wide = api.panel("close", api.universe("sp500", as_of="2012-06-29"), end="2012-06-29", adjust="total")
    vix  = api.series("VIX3M")
    ed   = api.earnings_dates("AAPL", as_of="2019-01-02")
"""
from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Sequence, Union

import pandas as pd

from . import adjust as _adjust
from . import config, quality, store

logger = logging.getLogger(__name__)
DateLike = Union[str, pd.Timestamp, None]


class MissingData(Exception):
    def __init__(self, missing: Sequence[str]):
        self.missing = list(missing)
        super().__init__(f"{len(self.missing)} symbols not in the store: {', '.join(self.missing[:15])}"
                         + (" ..." if len(self.missing) > 15 else ""))


def _ts(d: DateLike) -> Optional[pd.Timestamp]:
    return None if d is None else pd.Timestamp(d).tz_localize(None).normalize()


def _as_list(symbols: Union[str, Iterable[str]]) -> List[str]:
    if isinstance(symbols, str):
        return [symbols.upper()]
    return [str(s).upper() for s in symbols]


# ── Prices ────────────────────────────────────────────────────────────────────────────────────────────────────
def bars(symbols: Union[str, Iterable[str]], start: DateLike = None, end: DateLike = None, *,
         adjust: str = "split", as_of: DateLike = None, source: Optional[str] = None, clean: bool = True,
         min_bars: int = 0, on_missing: str = "skip") -> Dict[str, pd.DataFrame]:
    """Daily bars per symbol, indexed by date.

    adjust      "split" (default), "total" (dividends reinvested) or "raw" (as traded).
    as_of       knowledge date: no bar after it, and no split/dividend after it restates earlier prices.
                Defaults to ``end``. Pass it whenever a backtest steps through time.
    source      force one source; default = best available per symbol (config.source_priority()).
    clean       drop broken and pre-listing bars (quality.clean).
    on_missing  "skip" (log and leave the symbol out) or "raise" (MissingData listing every absent symbol).
    """
    start, end, as_of = _ts(start), _ts(end), _ts(as_of)
    cut = as_of if as_of is not None else end
    out: Dict[str, pd.DataFrame] = {}
    missing: List[str] = []
    for sym in _as_list(symbols):
        src = source if source else next(iter(store.sources_for(sym)), None)
        df = store.read_daily(src, sym) if src else None
        if df is None or not len(df):
            missing.append(sym)
            continue
        basis = config.SOURCE_BASIS.get(src, config.BASIS_SPLIT)
        view = adjust
        if basis == config.BASIS_TOTAL and adjust != "total":
            raise ValueError(f"{sym}: only a dividend-adjusted legacy copy exists (source {src}); "
                             f"fetch it from a raw/split source or read with adjust='total'")
        df = _adjust.adjust(df, basis, view, cut)
        if clean:
            df = quality.clean(df, sym)
        if start is not None:
            df = df[df["date"] >= start]
        if end is not None:
            df = df[df["date"] <= end]
        if len(df) < max(min_bars, 1):
            missing.append(sym)
            continue
        df = df.set_index("date")
        df.attrs.update(symbol=sym, source=src, adjust=view)
        out[sym] = df
    if missing:
        if on_missing == "raise":
            raise MissingData(missing)
        logger.warning("datastore: %d of %d symbols missing (%s%s)", len(missing), len(missing) + len(out),
                       ", ".join(missing[:10]), " ..." if len(missing) > 10 else "")
    return out


def panel(field: str, symbols: Union[str, Iterable[str]], start: DateLike = None, end: DateLike = None,
          **kwargs) -> pd.DataFrame:
    """Wide table: dates down, symbols across, one field (open/high/low/close/volume)."""
    data = bars(symbols, start, end, **kwargs)
    if not data:
        return pd.DataFrame()
    return pd.DataFrame({s: d[field] for s, d in data.items()}).sort_index()


def intraday(symbol: str, freq: str = "1h", start: DateLike = None, end: DateLike = None, *,
             source: Optional[str] = None, tz: str = "America/New_York") -> pd.DataFrame:
    """Intraday bars, index = bar start in ``tz``. Split-restated to the latest stored split; no dividends."""
    sym = symbol.upper()
    src = source if source else next(iter(store.sources_for(sym, freq)), None)
    df = store.read_intraday(freq, src, sym) if src else None
    if df is None or not len(df):
        return pd.DataFrame(columns=store.INTRADAY_COLS[1:])
    df = df.set_index(df["ts"].dt.tz_convert(tz)).drop(columns="ts")
    if start is not None:
        df = df[df.index >= pd.Timestamp(start, tz=tz)]
    if end is not None:
        df = df[df.index < pd.Timestamp(end, tz=tz) + pd.Timedelta(days=1)]
    return df


def insider_trades(symbols: Union[str, Iterable[str], None] = None, start: DateLike = None, end: DateLike = None,
                   as_of: DateLike = None, codes: Optional[Sequence[str]] = None,
                   columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Insider transactions from SEC Forms 3/4/5 (2006+), one row per transaction line.

    ``start`` / ``end`` / ``as_of`` all work on ``available``: the first session a daily backtest may act on the
    filing (the business day after it was filed). ``symbols=None`` returns every company, including ones no longer
    listed (their prices are not in the store). ``codes=("P",)`` keeps open-market purchases only; see
    ``sources.insiders.open_market_buys`` and ``cluster_buys`` for the usual screens.
    Tickers are as typed on the form on the filing date: a renamed company appears under its old ticker."""
    from .sources import insiders as _ins
    want = None if symbols is None else sorted(set(_as_list(symbols)))
    d = config.root() / _ins.TABLE
    lo, hi = _ts(start), _ts(end)
    cut = _ts(as_of)
    if cut is not None:
        hi = cut if hi is None else min(hi, cut)
    asked = columns
    if columns is not None and "available" not in columns:
        columns = list(columns) + ["available"]          # the date filters below work on it; dropped at the end
    parts = []
    for p in sorted(d.glob("*.parquet")) if d.exists() else []:
        year = int(p.stem)                       # filing year; ``available`` can spill one day into the next
        if (lo is not None and year < lo.year - 1) or (hi is not None and year > hi.year):
            continue
        filters = []
        if want is not None:
            filters.append(("symbol", "in", want))
        if codes:
            filters.append(("code", "in", list(codes)))
        parts.append(pd.read_parquet(p, filters=filters or None, columns=columns))
    # The newest months come from the day-by-day Form 4 feed (sources/insiders_daily.py) until the SEC's quarterly
    # file covers them; a filing present in both is taken from the quarterly file.
    daily_dir = config.root() / "insiders_daily"
    if daily_dir.exists():
        dcols = None if columns is None else sorted(set(columns) | {"accession", "filed"})
        qdir_years = [int(p.stem) for p in d.glob("*.parquet")] if d.exists() else []
        covered = None
        if qdir_years:
            covered = pd.read_parquet(d / f"{max(qdir_years)}.parquet", columns=["filed"])["filed"].max()
        for p in sorted(daily_dir.glob("*.parquet")):
            year = int(p.stem)
            if (lo is not None and year < lo.year - 1) or (hi is not None and year > hi.year):
                continue
            filters = []
            if want is not None:
                filters.append(("symbol", "in", want))
            if codes:
                filters.append(("code", "in", list(codes)))
            extra = pd.read_parquet(p, filters=filters or None, columns=dcols)
            if covered is not None:
                extra = extra[extra["filed"] > covered]
            if len(extra):
                parts.append(extra if columns is None else extra[columns])
    if not parts:
        return pd.DataFrame(columns=asked or _ins.COLUMNS)
    out = pd.concat(parts, ignore_index=True)
    if "available" in out.columns:
        if lo is not None:
            out = out[out["available"] >= lo]
        if hi is not None:
            out = out[out["available"] <= hi]
        out = out.sort_values([c for c in ("available", "symbol") if c in out.columns])
    if asked is not None:
        out = out[list(asked)]
    return out.reset_index(drop=True)


def data_version() -> str:
    """Stamp of the store's current state; save it next to every backtest result."""
    return store.data_version()


def coverage(symbols: Union[str, Iterable[str]]) -> pd.DataFrame:
    """Per symbol: best source, first/last bar, bar count. Symbols not in the store show source = None."""
    rows = []
    for sym in _as_list(symbols):
        srcs = store.sources_for(sym)
        df = store.read_daily(srcs[0], sym) if srcs else None
        rows.append({"symbol": sym, "source": srcs[0] if srcs else None, "all_sources": ",".join(srcs),
                     "first": None if df is None or not len(df) else df["date"].min(),
                     "last": None if df is None or not len(df) else df["date"].max(),
                     "bars": 0 if df is None else len(df)})
    return pd.DataFrame(rows)


# ── Universe (who was tradable / in the index on a past date) ─────────────────────────────────────────────────
def universe(name: str, as_of: DateLike = None) -> List[str]:
    """Members of a named universe on ``as_of`` (default: latest).

    Interval universes (``sp500``): rows symbol/start/end. Snapshot universes (``screen_daily``): the most recent
    dated snapshot on or before ``as_of``. ``listed`` = every symbol with bars in the store around that date,
    delisted names included, from the security master.
    """
    when = _ts(as_of) or pd.Timestamp.today().normalize()
    if name == "listed":
        m = securities()
        if not len(m):
            return []
        live = (m["first_date"] <= when) & (m["last_date"] >= when - pd.Timedelta(days=10))
        return sorted(m.loc[live & ~m["symbol"].str.startswith("^"), "symbol"])
    df = store.read_parquet(config.universe_path(name))
    if df is None or not len(df):
        raise KeyError(f"universe {name!r} is not in the store (have: {', '.join(universes()) or 'none'})")
    if "start" in df.columns:
        live = (df["start"] <= when) & (df["end"].isna() | (df["end"] > when))
        return sorted(df.loc[live, "symbol"].unique())
    past = df[df["date"] <= when]
    if not len(past):
        return []
    return sorted(past.loc[past["date"] == past["date"].max(), "symbol"].unique())


def universe_history(name: str) -> pd.DataFrame:
    df = store.read_parquet(config.universe_path(name))
    if df is None:
        raise KeyError(name)
    return df


def universes() -> List[str]:
    d = config.root() / "universe"
    return sorted(p.stem for p in d.glob("*.parquet")) if d.exists() else []


def securities() -> pd.DataFrame:
    """Security master: one row per symbol with first/last bar, status, CIK, name."""
    df = store.read_parquet(config.table_path("meta", "securities"))
    return df if df is not None else pd.DataFrame(columns=["symbol", "first_date", "last_date", "status"])


# ── Series (VIX family, rates, credit spreads, factors, breadth) ──────────────────────────────────────────────
def series(name: str, start: DateLike = None, end: DateLike = None, as_of: DateLike = None,
           field: str = "value") -> pd.Series:
    """One time series by name. A row is visible from its ``available`` date (the day the number was public),
    which for daily market data is the date itself and for lagged releases is later."""
    df = store.read_parquet(config.series_path(name))
    if df is None or not len(df):
        raise KeyError(f"series {name!r} is not in the store")
    cut = _ts(as_of)
    if cut is not None:
        df = df[df["available"] <= cut] if "available" in df.columns else df[df["date"] <= cut]
    if start is not None:
        df = df[df["date"] >= _ts(start)]
    if end is not None:
        df = df[df["date"] <= _ts(end)]
    return df.set_index("date")[field].rename(name)


def series_names() -> List[str]:
    d = config.root() / "series"
    return sorted(config.filename_to_symbol(p.stem) for p in d.glob("*.parquet")) if d.exists() else []


# ── Filings-based data ────────────────────────────────────────────────────────────────────────────────────────
def earnings_dates(symbols: Union[str, Iterable[str], None] = None, as_of: DateLike = None) -> pd.DataFrame:
    """Earnings announcement dates (SEC 8-K item 2.02): symbol, date, accepted (UTC), session (bmo/amc/rth)."""
    df = store.read_parquet(config.table_path("earnings", "dates"))
    if df is None:
        return pd.DataFrame(columns=["symbol", "date", "accepted", "session", "source"])
    if symbols is not None:
        df = df[df["symbol"].isin(_as_list(symbols))]
    if as_of is not None:
        df = df[df["date"] <= _ts(as_of)]
    return df.reset_index(drop=True)


def fundamentals(symbol: str, as_of: DateLike = None, concepts: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """As-reported facts for one company, as known on ``as_of``: for each (concept, period) the value from the
    latest filing made on or before ``as_of``. Restatements filed later are invisible, as they were then."""
    df = store.read_parquet(config.root() / "fundamentals" / f"{config.symbol_to_filename(symbol.upper())}.parquet")
    if df is None:
        return pd.DataFrame()
    if concepts:
        df = df[df["concept"].isin(concepts)]
    if as_of is not None:
        df = df[df["filed"] <= _ts(as_of)]
    df = df.sort_values("filed").drop_duplicates(["concept", "period_start", "period_end"], keep="last")
    return df.sort_values(["concept", "period_end"]).reset_index(drop=True)


def short_volume(symbols: Union[str, Iterable[str]], start: DateLike = None, end: DateLike = None) -> pd.DataFrame:
    """FINRA daily short-sale volume: date, symbol, short_volume, total_volume. Covers trades reported to
    FINRA facilities (off-exchange) only: ``total_volume`` is NOT the stock's full volume, and this is short
    SELLING flow, not short interest. Use short_volume / total_volume as a ratio."""
    want = set(_as_list(symbols))
    d = config.root() / "short_volume"
    lo, hi = _ts(start), _ts(end)
    parts = []
    for p in sorted(d.glob("*.parquet")) if d.exists() else []:
        year = int(p.stem)
        if (lo is not None and year < lo.year) or (hi is not None and year > hi.year):
            continue
        df = pd.read_parquet(p, filters=[("symbol", "in", sorted(want))])
        parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["date", "symbol", "short_volume", "short_exempt_volume", "total_volume"])
    out = pd.concat(parts, ignore_index=True)
    if lo is not None:
        out = out[out["date"] >= lo]
    if hi is not None:
        out = out[out["date"] <= hi]
    return out.sort_values(["symbol", "date"]).reset_index(drop=True)


EXPECTED_EARNINGS_STALE_DAYS = 5      # an entry the calendar stopped listing this long before as_of is dropped


def expected_earnings(symbols: Union[str, Iterable[str], None] = None, as_of: DateLike = None) -> pd.DataFrame:
    """Upcoming earnings dates as the calendar showed them on ``as_of`` (default today): symbol, date, session
    (bmo / amc / unknown), first_seen, last_seen. Only dates on or after ``as_of``, only entries first seen by then
    and still listed within the few days before it. No history before the day the calendar was first fetched."""
    from .sources import earnings_calendar
    cols = ["symbol", "date", "session", "first_seen", "last_seen"]
    df = store.read_parquet(earnings_calendar.path())
    if df is None or not len(df):
        return pd.DataFrame(columns=cols)
    when = _ts(as_of) or pd.Timestamp.today().normalize()
    seen_by = df["last_seen"].where(df["last_seen"] <= when, when)        # a later sighting proves it was still listed
    df = df[(df["first_seen"] <= when) & (df["date"] >= when)
            & (seen_by >= when - pd.Timedelta(days=EXPECTED_EARNINGS_STALE_DAYS))]
    if symbols is not None:
        df = df[df["symbol"].isin(set(_as_list(symbols)))]
    return df[cols].sort_values(["symbol", "date"]).reset_index(drop=True)


def short_interest(symbols: Union[str, Iterable[str]], start: DateLike = None, end: DateLike = None,
                   as_of: DateLike = None) -> pd.DataFrame:
    """FINRA short interest, twice a month: date (settlement day the position was counted), symbol,
    short_interest (shares), prev_short_interest, avg_daily_volume, days_to_cover, market, available.
    ``available`` is the first day a trader could have had the number (published about 7 business days after
    settlement; 9 are assumed). ``as_of`` keeps only rows available by then: filter on that, never on ``date``.
    Shares are as reported, not split-adjusted (``split_flag`` marks a split in the period)."""
    want = set(_as_list(symbols))
    d = config.root() / "short_interest"
    lo, hi, cut = _ts(start), _ts(end), _ts(as_of)
    parts = []
    for p in sorted(d.glob("*.parquet")) if d.exists() else []:
        year = int(p.stem)
        if (lo is not None and year < lo.year) or (hi is not None and year > hi.year):
            continue
        parts.append(pd.read_parquet(p, filters=[("symbol", "in", sorted(want))]))
    if not parts:
        return pd.DataFrame(columns=["date", "symbol", "short_interest", "prev_short_interest", "avg_daily_volume",
                                     "days_to_cover", "market", "split_flag", "revision_flag", "available"])
    out = pd.concat(parts, ignore_index=True)
    if lo is not None:
        out = out[out["date"] >= lo]
    if hi is not None:
        out = out[out["date"] <= hi]
    if cut is not None:
        out = out[out["available"] <= cut]
    return out.sort_values(["symbol", "date"]).reset_index(drop=True)


# ── SQL over everything (optional) ────────────────────────────────────────────────────────────────────────────
def sql(query: str) -> pd.DataFrame:
    """Run SQL across the store with DuckDB (``pip install duckdb``). Views: ``bars_<source>`` (daily, with a
    ``symbol`` column from the file name), ``series``, ``universe_<name>``, ``earnings``, ``short_volume``."""
    try:
        import duckdb
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("api.sql needs DuckDB: pip install duckdb") from e
    con = duckdb.connect()
    r = config.root()
    for d in (r / "bars" / config.DAILY).glob("*"):
        if d.is_dir() and any(d.glob("*.parquet")):
            con.execute(f"""create view bars_{d.name} as
                select regexp_replace(parse_filename(filename, true), '^@', '') as symbol, * exclude (filename)
                from read_parquet('{(d / '*.parquet').as_posix()}', filename = true)""")
    if (r / "series").exists() and any((r / "series").glob("*.parquet")):
        con.execute(f"""create view series as select parse_filename(filename, true) as name, * exclude (filename)
            from read_parquet('{(r / 'series' / '*.parquet').as_posix()}', filename = true, union_by_name = true)""")
    for p in (r / "universe").glob("*.parquet") if (r / "universe").exists() else []:
        con.execute(f"create view universe_{p.stem} as select * from read_parquet('{p.as_posix()}')")
    if config.table_path("earnings", "dates").exists():
        con.execute(f"create view earnings as select * from read_parquet("
                    f"'{config.table_path('earnings', 'dates').as_posix()}')")
    if (r / "short_volume").exists() and any((r / "short_volume").glob("*.parquet")):
        con.execute(f"create view short_volume as select * from read_parquet("
                    f"'{(r / 'short_volume' / '*.parquet').as_posix()}')")
    return con.execute(query).df()
