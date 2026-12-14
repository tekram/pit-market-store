"""Free series with long history: Cboe volatility indexes, FRED rates/credit, Ken French factors,
S&P 500 membership history (fja05680), FINRA daily short volume."""
from __future__ import annotations

import io
import logging
import re
import zipfile
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional

import pandas as pd

from .. import config, store
from . import http

logger = logging.getLogger(__name__)

# ── Cboe ──────────────────────────────────────────────────────────────────────────────────────────────────────
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv"
CBOE_INDEXES = ("VIX", "VIX3M", "VIX9D", "VIX6M", "VIX1Y", "VIX1D", "VVIX", "SKEW", "VXN", "RVX", "VXD", "OVX", "GVZ",
                "PUT", "BXM")


def fetch_cboe(indexes: Iterable[str] = CBOE_INDEXES) -> Dict[str, int]:
    """Each index -> daily bars ``^NAME`` (source cboe) and a close series ``NAME``."""
    done: Dict[str, int] = {}
    for sym in indexes:
        r = http.get(CBOE_URL.format(sym=sym), allow_404=True, retries=2)
        if r is None:
            logger.warning("cboe: no file for %s", sym)
            continue
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = [c.strip().lower() for c in df.columns]
        if "close" not in df.columns:               # single-value files: DATE,<NAME>
            value_col = [c for c in df.columns if c != "date"][0]
            df = df.rename(columns={value_col: "close"})
            for c in ("open", "high", "low"):
                df[c] = df["close"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["volume"] = 0.0
        n = store.write_daily("cboe", f"^{sym}", df, merge=False)
        s = store.normalize_daily(df)[["date", "close"]].rename(columns={"close": "value"})
        s["available"], s["source"] = s["date"], "cboe"
        store.write_parquet(s, config.series_path(sym))
        done[sym] = n
    store.log_run("cboe", "cboe", indexes=len(done))
    return done


# ── FRED (no key: the public graph CSV) ───────────────────────────────────────────────────────────────────────
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
# name in the store -> (FRED id, days until the value is public)
FRED_SERIES = {
    "DGS3MO": ("DGS3MO", 1), "DGS2": ("DGS2", 1), "DGS5": ("DGS5", 1), "DGS10": ("DGS10", 1), "DGS30": ("DGS30", 1),
    "T10Y2Y": ("T10Y2Y", 1), "T10Y3M": ("T10Y3M", 1), "DFF": ("DFF", 1), "T5YIE": ("T5YIE", 1),
    # Moody's Baa minus 10y Treasury: daily credit spread back to 1986. Use it where the ICE high-yield OAS
    # (BAMLH0A0HYM2, cut to ~3 years of history on FRED) is too short.
    "BAA10Y": ("BAA10Y", 1), "AAA10Y": ("AAA10Y", 1), "HY_OAS": ("BAMLH0A0HYM2", 1),
    "DTWEXBGS": ("DTWEXBGS", 5), "NFCI": ("NFCI", 7), "ICSA": ("ICSA", 7), "WTI": ("DCOILWTICO", 5),
    # Monthly releases: the first print comes out weeks later and is revised. Lag is a conservative guess,
    # NOT the true release date; treat these as context, not as tradable point-in-time signals.
    "UNRATE": ("UNRATE", 40), "CPIAUCSL": ("CPIAUCSL", 45), "INDPRO": ("INDPRO", 50),
}


def fetch_fred(names: Optional[Iterable[str]] = None) -> Dict[str, int]:
    done: Dict[str, int] = {}
    for name in names or FRED_SERIES:
        fred_id, lag = FRED_SERIES[name]
        try:
            r = http.get(FRED_URL, params={"id": fred_id}, retries=3)
        except http.SourceUnavailable as e:
            logger.warning("fred %s: %s", fred_id, e)
            continue
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ["date", "value"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna()
        df["available"] = df["date"] + pd.Timedelta(days=lag)
        df["source"] = "fred"
        store.write_parquet(df.reset_index(drop=True), config.series_path(name))
        done[name] = len(df)
    store.log_run("fred", "fred", series=len(done))
    return done


# ── Ken French daily factors ──────────────────────────────────────────────────────────────────────────────────
FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "F-F_Research_Data_Factors_daily_CSV.zip": {"Mkt-RF": "FF_MKT_RF", "SMB": "FF_SMB", "HML": "FF_HML",
                                                "RF": "FF_RF"},
    "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip": {"RMW": "FF_RMW", "CMA": "FF_CMA"},
    "F-F_Momentum_Factor_daily_CSV.zip": {"Mom": "FF_MOM"},
}


def parse_french_csv(text: str) -> pd.DataFrame:
    """The files have prose before and after the table. Keep the header line and rows that start YYYYMMDD."""
    lines = text.splitlines()
    header = None
    rows: List[str] = []
    for i, line in enumerate(lines):
        if re.match(r"^\s*\d{8}\s*,", line):
            if header is None:
                header = next((lines[j] for j in range(i - 1, -1, -1) if lines[j].strip()), "")
            rows.append(line)
    if not rows:
        return pd.DataFrame()
    cols = ["date"] + [c.strip() for c in header.split(",")[1:]]
    df = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=cols)
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%Y%m%d")
    return df


def fetch_french() -> Dict[str, int]:
    """Daily factor returns as decimals (0.01 = 1%). Published monthly, so ``available`` = date + 45 days."""
    done: Dict[str, int] = {}
    for fname, mapping in FRENCH_FILES.items():
        r = http.get(FRENCH_BASE + fname, retries=3)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            text = z.read(z.namelist()[0]).decode("latin-1")
        df = parse_french_csv(text)
        for col, name in mapping.items():
            if col not in df.columns:
                continue
            s = pd.DataFrame({"date": df["date"], "value": pd.to_numeric(df[col], errors="coerce") / 100.0}).dropna()
            s["available"], s["source"] = s["date"] + pd.Timedelta(days=45), "french"
            store.write_parquet(s.reset_index(drop=True), config.series_path(name))
            done[name] = len(s)
    store.log_run("french", "french", series=len(done))
    return done


# ── S&P 500 membership history ────────────────────────────────────────────────────────────────────────────────
SP500_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"


def parse_sp500_intervals(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    out = pd.DataFrame({"symbol": df["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False),
                        "start": pd.to_datetime(df["start_date"], errors="coerce"),
                        "end": pd.to_datetime(df["end_date"], errors="coerce")})
    return out.dropna(subset=["start"]).sort_values(["symbol", "start"]).reset_index(drop=True)


def fetch_sp500(local_fallback: Optional[str] = None) -> int:
    """Historical S&P 500 members as intervals. Source list is Wikipedia-derived: reliable from ~2001, a renamed
    ticker shows as leave + join, and member counts wobble 487-507 in places. Good enough to stop picking
    today's winners; not an official constituent file."""
    try:
        text = http.get(SP500_URL, retries=3).text
    except http.SourceUnavailable:
        if not local_fallback:
            raise
        text = open(local_fallback, encoding="utf-8").read()
    df = parse_sp500_intervals(text)
    store.write_parquet(df, config.universe_path("sp500"))
    store.log_run("universe", "fja05680", name="sp500", rows=len(df))
    return len(df)


# ── FINRA daily short-sale volume ─────────────────────────────────────────────────────────────────────────────
FINRA_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{ymd}.txt"
FINRA_FIRST_DAY = date(2018, 8, 1)


def parse_finra_shvol(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), sep="|", dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[df["date"].str.fullmatch(r"\d{8}", na=False)]            # the last line is a record count
    return pd.DataFrame({
        "date": pd.to_datetime(df["date"], format="%Y%m%d"),
        "symbol": df["symbol"].str.upper(),
        "short_volume": pd.to_numeric(df["shortvolume"], errors="coerce"),
        "short_exempt_volume": pd.to_numeric(df["shortexemptvolume"], errors="coerce"),
        "total_volume": pd.to_numeric(df["totalvolume"], errors="coerce"),
    }).dropna(subset=["short_volume", "total_volume"])


def fetch_finra_short_volume(start: Optional[date] = None, end: Optional[date] = None) -> Dict[str, int]:
    """One file per trading day, stored per year. Resumes after the last stored day by default."""
    end = end or date.today()
    d_root = config.root() / "short_volume"
    if start is None:
        start = FINRA_FIRST_DAY
        years = sorted(int(p.stem) for p in d_root.glob("*.parquet")) if d_root.exists() else []
        if years:
            last = pd.read_parquet(d_root / f"{years[-1]}.parquet", columns=["date"])["date"].max()
            start = (last + pd.Timedelta(days=1)).date()
    days, rows = 0, 0
    buf: Dict[int, List[pd.DataFrame]] = {}

    def flush():
        for year, parts in buf.items():
            store.upsert(d_root / f"{year}.parquet", pd.concat(parts, ignore_index=True), ["date", "symbol"])
        buf.clear()

    d = max(start, FINRA_FIRST_DAY)
    while d <= end:
        if d.weekday() < 5:
            try:        # FINRA's CDN answers 403 for days with no file (market holidays)
                r = http.get(FINRA_URL.format(ymd=d.strftime("%Y%m%d")), allow_404=True, missing_codes=(403, 404),
                             retries=3, pause=0.15)
            except http.SourceUnavailable as e:
                logger.warning("finra %s: %s (stopping here; rerun resumes)", d, e)
                break
            if r is not None and r.text.strip():
                df = parse_finra_shvol(r.text)
                if len(df):
                    buf.setdefault(d.year, []).append(df)
                    days, rows = days + 1, rows + len(df)
            if sum(len(v) for v in buf.values()) >= 60:
                flush()
        d += timedelta(days=1)
    flush()
    store.log_run("short_volume", "finra", days=days, rows=rows)
    return {"days": days, "rows": rows}


# ── FINRA short interest (twice a month) ──────────────────────────────────────────────────────────────────────
FINRA_SI_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{ymd}.csv"
FINRA_SI_FIRST_DAY = date(2018, 1, 1)
# Positions are as of the settlement date (the 15th and the last business day of the month). FINRA publishes
# them 7 business days later, after the close; 9 keeps a market holiday in between from leaking a day early.
FINRA_SI_PUBLICATION_LAG_BDAYS = 9


def parse_finra_short_interest(text: str) -> pd.DataFrame:
    # Newer files quote every field, older ones quote nothing and carry stray quotes inside company names:
    # read with quoting off and strip the quotes ourselves (no field holds the separator).
    df = pd.read_csv(io.StringIO(text), sep="|", dtype=str, quoting=3, on_bad_lines="skip")
    df.columns = [c.strip().strip('"') for c in df.columns]
    df = df.apply(lambda c: c.str.strip().str.strip('"'))
    df = df[df["settlementDate"].str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)]
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    settle = pd.to_datetime(df["settlementDate"])
    out = pd.DataFrame({
        "date": settle,
        "symbol": df["symbolCode"].str.upper().str.strip(),
        "short_interest": num("currentShortPositionQuantity"),
        "prev_short_interest": num("previousShortPositionQuantity"),
        "avg_daily_volume": num("averageDailyVolumeQuantity"),
        "days_to_cover": num("daysToCoverQuantity"),
        "market": df["marketClassCode"].str.strip(),
        "split_flag": df["stockSplitFlag"].fillna("").str.strip(),
        "revision_flag": df["revisionFlag"].fillna("").str.strip(),
        "available": settle + pd.offsets.BDay(FINRA_SI_PUBLICATION_LAG_BDAYS),
    })
    return out.dropna(subset=["short_interest"]).drop_duplicates(["date", "symbol"]).reset_index(drop=True)


def _si_probe_day(d: date) -> bool:
    """Settlement dates fall on the 15th or the month's last day, moved back to a business day."""
    last = (d.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    return d.weekday() < 5 and (11 <= d.day <= 15 or d.day >= last.day - 4)


def fetch_finra_short_interest(start: Optional[date] = None, end: Optional[date] = None) -> Dict[str, int]:
    """One file per settlement date, stored per year. Resumes after the last stored settlement date."""
    end = end or date.today()
    d_root = config.root() / "short_interest"
    if start is None:
        start = FINRA_SI_FIRST_DAY
        years = sorted(int(p.stem) for p in d_root.glob("*.parquet")) if d_root.exists() else []
        if years:
            last = pd.read_parquet(d_root / f"{years[-1]}.parquet", columns=["date"])["date"].max()
            start = (last + pd.Timedelta(days=1)).date()
    files, rows = 0, 0
    d = max(start, FINRA_SI_FIRST_DAY)
    while d <= end:
        if _si_probe_day(d):
            try:        # FINRA's CDN answers 403 for a day with no file
                r = http.get(FINRA_SI_URL.format(ymd=d.strftime("%Y%m%d")), allow_404=True,
                             missing_codes=(403, 404), retries=3, pause=0.15)
            except http.SourceUnavailable as e:
                logger.warning("finra short interest %s: %s (stopping here; rerun resumes)", d, e)
                break
            if r is not None and r.text.strip():
                df = parse_finra_short_interest(r.text)
                if len(df):
                    for year, part in df.groupby(df["date"].dt.year):
                        store.upsert(d_root / f"{int(year)}.parquet", part, ["date", "symbol"])
                    files, rows = files + 1, rows + len(df)
        d += timedelta(days=1)
    store.log_run("short_interest", "finra", files=files, rows=rows)
    return {"files": files, "rows": rows}
