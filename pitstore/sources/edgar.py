"""SEC EDGAR (free, point-in-time by construction: every fact carries the date it was filed).

  * ticker -> CIK map and SIC industry codes
  * earnings announcement dates = 8-K filings with item 2.02 ("Results of Operations"), back to ~2004,
    with the acceptance timestamp, so before-open / after-close is known
  * as-reported fundamentals from XBRL company facts (2009+), each value stamped with its filing date

Needs SEC_USER_AGENT in the environment. SEC allows 10 requests/second; this stays under 8.
"""
from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from .. import config, store
from . import http

logger = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
PAUSE = 0.13
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_FILE_URL = "https://data.sec.gov/submissions/{name}"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

CONCEPTS = {
    "us-gaap": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "CostOfRevenue", "GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss", "EarningsPerShareBasic",
                "EarningsPerShareDiluted", "Assets", "Liabilities", "StockholdersEquity", "LongTermDebt",
                "CashAndCashEquivalentsAtCarryingValue", "NetCashProvidedByUsedInOperatingActivities",
                "PaymentsToAcquirePropertyPlantAndEquipment", "CommonStockSharesOutstanding",
                "WeightedAverageNumberOfDilutedSharesOutstanding", "ResearchAndDevelopmentExpense"],
    "dei": ["EntityCommonStockSharesOutstanding", "EntityPublicFloat"],
}


def fetch_ticker_map() -> pd.DataFrame:
    """Current ticker -> CIK. Delisted companies are not in this file (their CIK must come from a vendor map)."""
    data = http.get(TICKERS_URL, headers=http.sec_headers()).json()
    df = pd.DataFrame(list(data.values())).rename(columns={"cik_str": "cik", "ticker": "symbol", "title": "name"})
    df["symbol"] = df["symbol"].str.upper()
    df = df.drop_duplicates("symbol")[["symbol", "cik", "name"]]
    store.write_parquet(df, config.table_path("meta", "sec_tickers"))
    return df


def ticker_map() -> Dict[str, int]:
    df = store.read_parquet(config.table_path("meta", "sec_tickers"))
    if df is None:
        df = fetch_ticker_map()
    return dict(zip(df["symbol"], df["cik"].astype(int)))


def session_of(accepted_utc: pd.Timestamp) -> str:
    """bmo = before the 09:30 open, amc = at/after the 16:00 close, rth = during the session."""
    t = accepted_utc.tz_convert(ET)
    minutes = t.hour * 60 + t.minute
    if minutes < 9 * 60 + 30:
        return "bmo"
    return "amc" if minutes >= 16 * 60 else "rth"


def parse_accepted(values) -> pd.Series:
    """EDGAR's ``acceptanceDateTime`` is true UTC. Confirmed on a live pull 2026-12-13: Apple's after-close
    releases read 21:30Z in winter and 20:30Z in summer (both 4:30 pm New York); JPMorgan's pre-market releases
    read 11:41Z in January and 10:30Z in July (6:30-6:41 am New York). The hour shifts with daylight saving, which
    only a UTC stamp does."""
    return pd.to_datetime(pd.Series(values), utc=True, errors="coerce")


def check_sessions(earnings: pd.DataFrame) -> str:
    """Most US earnings come out before the open or after the close. If over 40% land inside the session, the
    timestamp convention is probably being misread."""
    if earnings is None or len(earnings) < 200:
        return "too few rows to judge"
    rth = float((earnings["session"] == "rth").mean())
    return f"{rth:.0%} of releases fall inside market hours" + (" - SUSPICIOUS, check the time zone" if rth > 0.4
                                                                  else " - looks right")


def earnings_from_filings(symbol: str, filings: pd.DataFrame) -> pd.DataFrame:
    """8-K rows whose ``items`` include 2.02 -> one earnings row each."""
    if filings is None or not len(filings):
        return pd.DataFrame(columns=["symbol", "date", "accepted", "session", "source"])
    f = filings[filings["form"].isin(["8-K", "8-K/A"]) & filings["items"].fillna("").str.contains(r"\b2\.02\b")]
    f = f[f["form"] == "8-K"] if (f["form"] == "8-K").any() else f
    out = pd.DataFrame({"symbol": symbol, "accepted": parse_accepted(f["acceptanceDateTime"]).values})
    out["accepted"] = pd.to_datetime(out["accepted"], utc=True)
    out = out.dropna(subset=["accepted"])
    out["date"] = out["accepted"].dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    out["session"] = out["accepted"].map(session_of)
    out["source"] = "sec_8k_2.02"
    return out.drop_duplicates(["symbol", "date"]).sort_values("date")[["symbol", "date", "accepted", "session",
                                                                        "source"]]


def _all_filings(sub: dict) -> pd.DataFrame:
    keep = ["form", "items", "filingDate", "acceptanceDateTime", "accessionNumber"]
    parts = [pd.DataFrame({k: sub["filings"]["recent"].get(k, []) for k in keep})]
    for extra in sub["filings"].get("files", []):
        r = http.get(SUBMISSIONS_FILE_URL.format(name=extra["name"]), headers=http.sec_headers(), pause=PAUSE,
                     allow_404=True)
        if r is not None:
            j = r.json()
            parts.append(pd.DataFrame({k: j.get(k, []) for k in keep}))
    return pd.concat(parts, ignore_index=True)


def facts_to_frame(symbol: str, facts: dict) -> pd.DataFrame:
    rows: List[dict] = []
    for taxonomy, names in CONCEPTS.items():
        tax = facts.get("facts", {}).get(taxonomy, {})
        for concept in names:
            for unit, items in tax.get(concept, {}).get("units", {}).items():
                for it in items:
                    rows.append({"symbol": symbol, "concept": concept, "unit": unit, "value": it.get("val"),
                                 "period_start": it.get("start"), "period_end": it.get("end"),
                                 "fiscal_year": it.get("fy"), "fiscal_period": it.get("fp"), "form": it.get("form"),
                                 "filed": it.get("filed"), "accession": it.get("accn")})
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    for c in ("period_start", "period_end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["fiscal_year"] = pd.to_numeric(df["fiscal_year"], errors="coerce")
    return df.dropna(subset=["filed", "period_end", "value"]).sort_values(["concept", "period_end", "filed"]) \
             .reset_index(drop=True)


def fetch_companies(symbols: Iterable[str], *, earnings: bool = True, facts: bool = True,
                    skip_existing: bool = True) -> Dict[str, int]:
    """Per symbol: earnings dates, company profile (SIC), fundamentals. Resumable: finished symbols are skipped."""
    cik_of = ticker_map()
    headers = http.sec_headers()
    earn_parts, profiles = [], []
    stats = {"companies": 0, "no_cik": 0, "earnings_rows": 0, "fact_rows": 0, "errors": 0}
    prof_path = config.table_path("meta", "sec_companies")
    have_prof = store.read_parquet(prof_path)
    seen = set(have_prof["symbol"]) if have_prof is not None else set()

    def flush():
        if earn_parts:
            store.upsert(config.table_path("earnings", "dates"), pd.concat(earn_parts, ignore_index=True),
                         ["symbol", "date"])
            earn_parts.clear()
        if profiles:
            store.upsert(prof_path, pd.DataFrame(profiles), ["symbol"])
            profiles.clear()

    for i, sym in enumerate(sorted({s.upper() for s in symbols})):
        cik = cik_of.get(sym)
        if cik is None:
            stats["no_cik"] += 1
            continue
        fact_path = config.root() / "fundamentals" / f"{config.symbol_to_filename(sym)}.parquet"
        if skip_existing and sym in seen and (not facts or fact_path.exists()):
            continue
        try:
            if earnings:
                r = http.get(SUBMISSIONS_URL.format(cik=cik), headers=headers, pause=PAUSE, allow_404=True)
                if r is not None:
                    sub = r.json()
                    e = earnings_from_filings(sym, _all_filings(sub))
                    if len(e):
                        earn_parts.append(e)
                        stats["earnings_rows"] += len(e)
                    profiles.append({"symbol": sym, "cik": cik, "name": sub.get("name"), "sic": sub.get("sic"),
                                     "sic_description": sub.get("sicDescription"),
                                     "exchanges": ",".join(x for x in sub.get("exchanges", []) if x),
                                     "former_names": "; ".join(f.get("name", "") for f in sub.get("formerNames", []))})
            if facts:
                r = http.get(FACTS_URL.format(cik=cik), headers=headers, pause=PAUSE, allow_404=True)
                df = facts_to_frame(sym, r.json()) if r is not None else pd.DataFrame()
                # An empty file still marks the symbol done (ETFs and foreign filers have no XBRL facts).
                store.write_parquet(df if len(df) else pd.DataFrame(columns=[
                    "symbol", "concept", "unit", "value", "period_start", "period_end", "fiscal_year",
                    "fiscal_period", "form", "filed", "accession"]), fact_path)
                stats["fact_rows"] += len(df)
            stats["companies"] += 1
        except Exception as e:  # one bad company must not stop a multi-hour run
            stats["errors"] += 1
            logger.warning("edgar %s: %s", sym, e)
        if i % 50 == 49:
            flush()
    flush()
    stats["session_check"] = check_sessions(store.read_parquet(config.table_path("earnings", "dates")))
    store.log_run("edgar", "sec", **stats)
    return stats


def refresh_stalest(symbols: Iterable[str], limit: int = 700) -> Dict[str, int]:
    """Nightly: re-read the ``limit`` companies whose filings file is oldest (a missing file counts as oldest),
    so every company is refreshed every few nights and a new quarter shows up within days. About 2 s each."""
    def age(sym: str) -> float:
        p = config.root() / "fundamentals" / f"{config.symbol_to_filename(sym)}.parquet"
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0
    syms = sorted({s.upper() for s in symbols}, key=age)[: max(0, int(limit))]
    return fetch_companies(syms, skip_existing=False) if syms else {"companies": 0}
