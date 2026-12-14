"""Insider transactions day by day, straight from EDGAR's daily index and each Form 4.

The quarterly data sets (``insiders.py``) arrive weeks after a quarter ends, so on any given day the newest two to
five months are missing: fine for a backtest, useless for a live screen. This fills that gap: one index file per
day lists the Form 4 filings, each is fetched and its non-derivative transactions stored in the same shape.

Stored apart (``insiders_daily/<year>.parquet``) because a row here has no SEC line key; ``api.insider_trades``
reads both and drops a daily row once its filing appears in the quarterly data. Needs SEC_USER_AGENT, like every
SEC source. About 800 filings a trading day, a tenth of a second apart.
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Dict, List, Optional

import pandas as pd

from .. import config, store
from . import http
from .insiders import COLUMNS, KEYS, clean_symbol

logger = logging.getLogger(__name__)

TABLE = "insiders_daily"
INDEX_URL = "https://www.sec.gov/Archives/edgar/daily-index/{year}/QTR{q}/form.{ymd}.idx"
INDEX_JSON_URL = "https://www.sec.gov/Archives/edgar/daily-index/{year}/QTR{q}/index.{ymd}.json"   # newest days
ARCHIVE = "https://www.sec.gov/Archives/"
FORMS = ("4", "4/A")
WORKERS = 6
_LINE = re.compile(r"^(\S+)\s{2,}.*?\s{2,}(\d+)\s+(\d{8})\s+(edgar/data/\S+\.txt)\s*$")
_DOC = re.compile(r"<ownershipDocument>.*?</ownershipDocument>", re.S)
_ACC = re.compile(r"(\d{10}-\d{2}-\d{6})")


def parse_index(text: str, forms=FORMS) -> Dict[str, str]:
    """{accession: archive path} for the wanted form types (a filing is listed once per party; kept once)."""
    out: Dict[str, str] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m or m.group(1) not in forms:
            continue
        acc = _ACC.search(m.group(4))
        if acc:
            out[acc.group(1)] = m.group(4)
    return out


def parse_index_json(items, forms=FORMS) -> Dict[str, str]:
    """The same from the JSON form of a day's index (the only form the SEC publishes for the newest days)."""
    out: Dict[str, str] = {}
    for it in items or []:
        if str(it.get("formType", "")).strip() not in forms:
            continue
        name = str(it.get("fileName", ""))
        acc = _ACC.search(name)
        if acc and name.endswith(".txt"):
            out[acc.group(1)] = name
    return out


def day_filings(day: date, headers: Dict[str, str], pause: float = 0.11) -> Optional[Dict[str, str]]:
    """{accession: archive path} of the day's Form 4s, or None when the SEC has no index for it (a holiday)."""
    fmt = dict(year=day.year, q=(day.month - 1) // 3 + 1, ymd=day.strftime("%Y%m%d"))
    r = http.get(INDEX_JSON_URL.format(**fmt), headers=headers, allow_404=True, missing_codes=(403, 404),
                 pause=pause)
    if r is not None:
        return parse_index_json(r.json())
    r = http.get(INDEX_URL.format(**fmt), headers=headers, allow_404=True, missing_codes=(403, 404), pause=pause)
    return None if r is None else parse_index(r.text)


def _t(node, path: str) -> str:
    """Text at ``path`` or at ``path/value`` (most Form 4 fields wrap the figure in <value>)."""
    if node is None:
        return ""
    el = node.find(path)
    if el is None:
        return ""
    v = el.find("value")
    return ((v.text if v is not None else el.text) or "").strip()


def _yes(s: str) -> bool:
    return s.strip().lower() in ("1", "true", "y", "yes")


def _f(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def parse_form4(text: str, accession: str, filed) -> List[dict]:
    """Non-derivative transaction rows of one filing (the full-submission text or the bare XML)."""
    m = _DOC.search(text)
    if not m:
        return []
    try:
        doc = ET.fromstring(m.group(0))
    except ET.ParseError:
        return []
    owners = doc.findall("reportingOwner")
    first = owners[0] if owners else None
    rel = [o.find("reportingOwnerRelationship") for o in owners]
    any_flag = lambda tag: any(_yes(_t(r, tag)) for r in rel if r is not None)
    title = next((_t(r, "officerTitle") for r in rel if r is not None and _t(r, "officerTitle")), "")
    filed = pd.Timestamp(filed)
    base = {
        "filed": filed, "available": filed + pd.offsets.BDay(1),
        "symbol": _t(doc, "issuer/issuerTradingSymbol"),
        "issuer_cik": _t(doc, "issuer/issuerCik"), "issuer_name": _t(doc, "issuer/issuerName"),
        "owner_cik": _t(first, "reportingOwnerId/rptOwnerCik"),
        "owner_name": _t(first, "reportingOwnerId/rptOwnerName"),
        "n_owners": len({_t(o, "reportingOwnerId/rptOwnerCik") for o in owners}),
        "is_director": any_flag("isDirector"), "is_officer": any_flag("isOfficer"),
        "is_ten_pct": any_flag("isTenPercentOwner"), "is_other": any_flag("isOther"),
        "title": title[:80], "form": _t(doc, "documentType").upper(),
        "plan_10b5_1": _yes(_t(doc, "aff10b5One")), "accession": accession,
    }
    rows = []
    for i, tr in enumerate(doc.findall("nonDerivativeTable/nonDerivativeTransaction"), 1):
        shares = _f(_t(tr, "transactionAmounts/transactionShares"))
        price = _f(_t(tr, "transactionAmounts/transactionPricePerShare"))
        rows.append({**base,
                     "trans_date": pd.to_datetime(_t(tr, "transactionDate")[:10], errors="coerce"),
                     "code": _t(tr, "transactionCoding/transactionCode").upper(),
                     "acquired": _t(tr, "transactionAmounts/transactionAcquiredDisposedCode").upper(),
                     "shares": shares, "price": price, "value": shares * price,
                     "shares_after": _f(_t(tr, "postTransactionAmounts/sharesOwnedFollowingTransaction")),
                     "direct": _t(tr, "ownershipNature/directOrIndirectOwnership").upper(),
                     "equity_swap": _yes(_t(tr, "transactionCoding/equitySwapInvolved")),
                     "line": i})
    return rows


def to_frame(rows: List[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(rows)
    df["symbol"] = clean_symbol(df["symbol"])
    for c in ("issuer_cik", "owner_cik", "line"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["n_owners"] = df["n_owners"].astype("int16")
    df["trans_date"] = df["trans_date"].where((df["trans_date"] >= "1990-01-01") & (df["trans_date"] <= "2100-01-01"))
    return df[COLUMNS]


def _done_path():
    return config.root() / "_manifest" / "insiders_daily_days.txt"


def _quarterly_last_filed() -> Optional[date]:
    d = config.root() / "insiders"
    years = sorted(int(p.stem) for p in d.glob("[0-9]*.parquet")) if d.exists() else []
    if not years:
        return None
    return pd.read_parquet(d / f"{years[-1]}.parquet", columns=["filed"])["filed"].max().date()


def fetch_daily(start: Optional[date] = None, end: Optional[date] = None, pause: float = 0.3,
                max_days: Optional[int] = None, progress: Optional[callable] = None) -> Dict[str, object]:
    """Load every day not yet done from ``start`` (default: the day after the quarterly data ends) to yesterday.
    A day counts as done only when every filing of it was read; rerun to resume."""
    headers = http.sec_headers()
    end = end or (date.today() - timedelta(days=1))
    if start is None:
        last = _quarterly_last_filed()
        start = (last + timedelta(days=1)) if last else end - timedelta(days=120)
    done_file = _done_path()
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    days = [d for d in pd.bdate_range(start, end).date if d.isoformat() not in done]
    if max_days:
        days = days[:max_days]
    out = {"days": 0, "filings": 0, "rows": 0, "failed_days": []}
    for day in days:
        try:
            filings = day_filings(day, headers, pause) or {}       # no index: a market holiday
        except http.SourceUnavailable as e:
            logger.warning("insiders daily %s: %s (stopping; rerun resumes)", day, e)
            out["failed_days"].append(day.isoformat())
            break
        rows, bad = [], 0

        def one(item):
            acc, path = item
            doc = http.get(ARCHIVE + path, headers=headers, pause=pause, retries=3)
            # .content, not .text: with no charset in the reply, requests guesses the encoding of the whole
            # submission, which costs more CPU than the download itself
            return parse_form4(doc.content.decode("utf-8", "replace"), acc, day)

        # A filing takes over a second to arrive; WORKERS at once stays under the SEC's 10 requests a second.
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(one, it): it[0] for it in filings.items()}
            for fut, acc in futures.items():
                try:
                    rows.extend(fut.result())
                except Exception as e:
                    bad += 1
                    logger.warning("insiders daily %s %s: %s", day, acc, e)
        if bad > max(5, len(filings) // 50):          # too many holes: leave the day for the next run
            out["failed_days"].append(day.isoformat())
            continue
        df = to_frame(rows)
        if len(df):
            store.upsert(config.table_path(TABLE, str(day.year)), df, KEYS,
                         sort=["filed", "symbol", "accession", "line"])
        done.add(day.isoformat())
        done_file.parent.mkdir(parents=True, exist_ok=True)
        done_file.write_text("\n".join(sorted(done)))
        out["days"] += 1
        out["filings"] += len(filings)
        out["rows"] += len(df)
        if progress:
            progress(day, out)
    store.log_run(TABLE, "sec_form4", **{k: v for k, v in out.items() if k != "failed_days"},
                  failed=len(out["failed_days"]))
    return out
