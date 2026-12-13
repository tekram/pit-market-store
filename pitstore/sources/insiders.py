"""Insider transactions (SEC Forms 3 / 4 / 5) from the SEC's quarterly "Insider Transactions Data Sets".

One zip per quarter since 2006 Q1, every filer, including companies that have since been delisted. This is the
same raw material sites such as OpenInsider present; taking it from the SEC gives the FILING date (so a backtest
only sees a trade once it was public), twenty years in ~80 downloads, and no scraping.

Stored as ``insiders/<filing year>.parquet``, one row per non-derivative transaction line:

    filed, available, trans_date, symbol, issuer_cik, issuer_name, owner_cik, owner_name, n_owners,
    is_director, is_officer, is_ten_pct, is_other, title, code, acquired, shares, price, value, shares_after,
    direct, form, plan_10b5_1, equity_swap, accession, line

``available`` is the first session a daily backtest may act on the row: the business day after ``filed`` (Form 4
is accepted until 10 pm Eastern, after the close).

Transaction codes that matter: P open-market purchase, S open-market sale, A grant / award, M option exercise,
F shares withheld for tax, G gift, D returned to issuer, X option exercise (in the money), C conversion, J other.
Only ``P`` is a decision to buy with the insider's own money.

Derivative tables (options granted / exercised) are not stored.
"""
from __future__ import annotations

import io
import logging
import re
import zipfile
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .. import config, store
from . import http

logger = logging.getLogger(__name__)

INDEX_URL = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
SEC_HOST = "https://www.sec.gov"
TABLE = "insiders"
KEYS = ["accession", "line"]
COLUMNS = ["filed", "available", "trans_date", "symbol", "issuer_cik", "issuer_name", "owner_cik", "owner_name",
           "n_owners", "is_director", "is_officer", "is_ten_pct", "is_other", "title", "code", "acquired", "shares",
           "price", "value", "shares_after", "direct", "form", "plan_10b5_1", "equity_swap", "accession", "line"]
_LINK = re.compile(r'href="([^"]*?(\d{4})q([1-4])_form345\.zip)"', re.I)
_BAD_SYMBOL = {"", "NONE", "N/A", "NA", "NULL", "NOT APPLICABLE", "NOT LISTED", "N.A."}


def parse_index(html: str) -> Dict[str, str]:
    """``{"2019q1": url}`` for every quarterly file linked on the SEC page."""
    out: Dict[str, str] = {}
    for href, year, q in _LINK.findall(html):
        out[f"{year}q{q}"] = href if href.startswith("http") else SEC_HOST + href
    return dict(sorted(out.items()))


def _dates(values: pd.Series) -> pd.Series:
    """SEC writes ``31-JAN-2019``. Typos in transaction dates (year 0019, 2109) become NaT."""
    out = pd.to_datetime(values, format="%d-%b-%Y", errors="coerce")
    return out.where((out >= "1990-01-01") & (out <= "2100-01-01"))


def _num(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _flag(values: pd.Series) -> pd.Series:
    return values.fillna("").astype(str).str.strip().str.lower().isin(("1", "true", "y", "yes"))


def clean_symbol(values: pd.Series) -> pd.Series:
    """Filers type the ticker by hand: ``NYSE: ibm``, ``brk.b``, ``NONE``. Normalise to the store's style
    (upper case, class shares with a dash); unusable entries become ''."""
    s = values.fillna("").astype(str).str.upper().str.strip()
    s = s.str.replace(r"^(NYSE|NASDAQ|NYSE AMERICAN|AMEX|OTC|OTCQB|OTCQX|TSX|NASDAQ GS|NASDAQ GM)\s*[:\-]\s*", "",
                      regex=True)
    s = s.where(~s.isin(_BAD_SYMBOL), "")
    s = s.str.split(r"[,;/\s]").str[0].fillna("")
    s = s.str.replace(".", "-", regex=False).str.strip("-\"'()[]")
    ok = s.str.fullmatch(r"[A-Z]{1,5}(-[A-Z]{1,2})?") & ~s.isin(_BAD_SYMBOL)
    return s.where(ok, "")


def _read(z: zipfile.ZipFile, name: str, usecols: List[str]) -> pd.DataFrame:
    member = next((n for n in z.namelist() if n.upper().endswith(name)), None)
    if member is None:
        raise ValueError(f"{name} missing from archive")
    with z.open(member) as f:
        df = pd.read_csv(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), sep="\t", dtype=str,
                         quoting=3, on_bad_lines="skip", keep_default_na=False)
    for c in usecols:
        if c not in df.columns:
            df[c] = ""                      # older quarters lack newer columns (AFF10B5ONE)
    return df[usecols]


def parse_quarter(blob: bytes) -> pd.DataFrame:
    """One quarterly zip -> the stored frame."""
    z = zipfile.ZipFile(io.BytesIO(blob))
    sub = _read(z, "SUBMISSION.TSV", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERNAME",
                                      "ISSUERTRADINGSYMBOL", "AFF10B5ONE"])
    own = _read(z, "REPORTINGOWNER.TSV", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME",
                                          "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"])
    tr = _read(z, "NONDERIV_TRANS.TSV", ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_DATE", "TRANS_CODE",
                                         "EQUITY_SWAP_INVOLVED", "TRANS_SHARES", "TRANS_PRICEPERSHARE",
                                         "TRANS_ACQUIRED_DISP_CD", "SHRS_OWND_FOLWNG_TRANS",
                                         "DIRECT_INDIRECT_OWNERSHIP"])
    if not len(tr):
        return pd.DataFrame(columns=COLUMNS)

    # A filing can name several owners (a fund and its manager). Keep the first, flag the roles of any of them.
    rel = own["RPTOWNER_RELATIONSHIP"].str.lower()
    own = own.assign(is_director=rel.str.contains("director"), is_officer=rel.str.contains("officer"),
                     is_ten_pct=rel.str.contains("tenpercent|10%|ten percent", regex=True),
                     is_other=rel.str.contains("other"))
    g = own.groupby("ACCESSION_NUMBER", sort=False)
    owners = g.agg(owner_cik=("RPTOWNERCIK", "first"), owner_name=("RPTOWNERNAME", "first"),
                   title=("RPTOWNER_TITLE", lambda s: next((x for x in s if x), "")),
                   n_owners=("RPTOWNERCIK", "nunique"), is_director=("is_director", "any"),
                   is_officer=("is_officer", "any"), is_ten_pct=("is_ten_pct", "any"),
                   is_other=("is_other", "any")).reset_index()

    df = tr.merge(sub.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER", how="inner")
    df = df.merge(owners, on="ACCESSION_NUMBER", how="left")
    filed = _dates(df["FILING_DATE"])
    shares, price = _num(df["TRANS_SHARES"]), _num(df["TRANS_PRICEPERSHARE"])
    out = pd.DataFrame({
        "filed": filed,
        "available": filed + pd.offsets.BDay(1),
        "trans_date": _dates(df["TRANS_DATE"]),
        "symbol": clean_symbol(df["ISSUERTRADINGSYMBOL"]),
        "issuer_cik": _num(df["ISSUERCIK"]).astype("Int64"),
        "issuer_name": df["ISSUERNAME"].str.strip(),
        "owner_cik": _num(df["owner_cik"]).astype("Int64"),
        "owner_name": df["owner_name"].fillna("").str.strip(),
        "n_owners": df["n_owners"].fillna(0).astype("int16"),
        "is_director": df["is_director"].fillna(False).astype(bool),
        "is_officer": df["is_officer"].fillna(False).astype(bool),
        "is_ten_pct": df["is_ten_pct"].fillna(False).astype(bool),
        "is_other": df["is_other"].fillna(False).astype(bool),
        "title": df["title"].fillna("").str.strip().str[:80],
        "code": df["TRANS_CODE"].str.strip().str.upper(),
        "acquired": df["TRANS_ACQUIRED_DISP_CD"].str.strip().str.upper(),
        "shares": shares,
        "price": price,
        "value": shares * price,
        "shares_after": _num(df["SHRS_OWND_FOLWNG_TRANS"]),
        "direct": df["DIRECT_INDIRECT_OWNERSHIP"].str.strip().str.upper(),
        "form": df["DOCUMENT_TYPE"].str.strip().str.upper(),
        "plan_10b5_1": _flag(df["AFF10B5ONE"]),
        "equity_swap": _flag(df["EQUITY_SWAP_INVOLVED"]),
        "accession": df["ACCESSION_NUMBER"].str.strip(),
        "line": _num(df["NONDERIV_TRANS_SK"]).astype("Int64"),
    })
    out = out.dropna(subset=["filed", "line"])
    return out.drop_duplicates(KEYS, keep="last")[COLUMNS].reset_index(drop=True)


def _done_path():
    return config.root() / "_manifest" / "insiders_quarters.txt"


def fetch_insiders(start: str = "2006q1", refresh_latest: int = 2, pause: float = 0.5,
                   limit: Optional[int] = None) -> dict:
    """Download every quarterly file not yet loaded (the newest ``refresh_latest`` are always re-read: the SEC
    reissues recent quarters). Safe to interrupt and rerun."""
    headers = http.sec_headers()
    links = parse_index(http.get(INDEX_URL, headers=headers, pause=pause).text)
    if not links:
        raise http.SourceUnavailable("no quarterly insider files found on the SEC page (layout changed?)")
    done_file = _done_path()
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    quarters = [q for q in links if q >= start]
    todo = [q for q in quarters if q not in done or q in quarters[-refresh_latest:]]
    if limit:
        todo = todo[:limit]
    rows, failed = 0, []
    for q in todo:
        try:
            blob = http.get(links[q], headers=headers, timeout=180, pause=pause).content
            df = parse_quarter(blob)
        except Exception as e:                                  # one bad quarter must not stop the rest
            logger.warning("insiders %s failed: %s", q, e)
            failed.append(q)
            continue
        for year, part in df.groupby(df["filed"].dt.year):
            store.upsert(config.table_path(TABLE, str(int(year))), part, KEYS, sort=["filed", "symbol", "accession", "line"])
        rows += len(df)
        done.add(q)
        done_file.parent.mkdir(parents=True, exist_ok=True)
        done_file.write_text("\n".join(sorted(done)))
        logger.info("insiders %s: %d rows", q, len(df))
    res = {"quarters_available": len(quarters), "loaded_now": len(todo) - len(failed), "rows": rows, "failed": failed,
           "first": quarters[0] if quarters else None, "last": quarters[-1] if quarters else None}
    store.log_run("insiders", "sec_form345", **res)
    return res


def open_market_buys(df: pd.DataFrame, min_value: float = 0.0, exclude_ten_pct_only: bool = True) -> pd.DataFrame:
    """Rows that are an insider buying shares in the market with their own money: code ``P``, acquired, a real
    price and share count, not an amended filing, no equity swap. Holders whose only tie is a 10% stake (funds)
    are dropped by default: they are investors, not insiders with inside knowledge of operations."""
    m = ((df["code"] == "P") & (df["acquired"] == "A") & (df["shares"] > 0) & (df["price"] > 0)
         & ~df["form"].str.endswith("/A") & ~df["equity_swap"] & (df["value"] >= min_value))
    if exclude_ten_pct_only:
        m &= df["is_director"] | df["is_officer"]
    return df[m]


def cluster_buys(df: pd.DataFrame, window_days: int = 30, min_insiders: int = 3, min_value: float = 0.0) -> pd.DataFrame:
    """Days on which a company reaches ``min_insiders`` distinct buyers within the trailing ``window_days`` of
    availability dates. One row per (symbol, available) where the count is met: n_insiders, total_value."""
    b = open_market_buys(df, min_value=0.0)
    b = b[b["symbol"] != ""]
    if not len(b):
        return pd.DataFrame(columns=["symbol", "available", "n_insiders", "total_value"])
    out = []
    span = pd.Timedelta(days=window_days)
    for sym, g in b.sort_values("available").groupby("symbol", sort=False):
        days = g["available"].drop_duplicates().to_numpy()
        av, who, val = g["available"].to_numpy(), g["owner_cik"].to_numpy(), g["value"].to_numpy()
        for d in days:
            inside = (av <= d) & (av > d - span)
            n = len(pd.unique(who[inside]))
            total = float(np.nansum(val[inside]))
            if n >= min_insiders and total >= min_value:
                out.append((sym, pd.Timestamp(d), n, total))
    return pd.DataFrame(out, columns=["symbol", "available", "n_insiders", "total_value"])
