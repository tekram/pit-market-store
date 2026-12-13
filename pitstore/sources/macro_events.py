"""Historical macro event dates: FOMC decision days (Federal Reserve meeting calendars) and the actual release
days of CPI, the jobs report, PPI, retail sales and GDP (ALFRED release-date files, St. Louis Fed; no key).

The app's macro calendar (lib/macro_calendar.py) is hand-listed from 2026 on, so the ``not_macro_event_day`` rule
says "not covered" for any earlier date. These dates let a backtest apply the rule to the past."""
from __future__ import annotations

import logging
import re
from datetime import date
from typing import Dict, List, Optional

import pandas as pd

from .. import config, store
from . import http

logger = logging.getLogger(__name__)
ALFRED_URL = "https://alfred.stlouisfed.org/release/downloaddates"
# app event kind -> ALFRED release id
ALFRED_RELEASES = {"cpi": 10, "jobs": 50, "ppi": 46, "retail_sales": 9, "gdp": 53}
FED_HISTORICAL = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
FED_CURRENT = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
_MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                           "september", "october", "november", "december"])}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})


def parse_alfred_dates(text: str) -> List[date]:
    """The file ends with one ISO date per line after a "Release Dates:" header; everything above is prose."""
    out = []
    for line in text.splitlines():
        m = re.fullmatch(r"\s*(\d{4}-\d{2}-\d{2})\s*", line)
        if m:
            out.append(date.fromisoformat(m.group(1)))
    return sorted(set(out))


def _last_day(year: int, month_text: str, days_text: str) -> Optional[date]:
    """("April/May" or "April", "30-1" or "28-29" or "18") -> the meeting's LAST day, the decision day."""
    months = [m for m in re.split(r"[/\-\s]+", month_text.strip().lower()) if m]
    days = [int(x) for x in re.findall(r"\d{1,2}", days_text)]
    if not months or not days or months[-1][:3] not in _MONTHS and months[-1] not in _MONTHS:
        return None
    month = _MONTHS.get(months[-1], _MONTHS.get(months[-1][:3]))
    try:
        return date(year, month, days[-1])
    except ValueError:
        return None


def parse_fed_historical(html: str, year: int) -> List[date]:
    """Scheduled meetings only: "January 29-30 Meeting - 2008", "April 30-May 1 Meeting - 2019". Conference calls
    and unscheduled meetings are left out (they were not on the calendar in advance)."""
    out = []
    pat = re.compile(r"([A-Z][a-z]+)\s+(\d{1,2}(?:\s*[-/]\s*(?:[A-Z][a-z]+\s+)?\d{1,2})?)\s+Meeting\s*-\s*" + str(year))
    for m in pat.finditer(html):
        head, span = m.group(1), m.group(2)
        if re.search(r"unscheduled", html[m.start():m.end() + 40], re.I):
            continue
        cross = re.search(r"[-/]\s*([A-Z][a-z]+)\s+(\d{1,2})", span)
        d = _last_day(year, cross.group(1), cross.group(2)) if cross else _last_day(year, head, span)
        if d:
            out.append(d)
    return sorted(set(out))


def parse_fed_current(html: str) -> List[date]:
    flat = html.replace("\n", " ")
    out = []
    for block in re.split(r'<h4><a id="\d+">', flat)[1:]:
        ym = re.match(r"(\d{4}) FOMC", block)
        if not ym:
            continue
        year = int(ym.group(1))
        cells = re.findall(r'fomc-meeting__month[^>]*><strong>([^<]*)</strong>.*?fomc-meeting__date[^>]*>([^<]*)<',
                           block)
        for month_text, days_text in cells:
            if re.search(r"unscheduled|notation|cancel", days_text, re.I):
                continue
            d = _last_day(year, month_text, days_text)
            if d:
                out.append(d)
    return sorted(set(out))


def fetch_macro_events(first_year: int = 1994) -> Dict[str, int]:
    rows = []
    stats: Dict[str, int] = {}
    for kind, rid in ALFRED_RELEASES.items():
        try:
            dates = parse_alfred_dates(http.get(ALFRED_URL, params={"rid": rid, "ff": "txt"}, retries=3).text)
        except http.SourceUnavailable as e:
            logger.warning("alfred %s: %s", kind, e)
            continue
        rows += [{"date": pd.Timestamp(d), "event": kind, "source": "alfred"} for d in dates]
        stats[kind] = len(dates)
    fomc: List[date] = []
    try:
        cur = parse_fed_current(http.get(FED_CURRENT, retries=3).text)
        fomc += cur
        last_hist = (min(d.year for d in cur) - 1) if cur else date.today().year - 6
    except http.SourceUnavailable as e:
        logger.warning("fed calendar: %s", e)
        last_hist = date.today().year - 6
    for year in range(first_year, last_hist + 1):
        r = http.get(FED_HISTORICAL.format(year=year), allow_404=True, retries=2, pause=0.3)
        if r is not None:
            fomc += parse_fed_historical(r.text, year)
    fomc = sorted(set(fomc))
    rows += [{"date": pd.Timestamp(d), "event": "fomc", "source": "federalreserve.gov"} for d in fomc]
    stats["fomc"] = len(fomc)
    if rows:
        store.write_parquet(pd.DataFrame(rows).sort_values(["event", "date"]).reset_index(drop=True),
                            config.table_path("calendar", "macro_events"))
    store.log_run("calendar", "alfred+fed", **stats)
    return stats


def events(kind: Optional[str] = None) -> pd.DataFrame:
    df = store.read_parquet(config.table_path("calendar", "macro_events"))
    if df is None:
        return pd.DataFrame(columns=["date", "event", "source"])
    return df if kind is None else df[df["event"] == kind]
