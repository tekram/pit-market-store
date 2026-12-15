# pit-market-store

A local, point-in-time market-data store for backtesting, built from free public sources.
Parquet files in one folder, a small Python reader, and a command-line loader.

The point of it: every read takes `as_of`, so a backtest sees prices, index members, fundamentals and insider
filings **as they were known on that day**, and the README tells you plainly where free data will mislead you.

Status: works for its author, used daily, no promise of support. Issues and pull requests welcome.

## What it holds

| Data | Source | From | Point-in-time |
|---|---|---|---|
| Daily bars with splits and dividends | Yahoo (via `yfinance`) | 1990 | yes (adjusted on read) |
| Volatility indexes (VIX, VIX3M, VIX9D, VVIX, SKEW ...) | Cboe | 1990 | yes |
| Rates, credit spreads, oil | FRED | varies | yes (unrevised series only) |
| Factor returns (5 factors, momentum, risk-free) | Ken French library | 1963 | publication lag applied |
| S&P 500 members by date | fja05680/sp500 | 1996 | yes |
| Liquid US stock universe by month | computed from the bars | 1990 | yes (survivors only, see below) |
| Breadth: % above 50/200-day, new highs/lows, McClellan | computed from the bars | 1998 | yes |
| Daily short-sale volume | FINRA | 2018-08 | yes |
| Short interest (shares short, twice a month) | FINRA | 2018 | yes (publication lag applied) |
| Expected earnings dates, next 45 days (`api.expected_earnings`) | Nasdaq public calendar | the day you first fetch it (no archive) | yes (first / last day each entry was seen) |
| Earnings release dates, fundamentals as first reported | SEC EDGAR | 2004 / 2009 | yes (filing time) |
| Insider transactions (Forms 3/4/5) | SEC insider data sets | 2006 | yes (filing date) |
| Macro release days (FOMC, CPI, jobs, PPI, retail sales, GDP) | ALFRED + Federal Reserve | 1994 | yes |
| Intraday bars (5m, 1h), accrued forward | Yahoo | last 60 / 730 days | n/a |
| Intraday bars (1m to 30m), long history, optional | Alpaca (free API key) | 2016 | yes |

No data ships with this repository. You download it yourself, from the sources, under their terms.

## Install

```bash
pip install -e .            # pandas, pyarrow, requests, yfinance
export PITSTORE_DIR=~/market-data        # optional; this is the default
export SEC_USER_AGENT="Your Name you@example.com"   # required by sec.gov for the SEC loaders
```

## Load

```bash
python -m pitstore fetch free        # Cboe, FRED, French factors, S&P 500 member history
python -m pitstore bootstrap         # full Yahoo history for index members + ETFs (+ --symbols-file my.txt)
python -m pitstore fetch short-volume
python -m pitstore fetch short-interest   # twice-monthly files from 2018
python -m pitstore fetch alpaca --symbols SPY,QQQ --freq 5m   # needs ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY
python -m pitstore fetch edgar       # earnings dates + fundamentals, about 2 s per company
python -m pitstore fetch insiders    # 83 quarterly files, about 15 minutes
python -m pitstore fetch macro-events
python -m pitstore nightly           # top up; refetches any symbol whose history was restated
python -m pitstore status
python -m pitstore validate          # quality report -> _manifest/quality_issues.csv
```

Bulk Yahoo pulls are refused on weekdays 09:00-16:15 New York time unless you pass `--force`.

## Read

```python
from pitstore import api

names = api.universe("sp500", as_of="2015-06-30")            # members on that day, not today's
px = api.panel("close", names, start="2014-01-01", end="2015-06-30", adjust="total", as_of="2015-06-30")

api.bars("AAPL", adjust="raw")["AAPL"] # dict of frames by symbol; "split" and "total" are the other views
api.series("VIX", as_of="2020-03-16")
api.earnings_dates("MSFT", as_of="2019-01-01")
api.fundamentals("MSFT", as_of="2019-01-01")                 # only filings public by then
api.insider_trades("MSFT", as_of="2019-01-01", codes=("P",))
api.data_version()                     # save this next to every result
```

`as_of` does two things: it cuts the rows, and it stops later splits and dividends from restating earlier prices.
AAPL's split-adjusted close for 2014-06-06 read with `as_of="2020-08-01"` is 92.22; read today it is 23.06, and
it traded at 645.57. `as_of` defaults to `end`.

## Where free data will mislead you (measured, December 2026)

1. **Survivorship.** Yahoo removes a company's whole history when it delists. Of the S&P 500 members on a given
   date, this store could price 50% for 2002, 61% for 2008, 71% for 2014, 87% for 2020. Of 506 tickers that
   returned nothing, most were acquired or bankrupt. **Single-stock results before roughly 2017 are flattering
   and should not be believed.** ETFs and indexes are unaffected. The fix is a vendor with delisted companies;
   `import-csv` and the Tiingo loader exist for that.
2. **Tickers are not identities.** A reused or renamed ticker is one file here.
3. **Yahoo restates history.** After a split every earlier price and volume changes. The nightly run detects
   that and refetches; `api.data_version()` lets you tie a result to the data it ran on.
4. **Yahoo scales volume by spin-off ratios too.** Checked against FINRA's unadjusted volume: across AT&T's 2022
   spin-off Yahoo's volume steps by 1.329 (its reported ratio: 1.324). The `raw` view undoes it.
5. **Zero volume after reverse splits.** Yahoo rounds restated volume to 0 for years of real trading in names
   with large reverse splits. Those bars are kept; volume rules read 0 there.
6. **Insider buys mostly cannot be priced.** The SEC data covers 13,862 companies with open-market insider
   purchases; Yahoo has prices for 3,912. Only 24% of 2006's purchase rows and 49% of 2019's belong to a company
   still listed. Insider-buy stock studies on free prices test the survivors.
7. **SEC `acceptanceDateTime` is UTC**, not Eastern, whatever older write-ups say: after-close releases shift by
   an hour with daylight saving.
8. **Earnings dates** come from 8-K item 2.02 filings: some extra dates (preliminary results), some missed
   (companies reporting under other items), nothing before August 2004.
9. **Fundamentals are as first reported**, tagged by filing date; sector is the company's current SIC code.
10. **FINRA short volume** is off-exchange short-selling flow, not short interest, and not total volume.
    **Short interest** is a separate table (`api.short_interest`): shares as reported, not split-adjusted, and its
    `available` date assumes 9 business days from settlement to publication. Use `as_of`, never the settlement date.
11. **The liquid universe and breadth** are built from stored companies only, so they inherit point 1.
12. **The S&P member list** is community-maintained from Wikipedia: fine for avoiding today's-winners bias, not
    an official record.
13. **Yahoo sometimes keeps only the recent part of a history.** In December 2026 it returned 7 bars for a company
    listed since 2019 and 89 for one listed since 2020. `validate` flags symbols whose bars start more than a
    year after their first earnings filing (146 of 3,875 here; some are honest re-listings after bankruptcy).

## Layout

```
~/market-data/
  bars/1d/<source>/<SYMBOL>.parquet     date, open, high, low, close, volume, dividend, split
  bars/5m|1h/<source>/...
  series/<NAME>.parquet                 date, value, available
  universe/<name>.parquet
  earnings/  fundamentals/  insiders/  short_volume/  short_interest/  calendar/  meta/
  _manifest/runs.jsonl                  every load, with counts
```

Each source's price basis is recorded in `config.SOURCE_BASIS`; adjustment happens when you read.

## Tests

```bash
pip install pytest && pytest -q        # no network
```

## Not included

A backtester. Use this with vectorbt, backtrader, your own loop, or anything that takes a DataFrame.

## License

MIT. Data you download remains subject to each source's own terms.

Research tool only. Nothing here is investment advice, and no data is shipped with this repository.
