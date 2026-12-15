"""Local market-data store: adjustment maths, point-in-time reads, parsers, quality checks. No network, no DB."""
from datetime import date as date_, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from pitstore import adjust, api, config, derive, quality, store
from pitstore.sources import edgar, free_series, insiders, vendors, yahoo



@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setenv(config.ENV_ROOT, str(tmp_path))
    monkeypatch.delenv("PITSTORE_SOURCE_PRIORITY", raising=False)
    return tmp_path


def _days(n, start="2020-01-01"):
    return pd.bdate_range(start, periods=n)


def _split_basis_frame():
    """Six days, 2-for-1 split on day 4, $1 dividend (split basis) on day 3. Raw closes: 100,102,104 | 53,54,55."""
    d = _days(6)
    close = [50.0, 51.0, 52.0, 53.0, 54.0, 55.0]            # days 1-3 already halved, as Yahoo delivers
    return pd.DataFrame({"date": d, "open": close, "high": [c + 1 for c in close], "low": [c - 1 for c in close],
                         "close": close, "volume": [200.0, 200, 200, 100, 100, 100],
                         "dividend": [0, 0, 0.5, 0, 0, 0], "split": [0, 0, 0, 2.0, 0, 0]})


# ── Adjustment ────────────────────────────────────────────────────────────────────────────────────────────────
def test_raw_view_undoes_later_splits():
    raw = adjust.adjust(_split_basis_frame(), config.BASIS_SPLIT, "raw")
    assert list(raw["close"]) == [100.0, 102.0, 104.0, 53.0, 54.0, 55.0]
    assert list(raw["volume"]) == [100.0, 100, 100, 100, 100, 100]
    assert raw["dividend"].iloc[2] == 1.0


def test_split_view_round_trips_from_raw_basis():
    raw = adjust.adjust(_split_basis_frame(), config.BASIS_SPLIT, "raw")
    back = adjust.adjust(raw, config.BASIS_RAW, "split")
    pd.testing.assert_series_equal(back["close"], _split_basis_frame()["close"])
    pd.testing.assert_series_equal(back["volume"], _split_basis_frame()["volume"])


def test_as_of_before_split_shows_prices_as_seen_then():
    d = _days(6)
    seen = adjust.adjust(_split_basis_frame(), config.BASIS_SPLIT, "split", as_of=d[2])
    assert list(seen["close"]) == [100.0, 102.0, 104.0]       # nobody knew about the split yet
    assert len(seen) == 3


def test_total_view_reinvests_dividend_and_keeps_last_price():
    tot = adjust.adjust(_split_basis_frame(), config.BASIS_SPLIT, "total")
    factor = 1 - 0.5 / 51.0                                   # dividend on day 3 over day-2 close
    assert tot["close"].iloc[0] == pytest.approx(50.0 * factor)
    assert tot["close"].iloc[1] == pytest.approx(51.0 * factor)
    assert tot["close"].iloc[2] == 52.0
    assert tot["close"].iloc[-1] == 55.0
    # total return over the window = price return + reinvested dividend
    assert tot["close"].iloc[-1] / tot["close"].iloc[0] > 55.0 / 50.0


def test_total_basis_cannot_be_unadjusted():
    with pytest.raises(ValueError):
        adjust.adjust(_split_basis_frame(), config.BASIS_TOTAL, "split")


def test_dividend_larger_than_price_is_ignored():
    f = _split_basis_frame()
    f.loc[2, "dividend"] = 999.0
    tot = adjust.adjust(f, config.BASIS_SPLIT, "total")
    assert tot["close"].iloc[0] == 50.0


# ── Store ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_reserved_windows_names_are_safe():
    assert config.symbol_to_filename("PRN") == "@PRN"
    assert config.filename_to_symbol("@PRN") == "PRN"
    store.write_daily("yahoo", "PRN", _split_basis_frame())
    store.write_daily("yahoo", "BRK-B", _split_basis_frame())
    assert store.list_symbols() == ["BRK-B", "PRN"]


def test_normalize_handles_yfinance_columns_and_tz():
    idx = pd.DatetimeIndex(["2024-01-02 05:00", "2024-01-03 05:00"], tz="UTC", name="Date")
    raw = pd.DataFrame({"Open": [1, 2], "High": [2, 3], "Low": [0.5, 1], "Close": [1.5, np.nan], "Adj Close": [1, 2],
                        "Volume": [10, 20], "Dividends": [0, 0], "Stock Splits": [0, 0]}, index=idx)
    out = store.normalize_daily(raw)
    assert list(out.columns) == store.DAILY_COLS
    assert len(out) == 1 and out["date"].iloc[0] == pd.Timestamp("2024-01-02")


def test_merge_appends_and_incoming_wins():
    f = _split_basis_frame()
    store.write_daily("yahoo", "AAA", f.iloc[:4])
    newer = f.iloc[3:].copy()
    newer.loc[newer.index[0], "close"] = 99.0
    assert store.write_daily("yahoo", "AAA", newer, merge=True) == 6
    assert store.read_daily("yahoo", "AAA")["close"].iloc[3] == 99.0


def test_unknown_source_is_rejected():
    with pytest.raises(store.StoreError):
        store.write_daily("mystery", "AAA", _split_basis_frame())


def test_tiingo_no_split_marker_becomes_zero():
    f = _split_basis_frame().rename(columns={"dividend": "divCash", "split": "splitFactor"})
    f["splitFactor"] = [1.0, 1, 1, 2.0, 1, 1]
    assert list(store.normalize_daily(f)["split"]) == [0, 0, 0, 2.0, 0, 0]


def test_intraday_accrues_and_rescales_on_split():
    ts = pd.date_range("2024-06-06 13:30", periods=3, freq="5min", tz="UTC")
    a = pd.DataFrame({"ts": ts, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10.0})
    store.write_intraday("5m", "yahoo", "NVDA", a)
    later = a.assign(ts=ts + pd.Timedelta(days=5))
    assert store.write_intraday("5m", "yahoo", "NVDA", later) == 6
    store.rescale_intraday_for_split("yahoo", "NVDA", "2024-06-10", 10.0)
    got = store.read_intraday("5m", "yahoo", "NVDA")
    assert list(got["close"]) == [10.0] * 3 + [100.0] * 3
    assert got["volume"].iloc[0] == 100.0


# ── Read API ──────────────────────────────────────────────────────────────────────────────────────────────────
def test_bars_cut_at_as_of_and_report_missing():
    store.write_daily("yahoo", "AAA", _split_basis_frame())
    d = _days(6)
    got = api.bars(["AAA", "NOPE"], as_of=d[1])
    assert list(got) == ["AAA"] and len(got["AAA"]) == 2
    assert got["AAA"]["close"].iloc[-1] == 102.0
    with pytest.raises(api.MissingData) as e:
        api.bars(["AAA", "NOPE"], on_missing="raise")
    assert e.value.missing == ["NOPE"]


def test_better_source_wins_and_can_be_forced():
    y = _split_basis_frame()
    store.write_daily("yahoo", "AAA", y)
    raw = adjust.adjust(y, config.BASIS_SPLIT, "raw")
    raw["close"] = raw["close"] + 0.01
    store.write_daily("tiingo", "AAA", raw)
    assert api.bars("AAA")["AAA"].attrs["source"] == "tiingo"
    assert api.bars("AAA", source="yahoo")["AAA"].attrs["source"] == "yahoo"
    assert api.bars("AAA", adjust="split")["AAA"]["close"].iloc[0] == pytest.approx(50.005)


def test_panel_is_wide():
    store.write_daily("yahoo", "AAA", _split_basis_frame())
    store.write_daily("yahoo", "BBB", _split_basis_frame().iloc[2:])
    p = api.panel("close", ["AAA", "BBB"])
    assert p.shape == (6, 2) and p["BBB"].isna().sum() == 2


def test_interval_universe_is_point_in_time():
    u = pd.DataFrame({"symbol": ["OLD", "NEW", "BOTH"],
                      "start": pd.to_datetime(["2000-01-01", "2015-01-01", "2000-01-01"]),
                      "end": pd.to_datetime(["2010-01-01", None, None])})
    store.write_parquet(u, config.universe_path("sp500"))
    assert api.universe("sp500", "2005-06-01") == ["BOTH", "OLD"]
    assert api.universe("sp500", "2010-01-01") == ["BOTH"]            # end date is the first day OUT
    assert api.universe("sp500", "2020-06-01") == ["BOTH", "NEW"]


def test_snapshot_universe_uses_latest_snapshot_not_after():
    u = pd.DataFrame({"date": pd.to_datetime(["2024-01-31", "2024-01-31", "2024-02-29"]),
                      "symbol": ["A", "B", "C"]})
    store.write_parquet(u, config.universe_path("liquid_us"))
    assert api.universe("liquid_us", "2024-01-15") == []
    assert api.universe("liquid_us", "2024-02-15") == ["A", "B"]
    assert api.universe("liquid_us", "2024-03-15") == ["C"]
    with pytest.raises(KeyError):
        api.universe("nope")


def test_series_respects_available_date():
    s = pd.DataFrame({"date": pd.to_datetime(["2024-01-31", "2024-02-29"]), "value": [3.7, 3.9],
                      "available": pd.to_datetime(["2024-03-10", "2024-04-10"]), "source": "fred"})
    store.write_parquet(s, config.series_path("UNRATE"))
    assert len(api.series("UNRATE", as_of="2024-03-01")) == 0
    assert list(api.series("UNRATE", as_of="2024-03-15")) == [3.7]


def test_fundamentals_hide_later_restatements():
    rows = pd.DataFrame({
        "symbol": "AAA", "concept": "Revenues", "unit": "USD", "value": [100.0, 90.0],
        "period_start": pd.to_datetime(["2023-01-01"] * 2), "period_end": pd.to_datetime(["2023-03-31"] * 2),
        "fiscal_year": 2023, "fiscal_period": "Q1", "form": ["10-Q", "10-K"],
        "filed": pd.to_datetime(["2023-05-01", "2024-02-01"]), "accession": ["a", "b"]})
    store.write_parquet(rows, config.root() / "fundamentals" / "AAA.parquet")
    assert api.fundamentals("AAA", as_of="2023-04-30").empty
    assert api.fundamentals("AAA", as_of="2023-06-01")["value"].iloc[0] == 100.0
    assert api.fundamentals("AAA", as_of="2024-06-01")["value"].iloc[0] == 90.0


# ── Quality ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_clean_drops_prelisting_and_broken_bars():
    f = _split_basis_frame()
    f.loc[0:1, "volume"] = 0.0                 # flat bars before the listing
    for c in ("open", "high", "low"):
        f.loc[0:1, c] = f.loc[0:1, "close"]
    f.loc[4, "low"] = f.loc[4, "high"] + 5     # impossible bar
    out = quality.clean(f, "AAA")
    assert len(out) == 3 and out["date"].iloc[0] == f["date"].iloc[2]
    assert len(quality.clean(f, "^VIX")) == 5  # index: volume rule skipped


def test_check_flags_missed_split_and_gap():
    d = pd.bdate_range("2020-01-01", periods=30)
    close = np.r_[np.full(15, 100.0), np.full(15, 50.0)] + np.arange(30) * 0.01
    f = pd.DataFrame({"date": d, "open": close, "high": close + 1, "low": close - 1, "close": close,
                      "volume": 1000.0, "dividend": 0.0, "split": 0.0})
    f = f.drop(index=range(20, 28)).reset_index(drop=True)
    checks = {i["check"]: i for i in quality.check_daily(f, "AAA")}
    assert "possible missed 2-for-1" in checks["unexplained_jump"]["detail"]
    assert "date_gap" in checks
    f.loc[15, "split"] = 2.0
    assert "unexplained_jump" not in {i["check"] for i in quality.check_daily(f, "AAA")}


def test_reconcile_counts_disagreements():
    a = _split_basis_frame()
    b = a.copy()
    b.loc[2, "close"] *= 1.05
    r = quality.reconcile(a, b)
    assert r["overlap"] == 6 and r["mismatch"] == 1


# ── Parsers ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_parse_french():
    text = ("This file was created by CMPT\n\n,Mkt-RF,SMB,HML,RF\n19260701,    0.10,   -0.25,   -0.27,    0.009\n"
            "19260702,    0.45,   -0.33,   -0.06,    0.009\n\nCopyright 2026\n")
    df = free_series.parse_french_csv(text)
    assert list(df.columns) == ["date", "Mkt-RF", "SMB", "HML", "RF"] and len(df) == 2
    assert df["date"].iloc[0] == pd.Timestamp("1926-07-01")


def test_parse_finra_drops_footer():
    text = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20240102|AAPL|100|1|250|B,Q,N\n1\n"
    df = free_series.parse_finra_shvol(text)
    assert len(df) == 1 and df["short_volume"].iloc[0] == 100 and df["date"].iloc[0] == pd.Timestamp("2024-01-02")


def test_parse_sp500_intervals():
    df = free_series.parse_sp500_intervals("ticker,start_date,end_date\nBRK.B,2010-02-16,\nAABA,1999-12-08,2017-06-19\n")
    assert list(df["symbol"]) == ["AABA", "BRK-B"] and pd.isna(df["end"].iloc[1])


def test_earnings_from_8k_item_202():
    filings = pd.DataFrame({
        "form": ["8-K", "8-K", "10-Q", "8-K"],
        "items": ["2.02,9.01", "5.02", "", "2.02"],
        "filingDate": ["2024-02-01", "2024-03-01", "2024-02-02", "2024-05-02"],
        "acceptanceDateTime": ["2024-02-01T21:30:38.000Z", "2024-03-01T13:00:00.000Z", "2024-02-02T11:00:00.000Z",
                               "2024-05-02T11:05:00.000Z"],
        "accessionNumber": ["a", "b", "c", "d"]})
    e = edgar.earnings_from_filings("AAA", filings)
    assert list(e["date"]) == [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-05-02")]
    assert list(e["session"]) == ["amc", "bmo"]


def test_facts_to_frame_keeps_filing_date():
    facts = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        {"start": "2023-01-01", "end": "2023-03-31", "val": 5, "accn": "x", "fy": 2023, "fp": "Q1", "form": "10-Q",
         "filed": "2023-05-01"}]}}, "Goodwill": {"units": {"USD": [{"end": "2023-03-31", "val": 1, "filed": "x"}]}}}}}
    df = edgar.facts_to_frame("AAA", facts)
    assert len(df) == 1 and df["filed"].iloc[0] == pd.Timestamp("2023-05-01") and df["concept"].iloc[0] == "Revenues"


def test_sec_requires_identified_client(monkeypatch):
    from pitstore.sources import http
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(http.SourceUnavailable):
        http.sec_headers()


def test_parse_tiingo_prices():
    text = ("date,close,high,low,open,volume,adjClose,adjHigh,adjLow,adjOpen,adjVolume,divCash,splitFactor\n"
            "2020-08-28,499.23,505.77,498.31,504.05,46907479,124.0,125.0,123.0,124.5,187629916,0.0,1.0\n"
            "2020-08-31,129.04,131.0,126.0,127.58,225702700,128.0,130.0,125.0,126.5,225702700,0.0,4.0\n")
    store.write_daily("tiingo", "AAPL", vendors.parse_tiingo_prices(text))
    got = api.bars("AAPL", adjust="split")["AAPL"]
    assert got["close"].iloc[0] == pytest.approx(499.23 / 4)
    assert api.bars("AAPL", adjust="raw")["AAPL"]["close"].iloc[0] == 499.23


def test_import_sharadar_style_csv_with_actions(tmp_path):
    sep = tmp_path / "sep.csv"
    sep.write_text("ticker,date,open,high,low,close,volume,closeadj,closeunadj\n"
                   "DEAD,2019-01-02,5,6,4,5,1000,5,10\nDEAD,2019-01-03,5,6,4,5.5,1000,5.5,5.5\n"
                   "LIVE,2019-01-02,9,9,9,9,10,9,9\n")
    act = tmp_path / "actions.csv"
    act.write_text("date,action,ticker,name,value,contraticker,contraname\n2019-01-03,split,DEAD,Dead Co,2.0,,\n"
                   "2019-01-03,dividend,LIVE,Live Co,0.1,,\n2019-01-03,delisted,DEAD,Dead Co,,,\n")
    stats = vendors.import_long_csv(str(sep), "sharadar", actions_path=str(act))
    assert stats == {"rows": 3, "symbols": 2}
    assert store.read_daily("sharadar", "DEAD")["split"].iloc[1] == 2.0
    assert api.bars("DEAD", adjust="raw")["DEAD"]["close"].iloc[0] == 10.0


# ── Yahoo guard ───────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("when,ok", [
    (datetime(2026, 12, 14, 10, 0), False), (datetime(2026, 12, 14, 16, 14), False),
    (datetime(2026, 12, 14, 16, 15), True), (datetime(2026, 12, 14, 8, 59), True),
    (datetime(2026, 12, 13, 11, 0), True)])
def test_yahoo_bulk_pull_blocked_in_market_hours(when, ok):
    assert yahoo.bulk_pull_allowed(when.replace(tzinfo=ZoneInfo("America/New_York"))) is ok


# ── Derived ───────────────────────────────────────────────────────────────────────────────────────────────────
def _write_random_walks(n_syms=6, n_days=320):
    rng = np.random.default_rng(7)
    d = pd.bdate_range("2018-01-01", periods=n_days)
    for i in range(n_syms):
        close = 20.0 * np.exp(np.cumsum(rng.normal(0.0005 * (i - 2), 0.02, n_days)))
        store.write_daily("yahoo", f"S{i}", pd.DataFrame({
            "date": d, "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
            "volume": 1_000_000.0 * (i + 1) / 3, "dividend": 0.0, "split": 0.0}))
    return d


def test_security_master_marks_stopped_symbols():
    d = _write_random_walks()
    dead = store.read_daily("yahoo", "S0").iloc[:100]
    store.write_daily("yahoo", "S0", dead, force=True)
    m = derive.build_security_master().set_index("symbol")
    assert m.loc["S0", "status"] == "delisted" and m.loc["S1", "status"] == "active"
    assert "S0" in api.universe("listed", d[50]) and "S0" not in api.universe("listed", d[200])


def test_liquid_universe_and_breadth():
    d = _write_random_walks()
    wide = derive.load_wide([f"S{i}" for i in range(6)])
    uni = derive.liquid_universe_history(wide, min_avg_volume=500_000)
    assert "S0" not in set(uni["symbol"])                       # 333K shares/day: below the screen
    assert {"S2", "S5"} <= set(api.universe("liquid_us", d[-1]))
    mask = derive.membership_mask("liquid_us", wide["close"].index, wide["close"].columns)
    assert not mask.iloc[0].any() and mask.iloc[-1].sum() >= 4
    b = derive.breadth(wide, prefix="breadth", min_names=3)
    row = b.iloc[-1]
    assert row["advancing"] + row["declining"] <= row["n"] == 6
    assert 0 <= row["pct_above_sma200"] <= 100
    assert "BREADTH_PCT_ABOVE_SMA50" in api.series_names()      # names are case-insensitive, stored upper
    assert api.series("breadth_mco_raw").notna().all()


# ── Review fixes (2026-12-13) ─────────────────────────────────────────────────────────────────────────────────
def test_truncated_replacement_is_refused_and_previous_kept():
    f = pd.concat([_split_basis_frame()] * 1).assign(split=0.0, dividend=0.0)
    long = pd.DataFrame({"date": _days(400), "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 5.0})
    store.write_daily("yahoo", "AAA", long)
    with pytest.raises(store.TruncatedReplacement):
        store.write_daily("yahoo", "AAA", long.iloc[-50:])           # upstream answered with the tail only
    assert len(store.read_daily("yahoo", "AAA")) == 400
    store.write_daily("yahoo", "AAA", long.iloc[-50:], force=True)
    assert len(store.read_daily("yahoo", "AAA")) == 50
    assert len(pd.read_parquet(config.bars_path("1d", "yahoo", "AAA").with_suffix(".prev"))) == 400
    assert store.list_symbols() == ["AAA"]                           # .prev copies are not symbols
    assert len(f) == 6


def test_spinoff_ratio_scales_volume_like_any_split():
    """Yahoo scales volume by its spin-off ratios too (measured against FINRA volume), so raw undoes them."""
    f = _split_basis_frame()
    f["split"] = [0, 0, 0, 1.281, 0, 0]
    raw = adjust.adjust(f, config.BASIS_SPLIT, "raw")
    assert raw["close"].iloc[0] == pytest.approx(50.0 * 1.281)
    assert raw["volume"].iloc[0] == pytest.approx(200.0 / 1.281) and raw["volume"].iloc[-1] == 100.0


def test_edgar_acceptance_time_is_utc():
    """Real values from a live pull: AAPL after the close in winter and summer, JPM before the open."""
    got = edgar.parse_accepted(["2026-11-02T21:30:23.000Z", "2026-07-30T20:30:28.000Z", "2026-07-14T10:30:38.000Z",
                                "2026-01-13T11:41:09.000Z"])
    assert [edgar.session_of(t) for t in got] == ["amc", "amc", "bmo", "bmo"]


def test_sharadar_import_needs_actions(tmp_path):
    p = tmp_path / "sep.csv"
    p.write_text("ticker,date,open,high,low,close,volume\nA,2019-01-02,1,1,1,1,1\n")
    with pytest.raises(store.StoreError):
        vendors.import_long_csv(str(p), "sharadar")


def test_sp500_breadth_scaled_to_index_size_with_coverage():
    _write_random_walks()
    wide = derive.load_wide([f"S{i}" for i in range(6)])
    b = derive.breadth(wide, prefix="breadth_sp500", min_names=3, nominal_size=500)
    assert b["coverage"].iloc[-1] == pytest.approx(6 / 500)
    plain = derive.breadth(wide, prefix="breadth", min_names=3)
    assert abs(b["mco_raw"].iloc[-1]) == pytest.approx(abs(plain["mco_raw"].iloc[-1]) * 500 / 6)


def test_negative_futures_and_yields_survive_cleaning():
    f = _split_basis_frame()
    f.loc[2, ["open", "high", "low", "close"]] = [-10.0, -5.0, -40.0, -37.63]
    assert len(quality.clean(f, "CL=F")) == 6 and len(quality.clean(f, "^IRX")) == 6
    assert len(quality.clean(f, "AAA")) == 5
    assert not [i for i in quality.check_daily(f, "CL=F") if i["check"] == "non_positive_price"]


def test_intraday_csv_with_datetime_column():
    df = pd.DataFrame({"Datetime": ["2023-12-14 09:30:00-05:00", "2023-12-14 10:30:00-05:00"], "Open": [1, 2],
                       "High": [2, 3], "Low": [1, 2], "Close": [1.5, 2.5]})
    out = store.normalize_intraday(df)
    assert len(out) == 2 and out["ts"].iloc[0] == pd.Timestamp("2023-12-14 14:30", tz="UTC")
    assert out["volume"].isna().all()


# ── Reference features from filings (sector, cap, growth, quarters) ───────────────────────────────────────────
def _write_facts(symbol="AAA"):
    """Two fiscal years. Q1-Q3 reported as quarters, Q4 only inside the annual figure; FY2023 Q1 restated later."""
    rows = []

    def add(concept, start, end, val, filed, form="10-Q"):
        rows.append({"symbol": symbol, "concept": concept, "unit": "USD", "value": float(val),
                     "period_start": pd.Timestamp(start) if start else pd.NaT, "period_end": pd.Timestamp(end),
                     "fiscal_year": pd.Timestamp(end).year, "fiscal_period": "", "form": form,
                     "filed": pd.Timestamp(filed), "accession": f"{concept}{end}{filed}"})

    for y, base in ((2022, 100.0), (2023, 150.0)):
        q = [(f"{y}-01-01", f"{y}-03-31", f"{y}-05-01"), (f"{y}-04-01", f"{y}-06-30", f"{y}-08-01"),
             (f"{y}-07-01", f"{y}-09-30", f"{y}-11-01")]
        for i, (s, e, filed) in enumerate(q):
            add("Revenues", s, e, base + i, filed)
            add("GrossProfit", s, e, (base + i) * 0.4, filed)
            add("OperatingIncomeLoss", s, e, (base + i) * (0.10 if y == 2022 else 0.20), filed)
            add("NetIncomeLoss", s, e, 10.0, filed)
            add("EarningsPerShareDiluted", s, e, 1.0 if y == 2022 else 1.5, filed)
        for concept, total in (("Revenues", 4 * base + 6), ("GrossProfit", (4 * base + 6) * 0.4),
                               ("OperatingIncomeLoss", 50.0), ("NetIncomeLoss", 40.0),
                               ("EarningsPerShareDiluted", 4.0 if y == 2022 else 6.0)):
            add(concept, f"{y}-01-01", f"{y}-12-31", total, f"{y + 1}-02-15", "10-K")
    add("Revenues", "2023-01-01", "2023-03-31", 999.0, "2024-06-01")                 # later restatement
    add("EntityCommonStockSharesOutstanding", None, "2023-04-20", 1_000_000, "2023-05-01")
    add("EntityPublicFloat", None, "2022-06-30", 8_000_000, "2023-02-15", "10-K")
    add("StockholdersEquity", None, "2023-09-30", 200.0, "2023-11-01")
    store.write_parquet(pd.DataFrame(rows), config.root() / "fundamentals" / f"{symbol}.parquet")


def test_sic_to_sector():
    from pitstore import reference as R
    assert R.sector_from_sic(3674) == "Technology" and R.sector_from_sic("2834") == "Healthcare"
    assert R.sector_from_sic(6021) == "Financial" and R.sector_from_sic(6798) == "Real Estate"
    assert R.sector_from_sic(1311) == "Energy" and R.sector_from_sic(4911) == "Utilities"
    assert R.sector_from_sic(None) is None and R.sector_from_sic(9995) is None


def test_quarters_derive_q4_and_use_first_reported_numbers():
    from pitstore import reference as R
    _write_facts()
    qs = R.quarters("AAA")
    assert [q["period_end"] for q in qs][:4] == ["2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31"]
    q4 = qs[3]
    assert q4["revenue"] == pytest.approx(406 - (100 + 101 + 102)) and q4["visible_from"] == "2023-02-15"
    assert qs[4]["revenue"] == 150.0                              # not the 999 restated a year later
    assert qs[0]["gross_margin"] == pytest.approx(40.0) and qs[4]["operating_margin"] == pytest.approx(20.0)


def test_snapshot_is_point_in_time():
    from datetime import date
    from pitstore import reference as R
    _write_facts()
    assert R.snapshot("AAA", date(2022, 4, 30), 10.0) == {}                        # nothing filed yet
    early = R.snapshot("AAA", date(2023, 4, 30), 10.0)
    assert "market_cap" not in early and len(early["fq_quarters"]) == 4
    s = R.snapshot("AAA", date(2023, 5, 2), 10.0)
    assert s["market_cap"] == 10_000_000.0 and s["float_shares"] == 800_000.0
    assert s["fv_sales_growth_qoq"] == pytest.approx(50.0) and s["fv_eps_growth_qoq"] == pytest.approx(50.0)
    assert s["fv_as_of"] == date(2023, 5, 2) and "fv_roe_pct" not in s
    late = R.snapshot("AAA", date(2023, 11, 2), 10.0)
    assert late["fv_roe_pct"] == pytest.approx(100.0 * 40.0 / 200.0)               # last four quarters / equity


# ── Macro event history ───────────────────────────────────────────────────────────────────────────────────────
def test_parse_alfred_release_dates():
    from pitstore.sources import macro_events as M
    text = "Release: Employment Situation\nFile Created: 2026-12-13 11:50 AM CST\n\nRelease Dates:\n2019-01-04\n2019-02-01\n2019-02-01\n"
    assert M.parse_alfred_dates(text) == [date_(2019, 1, 4), date_(2019, 2, 1)]


def test_parse_fed_meeting_pages():
    from pitstore.sources import macro_events as M
    hist = ("<h5>January 9 Conference Call - 2008</h5><h5>January 29-30 Meeting - 2008</h5>"
            "<h5>March 18 Meeting - 2008</h5><h5>April 30-May 1 Meeting - 2008</h5>")
    assert M.parse_fed_historical(hist, 2008) == [date_(2008, 1, 30), date_(2008, 3, 18), date_(2008, 5, 1)]
    cur = ('<h4><a id="1">2026 FOMC Meetings</a></h4>'
           '<div class="fomc-meeting__month col"><strong>January</strong></div><div class="fomc-meeting__date col">27-28</div>'
           '<div class="fomc-meeting__month col"><strong>Apr/May</strong></div><div class="fomc-meeting__date col">30-1*</div>'
           '<div class="fomc-meeting__month col"><strong>March</strong></div><div class="fomc-meeting__date col">3 (unscheduled)</div>')
    assert M.parse_fed_current(cur) == [date_(2026, 1, 28), date_(2026, 5, 1)]


def test_zero_volume_history_with_real_ranges_is_kept():
    """After big reverse splits Yahoo rounds restated volume to 0 for years of real trading (XXII, GPUS)."""
    f = _split_basis_frame()
    f["volume"] = [0.0, 0.0, 0.0, 0.0, 50.0, 60.0]
    assert len(quality.clean(f, "XXII")) == 6


def test_replacement_cut_short_at_the_end_is_refused():
    long = pd.DataFrame({"date": _days(400), "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 5.0})
    store.write_daily("yahoo", "AAA", long)
    with pytest.raises(store.TruncatedReplacement):
        store.write_daily("yahoo", "AAA", long.iloc[:380])          # 95% of rows, but 20 sessions short
    assert len(store.read_daily("yahoo", "AAA")) == 400


def test_missing_universe_symbols_are_queued_for_fetch():
    store.write_daily("yahoo", "HAVE", _split_basis_frame())
    store.write_parquet(pd.DataFrame({"date": pd.to_datetime(["2026-12-10"] * 2 + ["2026-12-11"] * 2),
                                      "symbol": ["OLD", "HAVE", "HAVE", "NEW"]}), config.universe_path("screen_daily"))
    (config.root() / "_manifest").mkdir(parents=True, exist_ok=True)
    (config.root() / "_manifest" / "yahoo_no_data.txt").write_text("FAILED1\nHAVE\n")
    assert yahoo.missing_universe_symbols() == ["NEW", "FAILED1"]


def test_data_version_changes_with_each_logged_run():
    assert store.data_version() == "empty"
    store.log_run("x", "y", n=1)
    a = store.data_version()
    store.log_run("x", "y", n=2)
    assert a != store.data_version() and "/" in a


# ── Insider transactions (SEC Forms 3/4/5) ────────────────────────────────────────────────────────────────────
def _insider_zip(trans_rows, owners=None, subs=None):
    import io
    import zipfile
    subs = subs or [("A-1", "31-JAN-2019", "4", "0000000011", "ACME CORP", "nyse: acme", "")]
    owners = owners or [("A-1", "0000000501", "Doe Jane", "Director,Officer", "CEO")]
    sub_cols = ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL",
                "AFF10B5ONE"]
    own_cols = ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"]
    tr_cols = ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_DATE", "TRANS_CODE", "EQUITY_SWAP_INVOLVED",
               "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD", "SHRS_OWND_FOLWNG_TRANS",
               "DIRECT_INDIRECT_OWNERSHIP"]

    def tsv(cols, rows):
        return "\n".join(["\t".join(cols)] + ["\t".join(map(str, r)) for r in rows]) + "\n"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("SUBMISSION.tsv", tsv(sub_cols, subs))
        z.writestr("REPORTINGOWNER.tsv", tsv(own_cols, owners))
        z.writestr("NONDERIV_TRANS.tsv", tsv(tr_cols, trans_rows))
    return buf.getvalue()


def test_insider_quarter_parses_and_is_visible_the_next_session():
    blob = _insider_zip([("A-1", "7", "29-JAN-2019", "P", "0", "1000.0", "12.50", "A", "5000.0", "D"),
                         ("A-1", "8", "29-JAN-0019", "F", "0", "200.0", "12.50", "D", "4800.0", "D")])
    df = insiders.parse_quarter(blob)
    buy = df[df["line"] == 7].iloc[0]
    assert buy["symbol"] == "ACME" and buy["value"] == 12500.0 and buy["is_officer"] and buy["is_director"]
    assert buy["filed"] == pd.Timestamp("2019-01-31") and buy["available"] == pd.Timestamp("2019-02-01")
    assert pd.isna(df[df["line"] == 8].iloc[0]["trans_date"])            # typo year is not a date
    assert list(insiders.open_market_buys(df)["line"]) == [7]            # tax withholding is not a buy


def test_insider_symbols_are_normalised():
    got = insiders.clean_symbol(pd.Series(["NYSE: ibm", "brk.b", "NONE", "N/A", "aapl ", "ABC, ABCW", "12345"]))
    assert list(got) == ["IBM", "BRK-B", "", "", "AAPL", "ABC", ""]


def test_insider_trades_respect_as_of_and_cluster_counts_distinct_people():
    subs = [(f"A-{i}", d, "4", "0000000011", "ACME CORP", "ACME", "") for i, d in
            enumerate(["04-MAR-2019", "05-MAR-2019", "05-MAR-2019", "20-MAR-2019"], 1)]
    owners = [("A-1", "501", "One", "Officer", "CEO"), ("A-2", "502", "Two", "Director", ""),
              ("A-3", "502", "Two", "Director", ""), ("A-4", "503", "Three", "Director", "")]
    trans = [(f"A-{i}", str(i), "01-MAR-2019", "P", "0", "100.0", "10.0", "A", "100.0", "D") for i in range(1, 5)]
    df = insiders.parse_quarter(_insider_zip(trans, owners, subs))
    store.upsert(config.table_path(insiders.TABLE, "2019"), df, insiders.KEYS)
    assert len(api.insider_trades("ACME", as_of="2019-03-05")) == 1      # filed on the 4th, usable on the 5th
    assert len(api.insider_trades("ACME", as_of="2019-03-06")) == 3
    assert len(api.insider_trades(None, codes=("S",))) == 0
    c = insiders.cluster_buys(api.insider_trades("ACME"), window_days=30, min_insiders=3)
    assert list(c["available"]) == [pd.Timestamp("2019-03-21")] and c["n_insiders"].iloc[0] == 3


def test_insider_index_page_links_are_found():
    html = '<a href="/files/structureddata/data/insider-transactions-data-sets/2019q1_form345.zip">x</a>' \
           '<a href="/files/other/2026q3_form345.zip">y</a>'
    links = insiders.parse_index(html)
    assert list(links) == ["2019q1", "2026q3"] and links["2019q1"].startswith("https://www.sec.gov/files/")


def test_quarters_survive_a_company_that_reports_no_gross_profit():
    """Real case (banks, Agilent): one metric has no rows at all; the visible date must still be a date."""
    from pitstore import reference as R
    _write_facts()
    p = config.root() / "fundamentals" / "AAA.parquet"
    df = pd.read_parquet(p)
    store.write_parquet(df[~df["concept"].isin(["GrossProfit", "CostOfRevenue", "CostOfGoodsAndServicesSold"])], p)
    q = R.quarters("AAA")
    assert len(q) and all(pd.notna(pd.Timestamp(r["visible_from"])) for r in q)


def test_history_starting_long_after_first_filing_is_flagged():
    from pitstore import quality
    issues = quality.history_vs_filings(
        {"CUT": pd.Timestamp("2026-12-02"), "OK": pd.Timestamp("2019-06-20"), "NOFILE": pd.Timestamp("2026-01-05")},
        {"CUT": pd.Timestamp("2019-08-13", tz="UTC"), "OK": pd.Timestamp("2019-08-13")})
    assert [i["symbol"] for i in issues] == ["CUT"]
    assert issues[0]["severity"] == "warn" and issues[0]["check"] == "history_starts_after_filings"


def test_intraday_top_up_asks_for_everything_when_a_symbol_is_new_or_stale(monkeypatch):
    from pitstore.sources import yahoo

    now = pd.Timestamp.now(tz="UTC").floor("h")
    def hourly(end, n=5):
        ts = pd.date_range(end=end, periods=n, freq="h")
        return pd.DataFrame({"ts": ts, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
    store.write_intraday("1h", "yahoo", "FRESH", hourly(now - pd.Timedelta(days=2)))
    store.write_intraday("1h", "yahoo", "STALE", hourly(now - pd.Timedelta(days=40)))
    asked = {}

    def fake_download(symbols, **kw):
        for s in symbols:
            asked[s] = kw["period"]
        return {}

    monkeypatch.setattr(yahoo, "_download", fake_download)
    monkeypatch.setattr(yahoo, "wait_until_allowed", lambda force=False, poll=300: None)
    yahoo.update_intraday(["FRESH", "STALE", "NEW"], "1h", pause=0, topup=True)
    assert asked == {"FRESH": "1mo", "STALE": "730d", "NEW": "730d"}

    asked.clear()
    yahoo.update_intraday(["FRESH"], "1h", pause=0)          # not a top-up: always everything
    assert asked == {"FRESH": "730d"}


def test_short_interest_parse_store_and_publication_lag(monkeypatch):
    from datetime import date
    from pitstore.sources import free_series as S, http

    head = ("accountingYearMonthNumber|symbolCode|issueName|issuerServicesGroupExchangeCode|marketClassCode|"
            "currentShortPositionQuantity|previousShortPositionQuantity|stockSplitFlag|averageDailyVolumeQuantity|"
            "daysToCoverQuantity|revisionFlag|changePercent|changePreviousNumber|settlementDate\n")
    quoted = ('"20240131"|"AAA"|"Aaa Inc."|"A"|"NYSE"|"1000"|"800"||"500"|"2.00"||"25.00"|"200"|"2024-01-31"\n')
    plain = ("20240115|AAA|Aaa Inc.|A|NYSE|800|700||400|2.00||14.29|100|2024-01-12\n"
             '20240115|QQQQ|Odd "Name Corp|A|NYSE|5|5||1|5.00||0|0|2024-01-12\n')        # stray quote in a name
    df = S.parse_finra_short_interest(head + quoted)
    assert df["short_interest"].iloc[0] == 1000 and df["date"].iloc[0] == pd.Timestamp("2024-01-31")
    assert df["available"].iloc[0] == pd.Timestamp("2024-02-13")              # 9 business days later

    assert S._si_probe_day(date(2024, 1, 12)) and S._si_probe_day(date(2024, 1, 31))
    assert not S._si_probe_day(date(2024, 1, 22)) and not S._si_probe_day(date(2024, 1, 13))   # mid-window, Saturday

    files = {"20240112": head + plain, "20240131": head + quoted}
    asked = []

    class R:
        def __init__(self, text): self.text = text

    def fake_get(url, **kw):
        ymd = url.rsplit("shrt", 1)[1][:8]
        asked.append(ymd)
        return R(files[ymd]) if ymd in files else None

    monkeypatch.setattr(http, "get", fake_get)
    out = S.fetch_finra_short_interest(start=date(2024, 1, 1), end=date(2024, 2, 5))
    assert out == {"files": 2, "rows": 3} and "20240122" not in asked
    got = api.short_interest("AAA")
    assert list(got["short_interest"]) == [800, 1000]
    assert list(api.short_interest("AAA", as_of="2024-02-05")["short_interest"]) == [800]     # Jan 31 not public yet
    asked.clear()
    S.fetch_finra_short_interest(end=date(2024, 2, 16))                        # resumes after the last stored date
    assert asked and min(asked) > "20240131"


def test_alpaca_intraday_pages_resumes_and_splits_regular_from_extended_hours(monkeypatch):
    from pitstore.sources import alpaca, http

    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    bar = lambda t, c: {"t": t, "o": c, "h": c, "l": c, "c": c, "v": 10, "n": 1, "vw": c}
    pages = {None: {"bars": [bar("2024-01-02T13:00:00Z", 1.0), bar("2024-01-02T14:30:00Z", 2.0)], "next_page_token": "p2"},
             "p2": {"bars": [bar("2024-01-02T20:55:00Z", 3.0), bar("2024-01-02T21:00:00Z", 4.0)], "next_page_token": None}}
    calls = []

    class R:
        def __init__(self, j): self._j = j
        def json(self): return self._j

    def fake_get(url, headers=None, params=None, **kw):
        calls.append((url, dict(params)))
        assert headers["APCA-API-KEY-ID"] == "k"
        return R(pages[params.get("page_token")])

    monkeypatch.setattr(http, "get", fake_get)
    out = alpaca.fetch_intraday(["BRK-B"], "5m", end="2024-01-03", pause=0)
    assert out == {"symbols": 1, "bars": 4, "failed": 0}
    assert calls[0][0].endswith("/BRK.B/bars") and calls[0][1]["timeframe"] == "5Min" and len(calls) == 2
    ext = api.intraday("BRK-B", "5m", source="alpaca_ext")
    reg = api.intraday("BRK-B", "5m", source="alpaca")
    assert list(ext["close"]) == [1.0, 2.0, 3.0, 4.0]
    assert list(reg["close"]) == [2.0, 3.0]                  # 08:00 pre-market and the 16:00 bar are left out

    calls.clear()
    pages[None] = {"bars": [], "next_page_token": None}
    alpaca.fetch_intraday(["BRK-B"], "5m", end="2024-01-04", pause=0)
    assert calls[0][1]["start"] == "2024-01-02T21:00:01Z"   # resumes after the last stored bar
    assert alpaca.stored_symbols("5m") == ["BRK-B"] and store.intraday_sources("BRK-B") == ["alpaca", "alpaca_ext"]

    monkeypatch.delenv("ALPACA_API_KEY_ID")
    monkeypatch.setattr(alpaca, "credentials", lambda: None)
    assert alpaca.top_up() == {"skipped": "no key"}


def test_float_uses_the_price_of_the_measurement_day_and_newest_period_wins():
    from datetime import date
    from pitstore import reference as R
    _write_facts()
    d = pd.bdate_range("2022-06-01", "2023-06-30")
    raw = pd.DataFrame({"close": 20.0, "split": 0.0}, index=d)
    raw.loc[pd.Timestamp("2022-06-30"), "close"] = 40.0            # the day the float was measured
    raw.loc[pd.Timestamp("2023-03-01"), "split"] = 4.0             # 4-for-1 since
    s = R.snapshot("AAA", date(2023, 5, 2), 20.0, raw=raw)
    assert s["float_shares"] == pytest.approx(8_000_000 / 40.0 * 4.0)        # 800,000; today's price would say 400,000
    assert R.snapshot("AAA", date(2023, 5, 2), 10.0)["float_shares"] == 800_000.0   # no bars: today's price

    # an amended report filed later restates an OLD period: the newer period must stay
    p = config.root() / "fundamentals" / "AAA.parquet"
    df = pd.read_parquet(p)
    late = df[df["concept"] == "EntityPublicFloat"].iloc[[0]].copy()
    late["period_end"], late["value"], late["filed"] = pd.Timestamp("2021-06-30"), 1.0, pd.Timestamp("2023-04-01")
    store.write_parquet(pd.concat([df, late], ignore_index=True), p)
    R._FACTS.clear(); R._INSTANTS.clear()
    f = R._facts("AAA")
    assert R._latest_instant(f, ("EntityPublicFloat",), pd.Timestamp("2023-05-02")) == 8_000_000
    assert R._latest_instant(f, ("EntityPublicFloat",), pd.Timestamp("2023-05-02"), "AAA") == 8_000_000


def test_edgar_refresh_takes_the_stalest_companies_first(monkeypatch):
    import os
    from pitstore.sources import edgar
    _write_facts("OLD"); _write_facts("NEW")
    root = config.root() / "fundamentals"
    os.utime(root / "OLD.parquet", (1_000_000, 1_000_000))
    asked = {}
    monkeypatch.setattr(edgar, "fetch_companies",
                        lambda syms, **kw: asked.update(syms=list(syms), kw=kw) or {"companies": len(syms)})
    assert edgar.refresh_stalest(["NEW", "OLD", "NONE"], limit=2) == {"companies": 2}
    assert asked["syms"] == ["NONE", "OLD"] and asked["kw"] == {"skip_existing": False}     # missing file first
    assert edgar.refresh_stalest(["NEW"], limit=0) == {"companies": 0}


_FORM4 = """<SEC-DOCUMENT>junk
<XML>
<?xml version="1.0"?>
<ownershipDocument>
  <documentType>4</documentType>
  <issuer><issuerCik>0000001234</issuerCik><issuerName>Aaa Inc</issuerName>
    <issuerTradingSymbol>NYSE: aaa</issuerTradingSymbol></issuer>
  <reportingOwner><reportingOwnerId><rptOwnerCik>0000000077</rptOwnerCik><rptOwnerName>Doe Jane</rptOwnerName>
    </reportingOwnerId><reportingOwnerRelationship><isDirector>1</isDirector><isOfficer>true</isOfficer>
    <officerTitle>CFO</officerTitle></reportingOwnerRelationship></reportingOwner>
  <aff10b5One>0</aff10b5One>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-09</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode><equitySwapInvolved>0</equitySwapInvolved>
      </transactionCoding>
      <transactionAmounts><transactionShares><value>1000</value></transactionShares>
        <transactionPricePerShare><value>12.5</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
      <postTransactionAmounts><sharesOwnedFollowingTransaction><value>5000</value>
        </sharesOwnedFollowingTransaction></postTransactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
    </nonDerivativeTransaction>
    <nonDerivativeHolding><ownershipNature/></nonDerivativeHolding>
  </nonDerivativeTable>
</ownershipDocument>
</XML>"""


def test_daily_form4_feed_parses_stores_and_yields_to_the_quarterly_file(monkeypatch):
    from datetime import date
    from pitstore.sources import http, insiders as I, insiders_daily as D

    idx = ("Form Type   Company Name      CIK      Date Filed  File Name\n" + "-" * 60 + "\n"
           "4                AAA INC                         1234        20261210    edgar/data/1234/0000000077-26-000001.txt   \n"
           "4                DOE JANE                        77          20261210    edgar/data/77/0000000077-26-000001.txt     \n"
           "8-K              AAA INC                         1234        20261210    edgar/data/1234/0000001234-26-000009.txt   \n")
    assert D.parse_index(idx) == {"0000000077-26-000001": "edgar/data/77/0000000077-26-000001.txt"}
    js = [{"formType": "4", "fileName": "edgar/data/1234/0000000077-26-000001.txt"},
          {"formType": "144", "fileName": "edgar/data/1234/0000000099-26-000002.txt"}]
    assert D.parse_index_json(js) == {"0000000077-26-000001": "edgar/data/1234/0000000077-26-000001.txt"}

    df = D.to_frame(D.parse_form4(_FORM4, "0000000077-26-000001", "2026-12-10"))
    r = df.iloc[0]
    assert len(df) == 1 and r.symbol == "AAA" and r.code == "P" and r.acquired == "A" and r.value == 12500.0
    assert bool(r.is_director) and bool(r.is_officer) and r.title == "CFO" and r.line == 1
    assert r.available == pd.Timestamp("2026-12-11") and list(df.columns) == I.COLUMNS
    assert len(I.open_market_buys(df)) == 1                     # the usual screen works on daily rows
    assert D.parse_form4("no xml here", "x", "2026-12-10") == []

    class R:
        def __init__(self, text="", j=None): self.text, self.content, self._j = text, text.encode("utf-8"), j
        def json(self): return self._j

    def fake_get(url, **kw):
        if "index.20261210.json" in url:
            return R(j=js)
        if url.endswith(".json") or url.endswith(".idx"):
            return None                                           # no index that day
        return R(_FORM4)

    monkeypatch.setattr(http, "get", fake_get)
    monkeypatch.setattr(http, "sec_headers", lambda: {"User-Agent": "t"})
    out = D.fetch_daily(start=date(2026, 12, 9), end=date(2026, 12, 11), pause=0)
    assert out["days"] == 3 and out["filings"] == 1 and out["rows"] == 1
    assert D.fetch_daily(start=date(2026, 12, 9), end=date(2026, 12, 11), pause=0)["days"] == 0     # resumes
    got = api.insider_trades("AAA")
    assert len(got) == 1 and got["accession"].iloc[0] == "0000000077-26-000001"
    assert len(api.insider_trades("AAA", codes=("P",), columns=["symbol", "value"])) == 1

    # once the quarterly file reaches that day, the daily copy is no longer read
    q = df.copy(); q["line"] = 987654
    store.write_parquet(q, config.table_path("insiders", "2026"))
    got = api.insider_trades("AAA")
    assert len(got) == 1 and got["line"].iloc[0] == 987654


def test_insider_trades_date_filters_work_when_available_is_not_among_the_columns():
    from pitstore.sources import insiders_daily as D
    rows = D.parse_form4(_FORM4, "0000000077-26-000001", "2026-12-10") + \
        D.parse_form4(_FORM4, "0000000077-26-000002", "2026-11-02")
    store.write_parquet(D.to_frame(rows), config.table_path("insiders_daily", "2026"))
    got = api.insider_trades("AAA", start="2026-12-01", columns=["filed", "symbol"])
    assert list(got.columns) == ["filed", "symbol"] and len(got) == 1
    assert len(api.insider_trades("AAA", as_of="2026-11-15", columns=["filed"])) == 1


# ── Expected earnings calendar ────────────────────────────────────────────────────────────────────────────────
def test_earnings_calendar_keeps_first_and_last_sighting_and_reads_point_in_time():
    from datetime import date
    from pitstore.sources import earnings_calendar as C

    def payload(*rows):
        return {"data": {"rows": [{"symbol": s, "time": t} for s, t in rows]}}

    days = {"2026-12-16": payload(("JBL", "time-pre-market"), ("BRK.B", "time-after-hours"), ("", "x")),
            "2026-12-17": payload(("FDX", "time-not-supplied"))}
    get = lambda url: days.get(url.rsplit("=", 1)[1], {"data": {"rows": None}})
    out = C.fetch_calendar(days_ahead=4, today=date(2026, 12, 14), pause=0, get=get)
    assert out["rows"] == 3 and out["failed_days"] == 0
    got = api.expected_earnings(as_of="2026-12-14")
    assert list(got["symbol"]) == ["BRK-B", "FDX", "JBL"] and list(got["session"]) == ["amc", "unknown", "bmo"]
    assert len(api.expected_earnings(as_of="2026-12-11")) == 0                  # not known before the first fetch

    days["2026-12-17"] = payload()                                              # FDX moved: no longer listed
    days["2026-12-22"] = payload(("FDX", "time-after-hours"))
    C.fetch_calendar(days_ahead=8, today=date(2026, 12, 15), pause=0, get=get)
    C.fetch_calendar(days_ahead=8, today=date(2026, 12, 21), pause=0, get=get)
    df = store.read_parquet(C.path())
    old = df[(df["symbol"] == "FDX") & (df["date"] == pd.Timestamp("2026-12-17"))].iloc[0]
    assert old["first_seen"] == pd.Timestamp("2026-12-14") and old["last_seen"] == pd.Timestamp("2026-12-14")
    assert list(api.expected_earnings("FDX", as_of="2026-12-14")["date"]) == [pd.Timestamp("2026-12-17")]
    assert list(api.expected_earnings("FDX", as_of="2026-12-15")["date"]) == [pd.Timestamp("2026-12-17"),
                                                                              pd.Timestamp("2026-12-22")]
    assert list(api.expected_earnings("FDX", as_of="2026-12-21")["date"]) == [pd.Timestamp("2026-12-22")]
    assert len(api.expected_earnings("JBL", as_of="2026-12-17")) == 0           # its date has passed

    boom = lambda url: (_ for _ in ()).throw(RuntimeError("down"))
    assert C.fetch_calendar(days_ahead=2, today=date(2026, 12, 21), pause=0, get=boom) == {"rows": 0, "failed_days": 3}


