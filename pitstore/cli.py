"""Command line: ``python -m pitstore <command>``. Run ``--help`` for the list.

First build (after the close or on a weekend):
    python -m pitstore bootstrap          # free sources + index members, ETFs and your own list
Nightly:
    python -m pitstore nightly
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date

import pandas as pd

from . import api, config, derive, quality, store
from . import adjust as _adjust

log = logging.getLogger("datastore")


def _free(args) -> dict:
    from .sources import free_series as S

    out = {}
    for name, fn in (("cboe", S.fetch_cboe), ("fred", S.fetch_fred), ("french", S.fetch_french),
                     ("sp500", S.fetch_sp500)):
        try:
            res = fn()
            out[name] = res if isinstance(res, int) else len(res)
        except Exception as e:
            out[name] = f"FAILED: {e}"
            log.error("%s failed: %s", name, e)
    return out


def _derive(args) -> dict:
    m = derive.build_security_master()
    symbols = [s for s in m["symbol"] if derive.is_stock_like(s)] if len(m) else []
    wide = derive.load_wide(symbols)
    uni = derive.liquid_universe_history(wide)
    idx, cols = wide["close"].index, wide["close"].columns
    out = {"securities": len(m), "liquid_us_rows": len(uni)}
    if len(uni):
        b = derive.breadth(wide, derive.membership_mask("liquid_us", idx, cols), prefix="breadth")
        out["breadth_days"] = len(b)
    if "sp500" in api.universes():
        b = derive.breadth(wide, derive.membership_mask("sp500", idx, cols), prefix="breadth_sp500", min_names=250,
                           nominal_size=500)
        out["breadth_sp500_days"] = len(b)
    return out


def cmd_bootstrap(args):
    from .sources import seeds, yahoo

    print(json.dumps({"free": _free(args)}, default=str))
    syms = seeds.seed_symbols(args.symbols_file)
    if args.limit:
        syms = syms[: args.limit]
    todo = [s for s in syms if args.refetch or not config.bars_path(config.DAILY, "yahoo", s).exists()]
    print(f"yahoo: {len(todo)} of {len(syms)} symbols to fetch")
    written, failed = yahoo.fetch_daily_full(todo, force=args.force)
    (config.root() / "_manifest").mkdir(parents=True, exist_ok=True)
    (config.root() / "_manifest" / "yahoo_no_data.txt").write_text("\n".join(failed))
    print(json.dumps({"yahoo_written": written, "yahoo_no_data": len(failed), "derived": _derive(args)}, default=str))


def cmd_nightly(args):
    from .sources import free_series as S
    from .sources import yahoo

    out = {"free": _free(args), "tmp_swept": store.sweep_tmp()}
    missing = yahoo.missing_universe_symbols()
    if missing:
        written, failed = yahoo.fetch_daily_full(missing, force=args.force)
        out["new_symbols"] = {"asked": len(missing), "written": written}
    out["yahoo"] = yahoo.update_daily(force=args.force)
    if os.environ.get("SEC_USER_AGENT", "").strip():
        try:        # two newest quarterly files are re-read each night; cheap, and the SEC reissues them
            from .sources import insiders
            out["insiders"] = insiders.fetch_insiders()
        except Exception as e:
            out["insiders"] = f"FAILED: {e}"
        try:        # Form 4s filed since the SEC's last quarterly file, day by day
            from .sources import insiders_daily
            out["insiders_daily"] = insiders_daily.fetch_daily()
        except Exception as e:
            out["insiders_daily"] = f"FAILED: {e}"
        try:        # SEC filings: the stalest companies first, the whole universe every few nights
            from .sources import edgar
            liquid = api.universe("liquid_us") if "liquid_us" in api.universes() else []
            out["edgar"] = edgar.refresh_stalest(liquid, limit=args.edgar_limit)
        except Exception as e:
            out["edgar"] = f"FAILED: {e}"
    try:
        out["short_volume"] = S.fetch_finra_short_volume()
    except Exception as e:
        out["short_volume"] = f"FAILED: {e}"
    try:
        out["short_interest"] = S.fetch_finra_short_interest()
    except Exception as e:
        out["short_interest"] = f"FAILED: {e}"
    try:        # who is scheduled to report in the next weeks (one request per calendar day)
        from .sources import earnings_calendar
        out["earnings_calendar"] = earnings_calendar.fetch_calendar()
    except Exception as e:
        out["earnings_calendar"] = f"FAILED: {e}"
    try:
        from .sources import alpaca
        out["alpaca"] = alpaca.top_up()
    except Exception as e:
        out["alpaca"] = f"FAILED: {e}"
    if args.intraday:
        liquid = api.universe("liquid_us") if "liquid_us" in api.universes() else []
        for freq in args.intraday.split(","):
            out[f"intraday_{freq}"] = yahoo.update_intraday(liquid + ["SPY", "QQQ", "IWM"], freq, force=args.force,
                                                           topup=True)
    out["derived"] = _derive(args)
    print(json.dumps(out, default=str))


def cmd_fetch(args):
    from .sources import edgar, free_series as S, seeds, vendors, yahoo

    what = args.what
    syms = [s.upper() for s in args.symbols.split(",")] if args.symbols else None
    if what == "free":
        res = _free(args)
    elif what == "yahoo":
        res = yahoo.fetch_daily_full(syms or seeds.seed_symbols(), force=args.force)
    elif what == "intraday":
        res = yahoo.update_intraday(syms or api.universe("liquid_us"), args.freq, force=args.force)
    elif what == "short-volume":
        res = S.fetch_finra_short_volume(start=date.fromisoformat(args.start) if args.start else None)
    elif what == "alpaca":
        from .sources import alpaca
        res = alpaca.fetch_intraday(syms or (api.universe("liquid_us") + ["SPY", "QQQ", "IWM"]), args.freq,
                                    start=args.start or None,
                                    progress=lambda i, n, o: print(f"  {i}/{n}  {o}", flush=True))
    elif what == "insiders-daily":
        from .sources import insiders_daily
        res = insiders_daily.fetch_daily(start=date.fromisoformat(args.start) if args.start else None,
                                         progress=lambda d, o: print(f"  {d}  {o}", flush=True))
    elif what == "short-interest":
        res = S.fetch_finra_short_interest(start=date.fromisoformat(args.start) if args.start else None)
    elif what == "edgar":
        res = edgar.fetch_companies(syms or api.universe("liquid_us"), facts=not args.no_facts)
    elif what == "tiingo-list":
        res = len(vendors.fetch_tiingo_ticker_list())
    elif what == "tiingo":
        res = vendors.fetch_tiingo(syms or list(vendors.delisted_candidates()["symbol"].unique())[: args.limit or 400])
    elif what == "macro-events":
        from .sources import macro_events
        res = macro_events.fetch_macro_events()
    elif what == "insiders":
        from .sources import insiders
        res = insiders.fetch_insiders(start=(args.start or "2006q1").lower().replace("-", ""))
    elif what == "earnings-calendar":
        from .sources import earnings_calendar
        res = earnings_calendar.fetch_calendar()
    else:
        raise SystemExit(f"unknown fetch target {what}")
    print(json.dumps(res, default=str))


def cmd_import(args):
    from .sources import vendors

    print(json.dumps(vendors.import_long_csv(args.path, args.source, actions_path=args.actions)))


def cmd_derive(args):
    print(json.dumps(_derive(args), default=str))


def cmd_status(args):
    r = config.root()
    print(f"store: {r}   data version: {store.data_version()}")
    for freq_dir in sorted((r / "bars").glob("*")) if (r / "bars").exists() else []:
        for src in sorted(freq_dir.glob("*")):
            files = list(src.glob("*.parquet"))
            size = sum(f.stat().st_size for f in files) / 1e6
            print(f"  bars/{freq_dir.name}/{src.name:<13} {len(files):>6} symbols  {size:>9.1f} MB")
    m = api.securities()
    if len(m):
        print(f"  securities: {len(m)} ({int((m['status'] == 'delisted').sum())} no longer trading), "
              f"bars {m['first_date'].min().date()} to {m['last_date'].max().date()}")
        by_decade = (m["first_date"].dt.year // 10 * 10).value_counts().sort_index()
        print("  symbols by first-bar decade: " + ", ".join(f"{k}s {v}" for k, v in by_decade.items()))
    for name in api.universes():
        u = api.universe_history(name)
        col = "start" if "start" in u.columns else "date"
        newest = u[[c for c in ("start", "end", "date") if c in u.columns]].max().max()
        print(f"  universe {name:<14} {u['symbol'].nunique():>6} names, from {u[col].min().date()}, "
              f"last change {newest.date()}")
    names = api.series_names()
    print(f"  series: {len(names)} ({', '.join(names[:12])}{' ...' if len(names) > 12 else ''})")
    for label, path in (("earnings dates", config.table_path("earnings", "dates")),):
        df = store.read_parquet(path)
        if df is not None:
            print(f"  {label}: {len(df)} rows, {df['symbol'].nunique()} symbols, from {df['date'].min().date()}")
    fd = r / "fundamentals"
    if fd.exists():
        print(f"  fundamentals: {len(list(fd.glob('*.parquet')))} companies")
    ins = r / "insiders"
    if ins.exists():
        years = sorted(p.stem for p in ins.glob("*.parquet"))
        if years:
            print(f"  insider transactions: filing years {years[0]} to {years[-1]}")
    sv = r / "short_volume"
    if sv.exists():
        print(f"  short volume years: {', '.join(p.stem for p in sorted(sv.glob('*.parquet')))}")
    si = r / "short_interest"
    if si.exists():
        print(f"  short interest years: {', '.join(p.stem for p in sorted(si.glob('*.parquet')))}")


def cmd_validate(args):
    issues = []
    syms = [s.upper() for s in args.symbols.split(",")] if args.symbols else store.list_symbols(config.DAILY)
    for sym in syms:
        for src in store.sources_for(sym):
            for i in quality.check_daily(store.read_daily(src, sym), sym):
                issues.append({**i, "source": src})
    first_bar = {}
    for sym in syms:
        src = next(iter(store.sources_for(sym)), None)
        d = store.read_daily(src, sym) if src else None
        if d is not None and len(d):
            first_bar[sym] = d["date"].min()
    try:
        from . import api
        e = api.earnings_dates(None)
        first_filing = e.groupby("symbol")["date"].min().to_dict() if len(e) else {}
    except Exception:
        first_filing = {}
    issues.extend({**i, "source": "yahoo+edgar"} for i in quality.history_vs_filings(first_bar, first_filing))
    df = pd.DataFrame(issues)
    out = config.root() / "_manifest" / "quality_issues.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"checked {len(syms)} symbols; {len(df)} issues -> {out}")
    if len(df):
        print(df.groupby(["severity", "check"]).size().to_string())


def cmd_reconcile(args):
    rows = []
    for sym in store.list_symbols(config.DAILY, args.a):
        a, b = store.read_daily(args.a, sym), store.read_daily(args.b, sym)
        if b is None:
            continue
        va = _adjust.adjust(a, config.SOURCE_BASIS[args.a], "split")
        vb = _adjust.adjust(b, config.SOURCE_BASIS[args.b], "split")
        rows.append({"symbol": sym, **quality.reconcile(va, vb)})
    df = pd.DataFrame(rows)
    out = config.root() / "_manifest" / f"reconcile_{args.a}_vs_{args.b}.csv"
    df.to_csv(out, index=False)
    bad = df[df["mismatch_pct"].fillna(0) > 0.01] if len(df) else df
    print(f"{len(df)} symbols in both; {len(bad)} disagree on more than 1% of days -> {out}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--log" in argv:                      # scheduled runs use pythonw.exe (no console): write to a file instead
        i = argv.index("--log")
        path = argv[i + 1]
        del argv[i:i + 2]
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        sys.stdout = sys.stderr = open(path, "a", encoding="utf-8", buffering=1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(prog="python -m pitstore", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        sp.add_argument("--force", action="store_true", help="allow a bulk Yahoo pull during market hours")
        return sp

    b = add("bootstrap", cmd_bootstrap, "first build: free series, universes, full Yahoo history, derived data")
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--refetch", action="store_true", help="refetch symbols already stored")
    b.add_argument("--symbols-file", default="", help="text file of extra tickers to load, one per line")
    n = add("nightly", cmd_nightly, "top up everything")
    n.add_argument("--edgar-limit", type=int, default=700, help="SEC companies refreshed per night (0 = none)")
    n.add_argument("--intraday", default="", help="comma list of intraday bar sizes to accrue, e.g. 5m,1h")
    f = add("fetch", cmd_fetch, "one source: free | yahoo | intraday | alpaca | short-volume | short-interest | edgar | insiders | insiders-daily | tiingo-list | tiingo | "
                                "macro-events | earnings-calendar")
    f.add_argument("what")
    f.add_argument("--symbols", default="")
    f.add_argument("--freq", default="5m")
    f.add_argument("--start", default="")
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--no-facts", action="store_true")
    i = add("import-csv", cmd_import, "load a vendor's long CSV (Sharadar SEP, Norgate export, ...)")
    i.add_argument("path")
    i.add_argument("--source", default="vendor")
    i.add_argument("--actions", default=None)
    add("derive", cmd_derive, "rebuild security master, liquid universe history and breadth series")
    add("status", cmd_status, "what is in the store")
    v = add("validate", cmd_validate, "run the quality checks on every file")
    v.add_argument("--symbols", default="")
    r = add("reconcile", cmd_reconcile, "compare two sources' closes")
    r.add_argument("a")
    r.add_argument("b")
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
