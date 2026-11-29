"""What the REAL option market says each day, from Alpaca's free option bars (Jan 2024 on).

Two tables, both built only from data known at each day's close (no look-ahead), cached in data/real_options/:

  surface.csv.gz   one row per (symbol, date): how dear options are that day
      iv30        implied volatility of the at-the-money options about 35 days out (average of call and put):
                  the yearly move the option market is charging for
      iv_rv       iv30 / the stock's own 20-day realised volatility: above 1 = options priced for bigger moves
                  than the stock has been making ("dear"), below 1 = "cheap"
      iv_rank     where iv30 sits in its own last year (0 = lowest, 1 = highest; needs 60 days of history)
      iv_chg5     5-day change in iv30
      skew        implied vol of the 5% out-of-the-money put minus that of the 5% out-of-the-money call:
                  how much more people pay for crash insurance than for upside
      pc_volume   log(put contracts traded / call contracts traded) across the strikes we follow
      atm_range   the at-the-money call's (high - low) / average price that day: a rough stand-in for how wide
                  the bid-ask spread is (Alpaca's free plan has no historical quotes)
      call_cost   price of the 2% out-of-the-money call as a share of the stock price (the "rent")

  outcomes.csv.gz  one row per (symbol, signal date, choice): what buying that real option the next morning
      would have made, traded exactly like v9 (enter at the next day's average price + 3% slippage, sell at
      -50% or after 15 trading days at that day's average price - 3%). Choices: call_itm5 (5% in the money),
      call_atm, call_otm2 (v9's choice), put_atm, put_otm2. `exit_date` is when the result was known:
      a model may only learn from rows with exit_date on or before the day it is trained (leak check).

Downloaded bars and contract lists are kept in data/option_surface/ (a superset of data/real_options/).

Run (GitHub workflow, needs ALPACA keys):  python -m agent.option_surface [--start 2024-01-01]
Free data, no AI calls. Reruns only download what is new.
"""
from __future__ import annotations

import argparse
import gzip
import io
import math
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import ROOT
from .real_options import BAR_CACHE, OptionBook

# Own folder, so this never rewrites the rescoring cache in data/real_options/ (it starts from a copy of it)
DIR = ROOT / "data" / "option_surface"
SURFACE = DIR / "surface.csv.gz"
OUTCOMES = DIR / "outcomes.csv.gz"
FACTORS = DIR / "factors.csv.gz"
WINDOW = SimpleNamespace(min_dte=20, max_dte=60)         # expiries we list each week
TARGET_DTE = 35
# (kind, strike / spot): the contracts we follow every day
TARGETS = (("call", 0.95), ("call", 1.00), ("call", 1.02), ("call", 1.05),
           ("put", 0.95), ("put", 0.98), ("put", 1.00))
CHOICES = {"call_itm5": ("call", 0.95), "call_atm": ("call", 1.00), "call_otm2": ("call", 1.02),
           "put_atm": ("put", 1.00), "put_otm2": ("put", 0.98)}
SURFACE_COLS = ["iv30", "iv_rv", "iv_rank", "iv_chg5", "skew", "pc_volume", "atm_range", "call_cost"]
HOLD, STOP, SLIP, MIN_VOL = 15, 0.5, 0.03, 5


def implied_vol(price: float, spot: float, strike: float, dte: int, kind: str, rate: float = 0.04) -> float:
    from scipy.optimize import brentq

    from .pricing import bs_price
    if not (price > 0 and spot > 0 and strike > 0 and dte > 0):
        return np.nan
    t = dte / 365.0
    intrinsic = max(spot - strike, 0.0) if kind == "call" else max(strike - spot, 0.0)
    if price <= intrinsic * 1.0005:
        return np.nan
    g = lambda v: bs_price(spot, strike, t, rate, v, kind) - price  # noqa: E731
    try:
        lo, hi = g(0.01), g(4.0)
        return float(brentq(g, 0.01, 4.0, xtol=1e-4)) if lo * hi < 0 else np.nan
    except Exception:
        return np.nan


def _read_gz_csv(path: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, **kw) if path.exists() else pd.DataFrame()


def _write_gz_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        fh = io.TextIOWrapper(gz, newline="")
        df.to_csv(fh, index=False)
        fh.flush()
        fh.detach()


def save_factors(factors: dict[str, pd.Series]) -> None:
    rows = [pd.DataFrame({"symbol": s, "date": f.index.strftime("%Y-%m-%d"), "factor": f.values.round(6)})
            for s, f in factors.items() if len(f)]
    if rows:
        _write_gz_csv(pd.concat(rows), FACTORS)


def load_factors() -> dict[str, pd.Series]:
    df = _read_gz_csv(FACTORS, parse_dates=["date"])
    return {s: g.set_index("date")["factor"].sort_index() for s, g in df.groupby("symbol")} if len(df) else {}


def open_book(factors: dict, client=None, bt=None, start: str = "2024-01-01") -> OptionBook:
    """An OptionBook on data/option_surface/, seeded with everything already in data/real_options/."""
    book = OptionBook(factors, client=client, cache_dir=DIR, bt=bt, start=start)
    if BAR_CACHE.exists() and BAR_CACHE != DIR:
        base = OptionBook(factors, client=None, cache_dir=BAR_CACHE, bt=bt, start=start)
        for occ, b in base.bars.items():
            book.bars.setdefault(occ, {}).update({d: v for d, v in b.items() if d not in book.bars.get(occ, {})})
        for k, v in base.fetched.items():
            if k.endswith("|from"):
                book.fetched[k] = min(book.fetched.get(k, "9999"), v)
            else:
                book.fetched[k] = max(book.fetched.get(k, ""), v)
        for k, v in base.contract_cache.items():
            book.contract_cache.setdefault(k, v)
    return book


# ---------------------------------------------------------------- collect
def _pick(listed: list[dict], day: pd.Timestamp, k_raw: float, n: int = 2) -> list[dict]:
    """The n strikes nearest k_raw on the expiry nearest TARGET_DTE days out (inside the listing window)."""
    lo, hi = day + timedelta(days=WINDOW.min_dte), day + timedelta(days=WINDOW.max_dte)
    ok = [c for c in listed if lo.strftime("%Y-%m-%d") <= c["expiry"] <= hi.strftime("%Y-%m-%d")]
    if not ok:
        return []
    target = day + timedelta(days=TARGET_DTE)
    exp = min({c["expiry"] for c in ok}, key=lambda e: (abs((pd.Timestamp(e) - target).days), e))
    return sorted((c for c in ok if c["expiry"] == exp), key=lambda c: abs(c["strike"] - k_raw))[:n]


def collect(book: OptionBook, prices: dict[str, pd.DataFrame], start: str, symbols) -> None:
    """Download (into the shared bar cache) the contracts in TARGETS for every trading day since `start`,
    plus 30 days of bars after each day so the outcomes can be followed."""
    for sym in symbols:
        df = prices[sym]
        days = df.index[df.index >= pd.Timestamp(start)]
        weeks = pd.Series(days, index=days).groupby(days.to_period("W")).apply(list)
        for wk_days in weeks:
            want: dict[str, None] = {}
            for day in wk_days:
                f = book.factor(sym, day)
                for col in ("close", "open"):
                    spot = float(df.loc[day, col]) * f
                    for kind, m in TARGETS:
                        listed = book._listed(sym, kind, wk_days[0], WINDOW, float(df.loc[wk_days[0], "close"]) * f)
                        for c in _pick(listed, day, spot * m):
                            want[c["symbol"]] = None
            if want:
                book._ensure_bars(list(want), wk_days[0], wk_days[-1] + timedelta(days=32))
        print(f"{sym}: {len(weeks)} weeks, {book.client.calls if book.client else 0} API calls so far", flush=True)
        book.save()


# ---------------------------------------------------------------- build tables
def _bar(book: OptionBook, occ: str, day: pd.Timestamp) -> dict | None:
    return book.bars.get(occ, {}).get(day.strftime("%Y-%m-%d"))


def build_surface(book: OptionBook, prices: dict[str, pd.DataFrame], start: str, symbols) -> pd.DataFrame:
    rows = []
    for sym in symbols:
        df = prices[sym]
        days = df.index[df.index >= pd.Timestamp(start)]
        wk0 = {}
        for day in days:
            wk0.setdefault(day.to_period("W"), day)
        for day in days:
            f = book.factor(sym, day)
            spot = float(df.loc[day, "close"]) * f
            w0 = wk0[day.to_period("W")]
            r = {"symbol": sym, "date": day.strftime("%Y-%m-%d")}
            vols = {"call": 0.0, "put": 0.0}
            for kind, m in TARGETS:
                listed = book._listed(sym, kind, w0, WINDOW, float(df.loc[w0, "close"]) * f)
                iv, used = np.nan, None
                for c in _pick(listed, day, spot * m):
                    b = _bar(book, c["symbol"], day)
                    if b and b.get("c", 0) > 0 and b.get("v", 0) >= 1:
                        if used is None:
                            dte = (pd.Timestamp(c["expiry"]) - day).days
                            iv = implied_vol(b["c"], spot, c["strike"], dte, kind)
                            used = (c, b)
                        vols[kind] += b.get("v", 0)
                r[f"iv_{kind}_{m:.2f}"] = iv
                if (kind, m) == ("call", 1.00) and used:
                    b = used[1]
                    r["atm_range"] = (b["h"] - b["l"]) / b["vw"] if b.get("vw", 0) > 0 and "h" in b else np.nan
                if (kind, m) == ("call", 1.02) and used:
                    r["call_cost"] = used[1]["c"] / spot
            r["pc_volume"] = math.log((vols["put"] + 1) / (vols["call"] + 1))
            rows.append(r)
    s = pd.DataFrame(rows)
    if s.empty:
        return s
    out = []
    for sym, g in s.groupby("symbol"):
        g = g.sort_values("date").copy()
        atm = g[["iv_call_1.00", "iv_put_1.00"]].mean(axis=1)
        g["iv30"] = atm.ffill(limit=3)
        g["skew"] = (g["iv_put_0.95"] - g["iv_call_1.05"]).ffill(limit=3)
        g["iv_chg5"] = g["iv30"] / g["iv30"].shift(5) - 1
        g["iv_rank"] = g["iv30"].rolling(252, min_periods=60).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
        c = prices[sym]["close"]
        rv = (np.log(c).diff().rolling(20).std() * np.sqrt(252)).reindex(pd.to_datetime(g["date"])).values
        g["iv_rv"] = g["iv30"] / rv
        out.append(g)
    s = pd.concat(out)
    keep = ["symbol", "date"] + SURFACE_COLS + [c for c in s.columns if c.startswith("iv_call_") or c.startswith("iv_put_")]
    return s[keep].round(5)


def build_outcomes(book: OptionBook, prices: dict[str, pd.DataFrame], start: str, symbols) -> pd.DataFrame:
    """For every signal date d: buy each CHOICE at d+1's average price, follow it like v9 does."""
    rows = []
    for sym in symbols:
        df = prices[sym]
        idx = df.index
        days = idx[idx >= pd.Timestamp(start)]
        wk0 = {}
        for day in days:
            wk0.setdefault(day.to_period("W"), day)
        for j, d in enumerate(idx):
            if d < pd.Timestamp(start) or j + 1 >= len(idx):
                continue
            e = idx[j + 1]
            w0 = wk0.get(e.to_period("W"))
            if w0 is None:
                continue
            f = book.factor(sym, e)
            spot = float(df.loc[e, "open"]) * f
            for name, (kind, m) in CHOICES.items():
                listed = book._listed(sym, kind, w0, WINDOW, float(df.loc[w0, "close"]) * f)
                entry = None
                for c in _pick(listed, e, spot * m, n=3):
                    b = _bar(book, c["symbol"], e)
                    if b and b.get("vw", 0) > 0 and b.get("v", 0) >= MIN_VOL:
                        entry = (c, b["vw"])
                        break
                if entry is None:
                    continue
                c, px = entry
                paid = px * (1 + SLIP)
                expiry = pd.Timestamp(c["expiry"])
                exit_px, exit_day, why = None, None, ""
                last_seen = None
                for k in range(1, len(idx) - (j + 1)):
                    day = idx[j + 1 + k]
                    b = _bar(book, c["symbol"], day)
                    if b and b.get("vw", 0) > 0:
                        last_seen = (day, b["vw"])
                        if b["vw"] <= paid * (1 - STOP):
                            exit_px, exit_day, why = b["vw"], day, "stop"
                            break
                    if k >= HOLD or (expiry - day).days <= 2:
                        if b and b.get("vw", 0) > 0:
                            exit_px, exit_day, why = b["vw"], day, "time"
                        elif last_seen and (day - last_seen[0]).days <= 7:
                            exit_px, exit_day, why = last_seen[1], day, "time (last price)"
                        break
                if exit_px is None:
                    continue           # not finished yet, or no prices to follow it: no label
                rows.append({"symbol": sym, "date": d.strftime("%Y-%m-%d"), "choice": name, "occ": c["symbol"],
                             "entry_date": e.strftime("%Y-%m-%d"), "exit_date": exit_day.strftime("%Y-%m-%d"),
                             "entry": round(px, 4), "cost_pct": round(px / spot, 5),
                             "ret": round(exit_px * (1 - SLIP) / paid - 1, 5), "exit": why})
    return pd.DataFrame(rows)


def load_surface() -> pd.DataFrame:
    s = _read_gz_csv(SURFACE, parse_dates=["date"])
    return s


def load_outcomes() -> pd.DataFrame:
    return _read_gz_csv(OUTCOMES, parse_dates=["date", "entry_date", "exit_date"])


def main(argv: list[str] | None = None) -> None:
    from .config import BACKTEST, WATCHLIST
    from .data import load_prices
    from .real_options import AlpacaOptions, raw_factors
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-02")
    ap.add_argument("--years", type=float, default=3.2)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)
    prices = load_prices(WATCHLIST, years=args.years)
    factors = raw_factors(WATCHLIST, prices) or load_factors()
    if factors:
        save_factors(factors)
    client = AlpacaOptions() if (os.environ.get("ALPACA_API_KEY") and not args.no_download) else None
    book = open_book(factors, client=client, bt=BACKTEST, start=args.start)
    if client is not None:
        collect(book, prices, args.start, WATCHLIST)
        book.save()
    book.client = None
    surf = build_surface(book, prices, args.start, WATCHLIST)
    _write_gz_csv(surf, SURFACE)
    out = build_outcomes(book, prices, args.start, WATCHLIST)
    _write_gz_csv(out, OUTCOMES)
    print(f"surface rows {len(surf)}, outcome rows {len(out)}")
    if len(surf):
        print(surf.groupby("symbol")[SURFACE_COLS].median().round(3).to_string())
    if len(out):
        print(out.groupby("choice")["ret"].agg(["size", "mean", "median"]).round(3).to_string())


if __name__ == "__main__":
    main()
