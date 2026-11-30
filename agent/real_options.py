"""Rescore a model on REAL historical option prices instead of the Black-Scholes estimate.

The normal backtest guesses every option price with Black-Scholes (implied vol = 20-day realised vol x
BACKTEST.iv_multiplier). Alpaca's free market data has real daily bars for listed option contracts, including
expired ones, from early 2024. This module:

  1. OptionBook: for each trade the backtest wants to open, finds the real listed contract the live agent would
     have bought (expiry nearest target_dte inside [min_dte, max_dte], strike nearest the target), and prices
     the trade from that contract's real daily bars: entries and exits at the day's volume-weighted average
     price ("vw", the typical price traded that day), marks at the real open/close. The backtest's slippage is
     still charged on top, so only the PRICE LEVEL changes. Days with no real trade in the contract fall back to
     the model price scaled by (real entry / model entry) for that trade.
  2. main(): runs the champion twice on the same data (model prices, real prices), records every real price next
     to the model's price for the same contract on the same day, and writes scores/real_options/:
        summary.json      headline numbers (profit both ways, by period, Box 2 stretch, average price error)
        trades_<key>.csv  each real-priced trade with real vs model entry/exit prices and P&L both ways
        pairs.csv         every real price next to the model price (the calibration data)
        entries_<key>.csv every entry looked up: which real contract was found (or none)
     Downloaded prices are kept in data/real_options/ (bars.csv.gz = every option bar, contracts.json.gz = the
     listed contracts, fetched.json.gz = what was already asked for). They are committed, so reruns only
     download what is new.
  3. calibrate(): the iv_multiplier that best matches real prices, and a rerun with it. It is only SUGGESTED:
     changing BACKTEST moves every score, so applying it is Kirsten's call.

Prices are in split/dividend-adjusted units like the rest of the backtest: real strike = adjusted strike x f and
real price = raw price / f, where f = raw close / adjusted close that day (10 for NVDA before its 10:1 split).

Run:  python -m agent.real_options [--models c208_slightly_otm_calls_for_hig] [--years 3]
Needs ALPACA_API_KEY / ALPACA_SECRET_KEY. Free data, no AI calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, SCORE_DIR

OUT_DIR = SCORE_DIR / "real_options"
BAR_CACHE = ROOT / "data" / "real_options"   # downloaded bars + contract lists, gzipped and committed, so any
                                             # later version can be rescored without downloading them again
DATA = "https://data.alpaca.markets/v1beta1/options/bars"
TRADING = "https://paper-api.alpaca.markets/v2/options/contracts"
BOX2 = ("2025-06-01", "2026-03-31")      # the weak stretch Kirsten asked about
BAR_FIELDS = ("o", "h", "l", "c", "v", "vw", "n")
VARIANTS = {   # "<model key>@<variant>" on the command line: strategy overrides, as in regimes/version_pack
    "risk5": ("at 5% per trade, no brakes", {"risk_per_trade_pct": 0.05}),
    "risk3": ("at 3% per trade, no brakes", {"risk_per_trade_pct": 0.03}),
}


def _session():
    import requests

    s = requests.Session()
    s.headers.update({"APCA-API-KEY-ID": os.environ.get("ALPACA_API_KEY", ""),
                      "APCA-API-SECRET-KEY": os.environ.get("ALPACA_SECRET_KEY", "")})
    return s


class AlpacaOptions:
    """Tiny client for the two free endpoints we need (contracts list incl. expired, daily bars)."""

    def __init__(self, pause: float = 0.32):
        self.s = _session()
        self.pause = pause          # free plan: 200 requests/minute
        self.calls = 0

    def _get(self, url: str, params: dict) -> dict:
        # several runs share one key (200 requests a minute in all), so a busy minute is waited out patiently:
        # giving up here would quietly price those trades from the estimate instead
        for attempt in range(10):
            time.sleep(self.pause)
            self.calls += 1
            r = self.s.get(url, params=params, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                self.throttled = getattr(self, "throttled", 0) + 1
                time.sleep(min(15 * (attempt + 1), 90))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            return r.json()
        r.raise_for_status()
        return {}

    def contracts(self, underlying: str, kind: str, exp_lo: str, exp_hi: str, k_lo: float, k_hi: float) -> list[dict]:
        out = []
        for status in ("inactive", "active"):
            token = None
            while True:
                p = {"underlying_symbols": underlying, "type": kind, "status": status,
                     "expiration_date_gte": exp_lo, "expiration_date_lte": exp_hi,
                     "strike_price_gte": f"{k_lo:.2f}", "strike_price_lte": f"{k_hi:.2f}", "limit": 10000}
                if token:
                    p["page_token"] = token
                body = self._get(TRADING, p)
                out += [{"symbol": c["symbol"], "expiry": c["expiration_date"], "strike": float(c["strike_price"])}
                        for c in body.get("option_contracts") or []
                        if c.get("root_symbol", underlying) == underlying]   # skip adjusted roots like NVDA1
                token = body.get("next_page_token")
                if not token:
                    break
        return out

    def bars(self, symbols: list[str], start: str, end: str) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for i in range(0, len(symbols), 100):
            token = None
            while True:
                p = {"symbols": ",".join(symbols[i:i + 100]), "timeframe": "1Day", "start": start, "end": end,
                     "limit": 10000}
                if token:
                    p["page_token"] = token
                body = self._get(DATA, p)
                for sym, rows in (body.get("bars") or {}).items():
                    out.setdefault(sym, []).extend(rows)
                token = body.get("next_page_token")
                if not token:
                    break
        return out


class OfflineOptions:
    """Research (branch cache-real, Kirsten 2026-11-29: "We should be using our existing data that we have
    downloaded"): answers the book's contract and bar lookups from option data already saved, never the network.
    data/wide_options/ (branch wide-option-data): calls and puts, a strike ladder, 2 monthly expiries, Jan 2024+.
    Only contracts with saved bars are listed, so the book picks the nearest expiry we actually have."""

    def __init__(self, root: Path | None = None):
        import gzip

        from .config import ROOT
        root = root or ROOT / "data" / "wide_options"
        self.bars_by: dict[str, list[dict]] = {}
        self.listed: dict[str, list[dict]] = {}
        self.calls = 0
        for bp in sorted(root.glob("bars_*.csv.gz")):
            with gzip.open(bp, "rt", newline="") as fh:
                for r in csv.DictReader(fh):
                    b = {k: float(r[k]) for k in BAR_FIELDS if r.get(k)}
                    b["t"] = r["date"]
                    self.bars_by.setdefault(r["occ"], []).append(b)
        for cp in sorted(root.glob("contracts_*.json.gz")):
            sym = cp.name[len("contracts_"):-len(".json.gz")]
            seen = set()
            for c in json.loads(gzip.decompress(cp.read_bytes())).get("contracts", []):
                if c["symbol"] in self.bars_by and c["symbol"] not in seen:
                    seen.add(c["symbol"])
                    self.listed.setdefault(f"{sym}|{c['kind']}", []).append(
                        {"symbol": c["symbol"], "expiry": c["expiry"], "strike": float(c["strike"])})
        # 2015-2023 from Databento (private copy, decrypted by the workflow): no VWAP, so the close stands in
        self.factors: dict = {}
        db_root = ROOT / "data" / "databento_options"
        for bp in sorted(db_root.glob("bars_*.csv.gz")):
            sym = bp.name[len("bars_"):-len(".csv.gz")]
            with gzip.open(bp, "rt", newline="") as fh:
                for r in csv.DictReader(fh):
                    b = {k: float(r[k]) for k in ("o", "h", "l", "c", "v") if r.get(k)}
                    b["vw"] = b.get("c", 0.0)
                    b["t"] = r["date"]
                    self.bars_by.setdefault(r["occ"], []).append(b)
            cp = db_root / f"contracts_{sym}.json.gz"
            if cp.exists():
                seen = set()
                for cs in json.loads(gzip.decompress(cp.read_bytes())).values():
                    for c in cs:
                        if c["occ"] in self.bars_by and c["occ"] not in seen:
                            seen.add(c["occ"])
                            self.listed.setdefault(f"{sym}|{c['kind']}", []).append(
                                {"symbol": c["occ"], "expiry": c["expiry"], "strike": float(c["strike"])})
        fp = db_root / "factors.csv.gz"
        if fp.exists():      # raw close / adjusted close per day before 2024 (written by the workflow from yfinance)
            import pandas as pd
            df = pd.read_csv(fp, index_col="date", parse_dates=True)
            self.factors = {c: df[c].dropna() for c in df.columns}
        print(f"offline option data: {len(self.bars_by)} contracts with bars, "
              f"{sum(len(v) for v in self.listed.values())} listed", flush=True)

    def contracts(self, underlying, kind, exp_lo, exp_hi, k_lo, k_hi):
        self.calls += 1
        return [c for c in self.listed.get(f"{underlying}|{kind}", [])
                if exp_lo <= c["expiry"] <= exp_hi and k_lo <= c["strike"] <= k_hi]

    def bars(self, symbols, start, end):
        self.calls += 1
        return {o: [b for b in self.bars_by.get(o, []) if start <= b["t"] <= end] for o in symbols}


def _bar_date(t: str) -> str:
    """Alpaca daily bars are stamped at New York midnight in UTC (04:00Z or 05:00Z): the date part is the day."""
    return t[:10]


class OptionBook:
    """Real option prices for the backtest. Pass to run_backtest(book=...)."""

    MIN_VOLUME = 5      # contracts traded that day before its average price is trusted for an entry

    def __init__(self, factors: dict[str, pd.Series], client=None, cache_dir: Path = BAR_CACHE,
                 bt=None, start: str = "2024-01-01"):
        from .config import BACKTEST

        self.factors = factors        # symbol -> raw close / adjusted close, by date
        self.client = client
        self.dir = cache_dir
        self.bt = bt or BACKTEST
        self.start = pd.Timestamp(start)
        self.bars: dict[str, dict[str, dict]] = {}       # occ -> date -> bar
        self.fetched: dict[str, str] = {}                 # occ -> last date downloaded through
        self.contract_cache: dict[str, list[dict]] = {}
        self.pairs: list[dict] = []                       # real vs model, every real price used
        self.entries: list[dict] = []                     # every entry looked up, and what was found
        self.errors: list[str] = []
        self.refused_from: str | None = None              # the free plan refuses recent data: don't keep asking
        # lookups this book could not make because it has no client (the sandboxed challenger evaluation has no
        # keys): the parent process downloads them with fill_wanted() and evaluates again (Kirsten, 2026-11-29:
        # "No model will be promoted on estimated prices ever")
        self.wanted: list[dict] = []
        self._miss = False
        self._want_occ: set[str] = set()
        self.stats = {"entries_real": 0, "entries_model": 0, "marks_real": 0, "marks_fallback": 0,
                      "no_contract": 0, "no_entry_bar": 0}
        self._load()

    # ------------------------------------------------------------ cache
    def _load(self) -> None:
        import gzip

        p = self.dir / "bars.csv.gz"
        if p.exists():
            with gzip.open(p, "rt", newline="") as fh:
                for r in csv.DictReader(fh):
                    self.bars.setdefault(r["occ"], {})[r["date"]] = {k: float(r[k]) for k in BAR_FIELDS if r.get(k)}
        p = self.dir / "fetched.json.gz"
        if p.exists():
            self.fetched = json.loads(gzip.decompress(p.read_bytes()))
        p = self.dir / "contracts.json.gz"
        if p.exists():
            self.contract_cache = json.loads(gzip.decompress(p.read_bytes()))

    def save(self) -> None:
        import gzip

        self.dir.mkdir(parents=True, exist_ok=True)
        # mtime=0 so an unchanged cache gives identical bytes (no pointless commits)
        with open(self.dir / "bars.csv.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            import io
            fh = io.TextIOWrapper(gz, newline="")
            w = csv.writer(fh)
            w.writerow(("occ", "date") + BAR_FIELDS)
            for occ in sorted(self.bars):
                for d in sorted(self.bars[occ]):
                    b = self.bars[occ][d]
                    w.writerow([occ, d] + [b.get(k, "") for k in BAR_FIELDS])
            fh.flush()
            fh.detach()
        for name, obj in (("fetched.json.gz", self.fetched), ("contracts.json.gz", self.contract_cache)):
            (self.dir / name).write_bytes(gzip.compress(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode(),
                                                        mtime=0))

    # ------------------------------------------------------------ helpers
    def factor(self, symbol: str, day: pd.Timestamp) -> float:
        f = self.factors.get(symbol)
        if f is None or not len(f):
            return 1.0
        s = f.loc[:day]
        v = float(s.iloc[-1]) if len(s) else float(f.iloc[0])
        return v if np.isfinite(v) and v > 0 else 1.0

    def _listed(self, symbol: str, kind: str, day: pd.Timestamp, sp, k_raw: float) -> list[dict]:
        """Listed contracts for this underlying/type with expiry in [day+min_dte, day+max_dte], strikes near k_raw.
        Cached per (symbol, kind, month of expiry window, strike band) so neighbouring days reuse one call."""
        lo, hi = day + timedelta(days=sp.min_dte), day + timedelta(days=sp.max_dte)
        band = 10 ** math.floor(math.log10(max(k_raw, 1.0)))       # strikes cached in bands of +-8% rounded
        k_lo, k_hi = math.floor(k_raw * 0.9 / band * 10) * band / 10, math.ceil(k_raw * 1.1 / band * 10) * band / 10
        # one cache entry per week of entry dates: expiry window widened by a week each side
        wk = (day - pd.Timedelta(days=day.weekday())).strftime("%Y-%m-%d")
        key = f"{symbol}|{kind}|{wk}|{k_lo:g}|{k_hi:g}|{sp.min_dte}|{sp.max_dte}"
        if key not in self.contract_cache:
            if self.client is None:
                self._miss = True
                return []
            wlo = pd.Timestamp(wk) + timedelta(days=sp.min_dte)
            whi = pd.Timestamp(wk) + timedelta(days=sp.max_dte + 7)
            self.contract_cache[key] = self.client.contracts(symbol, kind, wlo.strftime("%Y-%m-%d"),
                                                             whi.strftime("%Y-%m-%d"), k_lo, k_hi)
        return [c for c in self.contract_cache[key] if lo.strftime("%Y-%m-%d") <= c["expiry"] <= hi.strftime("%Y-%m-%d")]

    def _ensure_bars(self, occs: list[str], start: pd.Timestamp, end: pd.Timestamp) -> None:
        need = [o for o in occs if self.fetched.get(o, "") < end.strftime("%Y-%m-%d")
                or start.strftime("%Y-%m-%d") < self.fetched.get(o + "|from", "9999")]
        if not need:
            return
        if self.client is None:
            self._miss = True
            return
        # the free plan refuses the most recent 15 minutes: never ask past yesterday
        end = min(end, pd.Timestamp.now().normalize() - timedelta(days=1))
        if end < start or (self.refused_from and start.strftime("%Y-%m-%d") >= self.refused_from):
            return
        try:
            got = self.client.bars(need, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        except Exception as exc:  # noqa: BLE001 - one refused request must not stop the whole rescore
            print(f"::warning::option bars request failed ({exc!r}); using the model price there")
            self.stats["failed_requests"] = self.stats.get("failed_requests", 0) + 1
            self.errors.append(f"{need[:3]} {start.date()}..{end.date()}: {exc!r}"[:300])
            if "403" in str(exc):
                s0 = start.strftime("%Y-%m-%d")
                self.refused_from = min(self.refused_from or s0, s0)
            return
        for occ in need:
            for b in got.get(occ, []):
                self.bars.setdefault(occ, {})[_bar_date(b["t"])] = {k: float(b[k]) for k in BAR_FIELDS if k in b}
            self.fetched[occ] = max(self.fetched.get(occ, ""), end.strftime("%Y-%m-%d"))
            self.fetched[occ + "|from"] = min(self.fetched.get(occ + "|from", "9999"), start.strftime("%Y-%m-%d"))

    # ------------------------------------------------------------ backtest hooks
    def entry(self, symbol: str, idea, spot: float, day: pd.Timestamp, sp) -> dict | None:
        """The real contract the live agent would buy today and its real price (adjusted units), or None."""
        if day < self.start:
            return None
        self._miss = False
        f = self.factor(symbol, day)
        k_raw = idea.long_strike_target * f
        listed = self._listed(symbol, idea.kind, day, sp, k_raw)
        if not listed:
            self.stats["no_contract"] += 1
            self.stats["entries_model"] += 1
            self._want_entry(symbol, idea, day, sp)
            return None
        target = day + timedelta(days=sp.target_dte)
        # like broker.find_spread: nearest expiry to target, then the strike nearest the target strike, but only
        # contracts that really traded today (at least MIN_VOLUME contracts, so one odd print can't set the price).
        # Thin extra expiries (e.g. Monday/Wednesday ones) often have no trades, so up to 6 expiries are tried.
        expiries = sorted({c["expiry"] for c in listed}, key=lambda e: abs((pd.Timestamp(e) - target).days))
        d = day.strftime("%Y-%m-%d")
        for exp in expiries[:6]:
            chain = sorted((c for c in listed if c["expiry"] == exp), key=lambda c: abs(c["strike"] - k_raw))[:3]
            self._ensure_bars([c["symbol"] for c in chain], day, min(pd.Timestamp(exp), day + timedelta(days=45)))
            for c in chain:
                b = self.bars.get(c["symbol"], {}).get(d)
                if b and b.get("vw", 0) > 0 and b.get("v", 0) >= self.MIN_VOLUME:
                    self.stats["entries_real"] += 1
                    self.entries.append({"date": d, "symbol": symbol, "kind": idea.kind, "target_strike": round(k_raw, 2),
                                         "found": c["symbol"], "expiry": exp, "volume": b.get("v"),
                                         "expiries_tried": expiries.index(exp) + 1})
                    return {"occ": c["symbol"], "strike": c["strike"] / f, "expiry": pd.Timestamp(exp),
                            "price": b["vw"] / f, "factor_at_entry": f}
        self.stats["no_entry_bar"] += 1
        self.stats["entries_model"] += 1
        self._want_entry(symbol, idea, day, sp)
        self.entries.append({"date": d, "symbol": symbol, "kind": idea.kind, "target_strike": round(k_raw, 2),
                             "found": "", "expiry": "", "volume": None, "expiries_tried": min(len(expiries), 6)})
        return None

    def _want_entry(self, symbol: str, idea, day: pd.Timestamp, sp) -> None:
        if self._miss:
            self.wanted.append({"what": "entry", "symbol": symbol, "kind": idea.kind,
                                "target": float(idea.long_strike_target), "day": day.strftime("%Y-%m-%d"),
                                "min_dte": sp.min_dte, "max_dte": sp.max_dte, "target_dte": sp.target_dte})
        self._miss = False

    def wanted_unique(self) -> list[dict]:
        seen, out = set(), []
        for w in self.wanted:
            k = json.dumps(w, sort_keys=True)
            if k not in seen:
                seen.add(k)
                out.append(w)
        return out

    def value(self, t, date: pd.Timestamp, field: str, model: float, spot: float, vol: float) -> float:
        """Real price of the trade's contract on `date` ("o" open, "vw" day's average, "c" close), adjusted units."""
        f = self.factor(t.symbol, date)
        b = self.bars.get(t.occ, {}).get(date.strftime("%Y-%m-%d"))
        if b is None and self.fetched.get(t.occ, "") < date.strftime("%Y-%m-%d"):
            if self.client is None:
                if t.occ not in self._want_occ:     # once per contract: the parent fetches it through expiry
                    self._want_occ.add(t.occ)
                    self.wanted.append({"what": "bars", "occ": t.occ, "date": date.strftime("%Y-%m-%d"),
                                        "end": pd.Timestamp(t.expiry).strftime("%Y-%m-%d")})
            else:
                self._ensure_bars([t.occ], date, min(t.expiry, date + timedelta(days=30)))
                b = self.bars.get(t.occ, {}).get(date.strftime("%Y-%m-%d"))
        px = b.get(field) if b else None
        if px is None or not px > 0:
            self.stats["marks_fallback"] += 1
            return model * t.real_ratio
        real = px / f
        self.stats["marks_real"] += 1
        self.pairs.append({"date": date.strftime("%Y-%m-%d"), "symbol": t.symbol, "occ": t.occ, "kind": t.kind,
                           "field": field, "spot": round(spot, 4), "strike": round(t.long_k, 4),
                           "dte": max((t.expiry - date).days, 0), "iv_used": round(vol, 4),
                           "vol20": round(vol / self.bt.iv_multiplier, 4) if vol > self.bt.iv_floor else None,
                           "real": round(real, 4), "model": round(model, 4), "volume": b.get("v")})
        return real


# ---------------------------------------------------------------- analysis

def implied_multiplier(row: dict, bt) -> float | None:
    """The iv_multiplier that makes the model's price equal the real one for this option on this day."""
    from scipy.optimize import brentq

    from .pricing import bs_price
    try:
        real, vol20 = float(row["real"]), float(row["vol20"])
        spot, k, dte = float(row["spot"]), float(row["strike"]), int(row["dte"])
    except (TypeError, ValueError, KeyError):
        return None
    if not (real > 0 and vol20 > 0 and dte > 0):
        return None
    g = lambda m: bs_price(spot, k, dte / 365.0, bt.risk_free_rate, vol20 * m, row["kind"]) - real  # noqa: E731
    try:
        lo, hi = g(0.1), g(8.0)
        if lo * hi > 0:
            return None
        return float(brentq(g, 0.1, 8.0, xtol=1e-4))
    except Exception:
        return None


def _period_profit(curve: pd.Series, a: str, b: str) -> float | None:
    before = curve[curve.index < pd.Timestamp(a)]
    inside = curve[(curve.index >= pd.Timestamp(a)) & (curve.index <= pd.Timestamp(b))]
    if not len(inside):
        return None
    start = float(before.iloc[-1]) if len(before) else float(inside.iloc[0])
    return round(float(inside.iloc[-1]) - start, 2)


def _max_dd(curve: pd.Series) -> float | None:
    if not len(curve):
        return None
    return round(float((curve / curve.cummax() - 1).min()), 4)


def run_summary(res: dict, real_from: str) -> dict:
    c = res["_curve"]
    tr = res["_trades"]
    c2 = c[c.index >= pd.Timestamp(real_from)]
    t2 = tr[pd.to_datetime(tr["entry_date"]) >= pd.Timestamp(real_from)] if len(tr) else tr
    out = {
        "profit_full_period": round(float(c.iloc[-1] - c.iloc[0]), 2),
        "profit_since_real_data": _period_profit(c, real_from, str(c.index[-1].date())),
        "max_drawdown_since_real_data": _max_dd(pd.concat([c[c.index < pd.Timestamp(real_from)].iloc[-1:], c2])),
        "trades_since_real_data": int(len(t2)),
        "win_rate_since_real_data": round(float((t2["pnl"] > 0).mean()), 3) if len(t2) else None,
        "avg_pnl_per_trade_since_real_data": round(float(t2["pnl"].mean()), 2) if len(t2) else None,
        "box2_profit": _period_profit(c, *BOX2),
        "box2_max_drawdown": _max_dd(c[(c.index >= pd.Timestamp(BOX2[0])) & (c.index <= pd.Timestamp(BOX2[1]))]),
        "by_year": {}, "by_half_year": {},
    }
    for y in sorted({d.year for d in c2.index}):
        out["by_year"][str(y)] = _period_profit(c, f"{y}-01-01", f"{y}-12-31")
    for y in sorted({d.year for d in c2.index}):
        for h, (a, b) in enumerate((("01-01", "06-30"), ("07-01", "12-31"))):
            v = _period_profit(c, f"{y}-{a}", f"{y}-{b}")
            if v is not None:
                out["by_half_year"][f"{y} H{h + 1}"] = v
    return out


def trade_table(res_real: dict, book: OptionBook, prices: dict, feat_vol: dict, bt) -> pd.DataFrame:
    """Each real-priced trade: real vs model price at entry and exit (same contract, same days), P&L both ways."""
    from .backtest import _iv, _vertical

    rows = []
    tr = res_real["_trades"]
    for _, t in tr.iterrows():
        if not isinstance(t.get("occ"), str) or not t["occ"]:
            continue
        e, x = pd.Timestamp(t["entry_date"]), pd.Timestamp(t["exit_date"])
        def model_at(day, field):
            df = prices[t["symbol"]]
            spot = float(df.loc[day, "open" if field != "c" else "close"]) if day in df.index else float(df.loc[:day, "close"].iloc[-1])
            v = feat_vol[t["symbol"]]
            prev = v.loc[:day].iloc[:-1] if (field != "c" and day in v.index) else v.loc[:day]
            vol = _iv(float(prev.iloc[-1]) if len(prev) else np.nan, bt)
            return _vertical(spot, t["long_k"], t["short_k"], "single", max((pd.Timestamp(t["expiry"]) - day).days, 0) / 365.0,
                             bt.risk_free_rate, vol, t["kind"])
        exit_field = "c" if t["reason"] == "end of backtest" else "vw"
        m_in, m_out = model_at(e, "vw"), model_at(x, exit_field)
        slip = bt.slippage_pct
        r_in = t["entry_price"] / (1 + slip)                 # real price before slippage
        r_out = t["exit_price"] / (1 - slip) if t["reason"] != "end of backtest" else t["exit_price"]
        q = t["qty"]
        pnl_model = ((m_out * (1 - slip) if t["reason"] != "end of backtest" else m_out) - m_in * (1 + slip)) * 100 * q
        rows.append({
            "symbol": t["symbol"], "kind": t["kind"], "contract": t["occ"], "entry_date": str(e.date()),
            "exit_date": str(x.date()), "qty": int(q), "reason": t["reason"],
            "real_entry": round(r_in, 3), "model_entry": round(m_in, 3),
            "entry_error_pct": round((m_in / r_in - 1) * 100, 1) if r_in > 0 else None,
            "real_exit": round(r_out, 3), "model_exit": round(m_out, 3),
            "exit_error_pct": round((m_out / r_out - 1) * 100, 1) if r_out > 0 else None,
            "pnl_real": round(float(t["pnl"]), 2), "pnl_if_model_prices": round(float(pnl_model), 2),
            "pnl_gap": round(float(pnl_model - t["pnl"]), 2),
        })
    return pd.DataFrame(rows)


def price_error_summary(pairs: pd.DataFrame) -> dict:
    """How far model prices are from real ones. error = model / real - 1 (positive: model too expensive)."""
    if not len(pairs):
        return {}
    p = pairs[(pairs["real"] > 0.05)].copy()
    p["err"] = p["model"] / p["real"] - 1
    p["abs_err"] = p["err"].abs()
    p["money"] = np.where(p["kind"] == "call", p["strike"] / p["spot"] - 1, 1 - p["strike"] / p["spot"])

    def agg(d):
        return {"n": int(len(d)), "median_error_pct": round(float(d["err"].median()) * 100, 1),
                "mean_error_pct": round(float(d["err"].mean()) * 100, 1),
                "median_abs_error_pct": round(float(d["abs_err"].median()) * 100, 1)}
    out = {"all": agg(p), "by_symbol": {s: agg(g) for s, g in p.groupby("symbol")},
           "by_kind": {k: agg(g) for k, g in p.groupby("kind")}}
    box = p[(p["date"] >= BOX2[0]) & (p["date"] <= BOX2[1])]
    out["box2"] = agg(box) if len(box) else None
    out["outside_box2"] = agg(p.drop(box.index)) if len(p) > len(box) else None
    out["by_moneyness"] = {}
    for name, lo, hi in (("in the money", -1, -0.005), ("near the money", -0.005, 0.01),
                         ("1-3% out", 0.01, 0.03), ("3%+ out", 0.03, 1)):
        g = p[(p["money"] > lo) & (p["money"] <= hi)]
        if len(g):
            out["by_moneyness"][name] = agg(g)
    out["by_days_left"] = {}
    for name, lo, hi in (("under 15 days", -1, 15), ("15-30 days", 15, 30), ("30+ days", 30, 999)):
        g = p[(p["dte"] > lo) & (p["dte"] <= hi)]
        if len(g):
            out["by_days_left"][name] = agg(g)
    return out


def calibrate(pairs: pd.DataFrame, bt) -> dict:
    """iv_multiplier (and floor) that best match real prices: the median implied multiplier over all real prices,
    plus a per-period view so we can see if it drifts."""
    rows = pairs.to_dict("records")
    m = [(r["date"], r["symbol"], implied_multiplier(r, bt)) for r in rows if r.get("vol20")]
    m = [(d, s, x) for d, s, x in m if x is not None]
    if not m:
        return {}
    df = pd.DataFrame(m, columns=["date", "symbol", "mult"])
    df["half"] = df["date"].str[:4] + np.where(df["date"].str[5:7].astype(int) <= 6, " H1", " H2")
    return {"now": {"iv_multiplier": bt.iv_multiplier, "iv_floor": bt.iv_floor, "slippage_pct": bt.slippage_pct},
            "n": int(len(df)),
            "implied_multiplier_median": round(float(df["mult"].median()), 3),
            "p25": round(float(df["mult"].quantile(0.25)), 3), "p75": round(float(df["mult"].quantile(0.75)), 3),
            "by_symbol": {s: round(float(g["mult"].median()), 3) for s, g in df.groupby("symbol")},
            "by_half_year": {h: round(float(g["mult"].median()), 3) for h, g in df.groupby("half")}}


def raw_factors(symbols, adjusted: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    """raw close / adjusted close per day (needs Alpaca keys; 1.0 if unavailable)."""
    try:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        start = min(df.index[0] for df in adjusted.values())
        cl = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
        bars = cl.get_stock_bars(StockBarsRequest(symbol_or_symbols=list(symbols), timeframe=TimeFrame.Day,
                                                  start=start.to_pydatetime(), adjustment=Adjustment.RAW,
                                                  feed=DataFeed.IEX)).df
        out = {}
        for s in symbols:
            raw = bars.xs(s, level="symbol")["close"]
            raw.index = pd.to_datetime(raw.index).tz_convert("America/New_York").normalize().tz_localize(None)
            raw = raw[~raw.index.duplicated(keep="last")]
            adj = adjusted[s]["close"]
            out[s] = (raw / adj.reindex(raw.index)).dropna()
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"::warning::raw prices unavailable ({exc!r}); assuming no splits/dividends")
        return {}


FACTORS_FILE = "factors.csv.gz"
_SHARED: dict = {}


def save_factors(factors: dict[str, pd.Series], cache_dir: Path = BAR_CACHE) -> None:
    if not factors:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(factors).sort_index()
    df.index.name = "date"
    df.round(6).to_csv(cache_dir / FACTORS_FILE)


def load_factors(cache_dir: Path = BAR_CACHE) -> dict[str, pd.Series]:
    p = cache_dir / FACTORS_FILE
    if not p.exists():
        return {}
    df = pd.read_csv(p, index_col="date", parse_dates=True)
    return {c: df[c].dropna() for c in df.columns}


def shared_book(bt=None, cache_dir: Path = BAR_CACHE):
    """The book run_backtest uses when BACKTEST.option_prices == "real": loaded once per process from the committed
    cache, downloading contracts it lacks when Alpaca keys are set. None (= estimated prices) when switched off with
    env AGENT_OPTION_PRICES=model, or when there is neither a cache nor keys."""
    if os.environ.get("AGENT_OPTION_PRICES", "").lower() == "model":
        return None
    from .config import BACKTEST

    bt = bt or BACKTEST
    key = (str(cache_dir), getattr(bt, "real_prices_from", "2024-01-02"))
    if key not in _SHARED:
        keys = bool(os.environ.get("ALPACA_API_KEY") and os.environ.get("ALPACA_SECRET_KEY"))
        # AGENT_OPTION_CACHE_ONLY=1: price from the saved cache only, never download (Kirsten, 2026-11-29: "We
        # should be using our existing data that we have downloaded"). Missing contracts use the estimate.
        keys = keys and os.environ.get("AGENT_OPTION_CACHE_ONLY") != "1" and os.environ.get("AGENT_OPTION_OFFLINE") != "1"
        if not (cache_dir / "bars.csv.gz").exists() and not keys and os.environ.get("AGENT_OPTION_OFFLINE") != "1":
            _SHARED[key] = None
        else:
            offline = os.environ.get("AGENT_OPTION_OFFLINE") == "1"   # research: saved data only, no downloads
            client = OfflineOptions() if offline else (AlpacaOptions() if keys else None)
            factors = load_factors(cache_dir)
            if offline and client.factors:      # pre-2024 factors from the Databento run, then the cached ones
                import pandas as pd
                for sym, f in client.factors.items():
                    old = factors.get(sym)
                    cut = old.index.min() if old is not None and len(old) else pd.Timestamp("2100-01-01")
                    factors[sym] = pd.concat([f[f.index < cut], old]) if old is not None else f
            _SHARED[key] = OptionBook(factors, client=client, cache_dir=cache_dir, bt=bt,
                                      start=os.environ.get("AGENT_REAL_FROM") or key[1])
    book = _SHARED[key]
    if book is not None:
        book.bt = bt
    return book


def fill_wanted(wanted: list[dict], bt=None, cache_dir: Path = BAR_CACHE) -> dict:
    """Download what a keyless (sandboxed) evaluation could not look up, into the committed cache, so the next
    evaluation prices those trades from real bars. Needs ALPACA_API_KEY/ALPACA_SECRET_KEY. Returns counts."""
    from types import SimpleNamespace

    from .config import BACKTEST

    bt = bt or BACKTEST
    if not wanted:
        return {"asked": 0}
    if not (os.environ.get("ALPACA_API_KEY") and os.environ.get("ALPACA_SECRET_KEY")):
        return {"asked": len(wanted), "error": "no Alpaca keys in this process"}
    book = OptionBook(load_factors(cache_dir), client=AlpacaOptions(), cache_dir=cache_dir, bt=bt,
                      start=getattr(bt, "real_prices_from", "2024-01-02"))
    for w in wanted:
        try:
            if w.get("what") == "entry":
                sp = SimpleNamespace(min_dte=w["min_dte"], max_dte=w["max_dte"], target_dte=w["target_dte"])
                book.entry(w["symbol"], SimpleNamespace(kind=w["kind"], long_strike_target=w["target"]), None,
                           pd.Timestamp(w["day"]), sp)
            elif w.get("what") == "bars":
                book._ensure_bars([w["occ"]], pd.Timestamp(w["date"]), pd.Timestamp(w["end"]))
        except Exception as exc:  # noqa: BLE001 - one bad lookup must not stop the rest
            book.errors.append(f"{w}: {exc!r}"[:300])
    book.save()
    _SHARED.clear()
    return {"asked": len(wanted), "entries_real": book.stats["entries_real"], "errors": book.errors[:5],
            "calls": book.client.calls}


def main(argv: list[str] | None = None) -> dict:
    from dataclasses import replace

    from .backtest import run_backtest
    from .config import BACKTEST, TRAIN_UNIVERSE, WATCHLIST
    from .data import load_prices
    from .model import build_dataset
    from .models import get_model

    ap = argparse.ArgumentParser(description="Rescore on real historical option prices (Alpaca, free)")
    ap.add_argument("--models", default="c208_slightly_otm_calls_for_hig")
    ap.add_argument("--years", type=float, default=3.0)
    ap.add_argument("--real-from", default="2024-01-02", help="first day real option bars are used")
    ap.add_argument("--source", default="auto")
    args = ap.parse_args(argv)

    bt = replace(BACKTEST, years=args.years, option_prices="model", real_prices_from=args.real_from)
    # bt prices with the estimate; the "real" runs get their own OptionBook explicitly below
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    allp = load_prices(universe, years=bt.years + bt.warmup_years, source=args.source)
    trade = {s: allp[s] for s in WATCHLIST}
    extra = {s: df for s, df in allp.items() if s not in WATCHLIST}
    if args.source != "synthetic":
        from .events import prefetch_earnings
        prefetch_earnings(list(allp))
    factors = raw_factors(WATCHLIST, trade) or load_factors()
    save_factors(factors)
    client = AlpacaOptions() if os.environ.get("ALPACA_API_KEY") else None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
               "what": "same model, same data; option prices from Black-Scholes (model) vs real Alpaca bars (real)",
               "real_prices_from": args.real_from, "box2": BOX2, "price_rule":
               "real = that day's volume-weighted average price of the real contract, plus the usual "
               f"{bt.slippage_pct:.0%} slippage each way (same as the model run)", "models": {}}
    data_vol = build_dataset({**extra, **trade}, 5)
    feat_vol = {s: g.set_index("date")["vol_20"] for s, g in data_vol.groupby("symbol") if s in trade}
    all_pairs = []
    spy = allp.get("SPY")
    for key in [k.strip() for k in args.models.split(",") if k.strip()]:
        model_key, _, variant = key.partition("@")
        factory = get_model(model_key)
        strategy = None
        if variant:
            from .strategy import for_model, resolve
            strategy, _ = resolve(VARIANTS[variant][1], base=for_model(factory))
        t0 = time.time()
        res_model = run_backtest(trade, model_factory=factory, bt=bt, train_prices=extra, strategy=strategy)
        book = OptionBook(factors, client=client, bt=bt, start=args.real_from)
        try:
            res_real = run_backtest(trade, model_factory=factory, bt=bt, train_prices=extra, book=book,
                                    strategy=strategy)
        finally:
            book.save()            # keep what was downloaded even if the run fails
            pd.DataFrame(book.entries).to_csv(OUT_DIR / f"entries_{key}.csv", index=False)
        pairs = pd.DataFrame(book.pairs)
        pairs["model_key"] = key
        all_pairs.append(pairs)
        tt = trade_table(res_real, book, trade, feat_vol, bt)
        tt.to_csv(OUT_DIR / f"trades_{key}.csv", index=False)
        res_real["_curve"].rename("equity").to_csv(OUT_DIR / f"equity_real_{key}.csv", index_label="date")
        res_model["_curve"].rename("equity").to_csv(OUT_DIR / f"equity_model_{key}.csv", index_label="date")
        res_model["_trades"].to_csv(OUT_DIR / f"trades_modelrun_{key}.csv", index=False)
        cal = calibrate(pairs, bt)
        entry = {
            "variant": VARIANTS[variant][0] if variant else "as traded",
            "model_prices": run_summary(res_model, args.real_from),
            "real_prices": run_summary(res_real, args.real_from),
            "book": book.stats, "api_calls": client.calls if client else 0, "errors": book.errors[:20],
            "price_error": price_error_summary(pairs),
            "entry_prices": price_error_summary(pairs[pairs["field"] == "vw"].drop_duplicates(["occ", "date"])) if len(pairs) else {},
            "per_trade": ({
                "n": int(len(tt)),
                "median_entry_error_pct": float(tt["entry_error_pct"].median()),
                "median_exit_error_pct": float(tt["exit_error_pct"].median()),
                "mean_abs_pnl_gap": round(float(tt["pnl_gap"].abs().mean()), 2),
                "total_pnl_real": round(float(tt["pnl_real"].sum()), 2),
                "total_pnl_if_model_prices": round(float(tt["pnl_if_model_prices"].sum()), 2),
                "box2_total_pnl_real": round(float(tt[(tt["entry_date"] >= BOX2[0]) & (tt["entry_date"] <= BOX2[1])]["pnl_real"].sum()), 2),
                "box2_total_pnl_if_model_prices": round(float(tt[(tt["entry_date"] >= BOX2[0]) & (tt["entry_date"] <= BOX2[1])]["pnl_if_model_prices"].sum()), 2),
            } if len(tt) else {}),
            "calibration": cal,
        }
        if spy is not None and "spy_buy_and_hold" not in summary:
            c = res_real["_curve"]
            px = spy["close"].reindex(c.index).ffill()
            hold = bt.starting_equity * px / px.iloc[0]       # $100k in SPY on day one, held
            summary["spy_buy_and_hold"] = {"profit_full_period": round(float(hold.iloc[-1] - hold.iloc[0]), 2),
                                           "max_drawdown": _max_dd(hold), "box2_profit": _period_profit(hold, *BOX2),
                                           "by_year": {str(y): _period_profit(hold, f"{y}-01-01", f"{y}-12-31")
                                                       for y in sorted({d.year for d in hold.index})}}
        if cal.get("implied_multiplier_median") and not variant:
            bt_cal = replace(bt, iv_multiplier=cal["implied_multiplier_median"])
            res_cal = run_backtest(trade, model_factory=factory, bt=bt_cal, train_prices=extra)
            res_cal["_curve"].rename("equity").to_csv(OUT_DIR / f"equity_calibrated_{key}.csv", index_label="date")
            entry["calibrated_model_prices"] = {"iv_multiplier": bt_cal.iv_multiplier,
                                                **run_summary(res_cal, args.real_from)}
        entry["runtime_seconds"] = round(time.time() - t0, 1)
        summary["models"][key] = entry
        print(json.dumps({key: entry}, indent=1, default=str))
    if all_pairs:
        pd.concat(all_pairs).to_csv(OUT_DIR / "pairs.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def verdicts(pairs: list[tuple[str, str]], source: str = "auto") -> dict:
    """Would past promotions still pass the gate on real prices? For each (champion, challenger) pair, the loop's
    gate (scoring.gate, IMPROVE tolerances) on 3 years and on IMPROVE.confirm_years, with estimated and real prices."""
    from .backtest import run_backtest
    from .config import BACKTEST, IMPROVE, TRAIN_UNIVERSE, WATCHLIST
    from .data import load_prices
    from .models import get_model
    from . import scoring

    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    allp = load_prices(universe, years=IMPROVE.confirm_years + BACKTEST.warmup_years, source=source)
    trade = {s: allp[s] for s in WATCHLIST}
    extra = {s: df for s, df in allp.items() if s not in WATCHLIST}
    out = {"generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "pairs": []}
    keep = ("total_return", "max_drawdown", "sharpe", "trades", "win_rate")
    for champ, chall in pairs:
        row = {"champion": champ, "challenger": chall, "runs": {}}
        for mode in ("model", "real"):
            for years in (BACKTEST.years, IMPROVE.confirm_years):
                bt = replace(BACKTEST, years=years, option_prices=mode)
                r = {role: run_backtest(trade, model_factory=get_model(k), bt=bt, train_prices=extra)
                     for role, k in (("champion", champ), ("challenger", chall))}
                g = scoring.gate(r["challenger"], r["champion"], IMPROVE.gate_margin, IMPROVE.min_windows_won,
                                 IMPROVE.holdout_tolerance, IMPROVE.drawdown_tolerance, IMPROVE.window_tolerance)
                row["runs"][f"{mode}_{years:g}y"] = {
                    "passed": g["passed"], "failed": [k for k, ok in g["checks"].items() if not ok],
                    "delta": g.get("delta"), "spy_return": r["champion"].get("spy_return"),
                    **{role: {**{k: (r[role]["full"].get(k)) for k in keep}, "wf_score": r[role]["wf_score"],
                              "pricing": r[role].get("pricing")} for role in r}}
                print(champ, ">", chall, mode, years, "passed" if g["passed"] else f"FAILED {row['runs'][f'{mode}_{years:g}y']['failed']}",
                      flush=True)
        row["verdict_estimated"] = all(v["passed"] for k, v in row["runs"].items() if k.startswith("model"))
        row["verdict_real"] = all(v["passed"] for k, v in row["runs"].items() if k.startswith("real"))
        out["pairs"].append(row)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "verdicts.json").write_text(json.dumps(out, indent=1, default=str))
    book = shared_book()
    if book is not None:
        book.save()
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2 and sys.argv[1] == "--verdicts":     # --verdicts champ>challenger,champ>challenger
        verdicts([tuple(p.split(">")) for p in sys.argv[2].split(",")])
    else:
        main()
