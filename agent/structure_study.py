"""Research only: v9's and v10's forecasts traded three other ways, on REAL option prices (both legs), Jan 2024 on.

Kirsten (29 Nov 2026): "test those on the past 2 years of real data and provide lines for each on the two year
chart only". Each version keeps its own forecasts (same model, same days, same direction and confidence, same
2.3% of the account at risk per trade, same holding period, same -4% daily loss guard and contest limits); only
the trade bought on each forecast changes:

  call spread  (debit)    buy the call the version would buy (2% out of the money) and sell one about 5% higher
                          (on a down forecast: the mirror put spread). Cheaper than the call alone, gains capped.
  put selling  (credit)   up forecast: sell a put about 2% below the price and buy one about 5% lower as
                          insurance (a bull put spread; down forecast: the mirror call spread). It earns the
                          premium if the price stays above the sold strike: it can win in a flat market.
                          Closed at half the premium kept, or when the loss reaches twice the premium.
  calendar     (time)     sell a near-month option and buy a later-month one at the same strike (2% out of the
                          money in the forecast's direction). It earns because the near option loses value
                          faster; closed before the near one expires, or at half the money paid lost.

Prices: both legs from Alpaca's real daily option bars (data/wide_options/, downloaded by agent/wide_options.py:
calls and puts, a ladder of strikes, the two nearest monthly expiries each month). Entries need both legs to have
really traded that day (at least 5 contracts); entries and exits use the day's average traded price ("vw"), marks
use the real open/close. Slippage is charged on EACH leg (3% each way), which is harsher on spreads than the
backtest's usual 3% on the net price. A day a leg did not trade falls back to the estimate scaled to that leg's
real entry price. A trade counts as real only if both legs were real at entry and at exit.

Run: python -m agent.structure_study [--models c258_scale_risk_per_trade_to_2,c439_target_40_dte_preserving_2]
Writes scores/structure_study.json (curves for the dashboard's top chart, real shares, profit, dips, quarters).
Free data already saved; no AI calls; no change to live trading.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, SCORE_DIR

WIDE = ROOT / "data" / "wide_options"
CACHE = ROOT / "data" / "structure_options"   # exact contracts these trades need (both legs), committed
OUT = SCORE_DIR / "structure_study.json"
MODELS = {"c258_scale_risk_per_trade_to_2": "v9", "c439_target_40_dte_preserving_2": "v10"}
STRUCTURES = {
    "debit": "call spread",
    "credit": "put selling (credit spread)",
    "calendar": "calendar (time spread)",
    # Deflow ideas (a public hackathon desk, MIT licence; Kirsten approved testing them 29 Nov 2026):
    "credit_dx": "put selling with Deflow's exits",
    "credit_iv": "put selling only when options are pricey (Deflow rules)",
}
# Deflow: sell only when implied vol >= realised vol + 2 points AND IV rank >= 40%; sold leg at delta 0.16-0.30;
# 21-45 days; credit >= 15% of width; stop at 50% of max loss; take profit at 75% of max profit, tightening to 40%
# by 7 days left; close with 3 days or fewer left.
DX = {"iv_over_rv": 0.02, "iv_rank": 0.40, "delta": (0.16, 0.30, 0.23), "dte": (21, 45, 33), "min_credit": 0.15,
      "stop": 0.5, "take": (0.75, 0.40, 7), "close_dte": 3}
MIN_VOLUME = 5          # contracts traded that day before a leg's average price is trusted for an entry
WIDTH = 0.05            # distance between the two strikes of the call / put spreads, share of the price
LEG_SLIP = 0.03         # slippage on each leg, each way
CAL_NEAR = (10, 40, 25)       # calendar near leg: days to expiry (min, max, preferred)
CAL_GAP = (21, 63, 28)        # far leg expires this many days after the near one (min, max, preferred)
STRIKE_MATCH = 0.01           # calendar: far strike within 1% of the near one when the same strike isn't listed


def implied_vol(price, spot, strike, t, rate, kind, lo=0.01, hi=3.0):
    """Black-Scholes implied vol by bisection (None if the price is outside what any vol gives)."""
    from .pricing import bs_price
    if t <= 0 or price <= 0 or not (bs_price(spot, strike, t, rate, lo, kind) <= price <= bs_price(spot, strike, t, rate, hi, kind)):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs_price(spot, strike, t, rate, mid, kind) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class DeflowExits:
    """Deflow's exits as a backtest overlay: take profit at 75% of the premium kept, tightening in a straight line
    to 40% by 7 days left (the stop at 50% of max loss and the 3-day close are set through the strategy/risk)."""
    only_extra = False

    def __init__(self, book):
        self.book = book

    def setup(self, strategy, data):
        pass

    def observe(self, i, day, forecasts, rows):
        pass

    def adjust(self, i, day, fc):
        return fc

    def extra(self, i, day, forecasts):
        return []

    def should_exit(self, t, i, day):
        rec = self.book.trades.get(t.occ)
        if rec is None or t.entry_price <= 0:
            return False
        hi, lo, by = DX["take"]
        left, start = (t.expiry - day).days, max(rec["entry_dte"], by + 1)
        frac = 1.0 if left <= by else (start - left) / (start - by)
        target = hi + (lo - hi) * min(max(frac, 0.0), 1.0)
        return (t.entry_price - rec["last"]) >= target * t.entry_price


class Leg:
    __slots__ = ("occ", "kind", "k", "expiry", "sign", "ratio", "entry_real")

    def __init__(self, occ, kind, k, expiry, sign, entry_real=None):
        self.occ, self.kind, self.k, self.expiry, self.sign = occ, kind, k, expiry, sign
        self.entry_real = entry_real   # real entry price (adjusted units), None for an estimated leg
        self.ratio = 1.0               # real entry / estimate at entry: scales the estimate on days with no bar


class WideBook:
    """Prices whole trades (both legs) from data/wide_options/ for run_backtest(book=...)."""

    def __init__(self, mode: str, symbols, start: str = "2024-01-02", wide_dir: Path = WIDE, factors=None,
                 lookup=None):
        """lookup: an agent.real_options.OptionBook. When given, each leg is the exact listed contract the trade
        needs (looked up and cached the same way v9's own real prices were), not just the saved strike ladder."""
        from .real_options import load_factors

        assert mode in STRUCTURES
        self.mode = mode
        self.lookup = lookup
        self.start = pd.Timestamp(start)
        self.factors = factors if factors is not None else load_factors()
        self.chains: dict[tuple, dict] = {}     # (symbol, kind) -> expiry -> sorted [(raw strike, occ)]
        self.bars: dict[str, dict] = {}         # occ -> date -> (o, c, vw, v)
        self.have: set[str] = set()
        for sym in symbols:
            bp, cp = wide_dir / f"bars_{sym}.csv.gz", wide_dir / f"contracts_{sym}.json.gz"
            if not (bp.exists() and cp.exists()):
                continue
            self.have.add(sym)
            with gzip.open(cp, "rt") as fh:
                for c in json.load(fh)["contracts"]:
                    self.chains.setdefault((sym, c["kind"]), {}).setdefault(c["expiry"], []).append((float(c["strike"]), c["symbol"]))
            for ch in (v for (s, _), v in self.chains.items() if s == sym):
                for e in ch:
                    ch[e] = sorted(set(ch[e]))
            b = pd.read_csv(bp)
            for occ, d, o, c, vw, v in zip(b.occ, b.date, b.o, b.c, b.vw, b.v):
                self.bars.setdefault(occ, {})[d] = (o, c, vw, v)
        if lookup is not None:
            self.have |= set(symbols)
        self.trades: dict[str, dict] = {}       # trade key -> legs, real flags
        self.n = 0
        self.rate = 0.04
        self.stats = {"entries_real": 0, "entries_model": 0, "no_real_reason": {}}

    # ---------------------------------------------------------------- helpers
    def factor(self, symbol, day) -> float:
        f = self.factors.get(symbol)
        if f is None or not len(f):
            return 1.0
        s = f.loc[:day]
        v = float(s.iloc[-1]) if len(s) else float(f.iloc[0])
        return v if np.isfinite(v) and v > 0 else 1.0

    def _bar(self, occ, d, field="vw"):
        b = self.bars.get(occ, {}).get(d)
        if b:
            px, v = {"o": b[0], "c": b[1], "vw": b[2]}[field], b[3]
        elif self.lookup is not None and (lb := self.lookup.bars.get(occ, {}).get(d)):
            px, v = lb.get(field), lb.get("v", 0)
        else:
            return None
        return (float(px), float(v)) if px and px > 0 else None

    def _traded(self, occ, d):
        b = self._bar(occ, d, "vw")
        return b[0] if b and b[1] >= MIN_VOLUME else None

    def _expiries(self, symbol, kind, day, lo, hi, target):
        ch = self.chains.get((symbol, kind), {})
        es = [e for e in ch if lo <= (pd.Timestamp(e) - day).days <= hi]
        return sorted(es, key=lambda e: abs((pd.Timestamp(e) - day).days - target)), ch

    def _pick(self, chain, k_raw, d, below=None, above=None, n=3):
        """The strike nearest k_raw that really traded today (optionally strictly below/above a strike)."""
        cands = [(k, o) for k, o in chain if (below is None or k < below) and (above is None or k > above)]
        for k, o in sorted(cands, key=lambda c: abs(c[0] - k_raw))[:n]:
            px = self._traded(o, d)
            if px is not None:
                return k, o, px
        return None

    def _why(self, reason):
        r = self.stats["no_real_reason"]
        r[reason] = r.get(reason, 0) + 1

    # ---------------------------------------------------------------- the backtest hook
    def price_trade(self, fc, spot, sp, day, i, vol, bt):
        from .backtest import SimTrade
        from .strategy import decide

        base = {"calendar": "single", "credit_dx": "credit", "credit_iv": "credit"}.get(self.mode, self.mode)
        idea = decide(fc, spot, replace(sp, structure=base, spread_width_pct=WIDTH))
        if idea is None:
            return None
        if self.mode == "credit_iv":
            idea = self._deflow_idea(fc.symbol, idea, spot, day, vol, bt)
            if idea is None:
                return None
            sp = replace(sp, min_dte=DX["dte"][0], max_dte=DX["dte"][1], target_dte=DX["dte"][2],
                         min_credit_to_width=DX["min_credit"])
        legs, real = self._real_legs(fc.symbol, idea, spot, day, sp)
        if legs is None:
            legs, real = self._model_legs(idea, spot, day, sp), False
        r = self.rate = bt.risk_free_rate
        price = self._combine(legs, {id(L): self._leg_model(L, spot, day, r, vol) for L in legs}, entry=True)
        if price is None or price <= 0.01:
            return None
        long_k = next(L.k for L in legs if L.sign > 0)
        short_k = next(L.k for L in legs if L.sign < 0)
        width = abs(short_k - long_k)
        if self.mode == "debit" and price > sp.max_debit_to_width * width:
            self._why("skipped: spread cost more than 75% of its width")
            return None
        if self.mode.startswith("credit") and price < sp.min_credit_to_width * width:
            self._why("skipped: premium too small for the width")
            return None
        if self.mode == "calendar":
            if price > sp.max_premium_pct * spot:
                self._why("skipped: cost over 5% of the share price")
                return None
            width, short_k = 0.0, long_k      # one strike: the engine treats it as a debit trade (max loss = paid)
        expiry = min(L.expiry for L in legs)  # the trade is closed before the first leg expires
        self.n += 1
        key = f"T{self.n}"
        t = SimTrade(fc.symbol, idea.kind, long_k, short_k, expiry, 1, day, i, price, fc.p_up,
                     "credit" if self.mode.startswith("credit") else "debit")
        t.occ = key
        self.trades[key] = {"legs": legs, "real_entry": real, "exit_real": None, "marks": {}, "last": price,
                            "entry_dte": (expiry - day).days}
        self.stats["entries_real" if real else "entries_model"] += 1
        return t

    def _real_legs(self, symbol, idea, spot, day, sp):
        if day < self.start:
            return None, False
        if symbol not in self.have:
            self._why("no wide data for this name yet")
            return None, False
        if self.lookup is not None:
            return self._lookup_legs(symbol, idea, day, sp)
        d = day.strftime("%Y-%m-%d")
        f = self.factor(symbol, day)
        if self.mode != "calendar":
            exps, ch = self._expiries(symbol, idea.kind, day, sp.min_dte, sp.max_dte, sp.target_dte)
            if not exps:
                self._why("no expiry in the date window")
            buy_raw, sell_raw = idea.long_strike_target * f, idea.short_strike_target * f
            for e in exps[:4]:
                chain = ch[e]
                out_is_up = (idea.kind == "call")   # the further-out strike is higher for calls, lower for puts
                if self.mode == "debit":     # bought leg nearer the money, sold leg further out
                    a = self._pick(chain, buy_raw, d)
                    b = a and self._pick(chain, sell_raw, d, above=a[0] if out_is_up else None, below=None if out_is_up else a[0])
                    if a and b:
                        return [self._leg(a, idea.kind, e, +1, f, spot, day, sp, None),
                                self._leg(b, idea.kind, e, -1, f, spot, day, sp, None)], True
                else:                         # sold leg nearer the money, bought leg further out
                    s_ = self._pick(chain, sell_raw, d)
                    b = s_ and self._pick(chain, buy_raw, d, above=s_[0] if out_is_up else None, below=None if out_is_up else s_[0])
                    if s_ and b:
                        return [self._leg(b, idea.kind, e, +1, f, spot, day, sp, None),
                                self._leg(s_, idea.kind, e, -1, f, spot, day, sp, None)], True
            self._why("a leg did not trade that day")
            return None, False
        # calendar
        k_raw = idea.long_strike_target * f
        nears, ch = self._expiries(symbol, idea.kind, day, CAL_NEAR[0], CAL_NEAR[1], CAL_NEAR[2])
        if not nears:
            self._why("no near expiry")
        for ne in nears[:3]:
            a = self._pick(ch[ne], k_raw, d)
            if not a:
                continue
            fars = sorted((e for e in ch if CAL_GAP[0] <= (pd.Timestamp(e) - pd.Timestamp(ne)).days <= CAL_GAP[1]),
                          key=lambda e: abs((pd.Timestamp(e) - pd.Timestamp(ne)).days - CAL_GAP[2]))
            for fe in fars[:3]:
                near_ok = [(k, o) for k, o in ch[fe] if abs(k / a[0] - 1) <= STRIKE_MATCH]
                b = self._pick(near_ok, a[0], d)
                if b:
                    return [self._leg(b, idea.kind, fe, +1, f, spot, day, sp, None),
                            self._leg(a, idea.kind, ne, -1, f, spot, day, sp, None)], True
        self._why("calendar: no far leg traded at a matching strike")
        return None, False

    def _find(self, symbol, kind, k_adj, day, lo, hi, target):
        from types import SimpleNamespace
        return self.lookup.entry(symbol, SimpleNamespace(kind=kind, long_strike_target=k_adj), None, day,
                                 SimpleNamespace(min_dte=int(lo), max_dte=int(hi), target_dte=int(target)))

    def _lookup_legs(self, symbol, idea, day, sp):
        kind = idea.kind
        mk = lambda r, sign: Leg(r["occ"], kind, r["strike"], pd.Timestamp(r["expiry"]), sign, r["price"])  # noqa: E731
        if self.mode != "calendar":
            first_t, second_t = ((idea.long_strike_target, idea.short_strike_target) if self.mode == "debit"
                                 else (idea.short_strike_target, idea.long_strike_target))
            further = (lambda x, y: x > y) if kind == "call" else (lambda x, y: x < y)   # further out of the money
            a = b = None
            tried = set()
            # the expiry nearest the usual target first; if a leg did not trade there, the next nearest ones
            for tgt in (sp.target_dte, sp.target_dte + 7, sp.target_dte - 7, sp.target_dte + 14):
                if not sp.min_dte <= tgt <= sp.max_dte:
                    continue
                a = self._find(symbol, kind, first_t, day, sp.min_dte, sp.max_dte, tgt)
                if a is None or a["expiry"] in tried:
                    continue
                tried.add(a["expiry"])
                dte = (pd.Timestamp(a["expiry"]) - day).days
                b = self._find(symbol, kind, second_t, day, dte, dte, dte)
                if b is not None and further(b["strike"], a["strike"]):
                    break
                b = None
            if a is None:
                self._why("first leg: no real contract traded that day")
                return None, False
            if b is None:
                self._why("second leg: no real contract traded that day")
                return None, False
            # debit: bought a (nearer), sold b (further); credit: sold a (nearer), bought b (further)
            return ([mk(a, +1), mk(b, -1)] if self.mode == "debit" else [mk(b, +1), mk(a, -1)]), True
        n = None
        for tgt in (CAL_NEAR[2], CAL_NEAR[2] - 7, CAL_NEAR[2] + 7):
            n = self._find(symbol, kind, idea.long_strike_target, day, CAL_NEAR[0], CAL_NEAR[1], tgt)
            if n is None:
                continue
            dn = (pd.Timestamp(n["expiry"]) - day).days
            for gap in (CAL_GAP[2], CAL_GAP[2] + 7, CAL_GAP[2] - 7, CAL_GAP[2] + 21):
                far = self._find(symbol, kind, n["strike"], day, dn + CAL_GAP[0], dn + CAL_GAP[1], dn + gap)
                if far is not None and abs(far["strike"] / n["strike"] - 1) <= STRIKE_MATCH:
                    return [mk(far, +1), mk(n, -1)], True
        if n is None:
            self._why("calendar near leg: no real contract traded that day")
        else:
            self._why("calendar far leg: no real contract traded at the same strike")
        return None, False

    def _leg(self, pick, kind, expiry, sign, f, spot, day, sp, vol):
        k_raw, occ, px_raw = pick
        return Leg(occ, kind, k_raw / f, pd.Timestamp(expiry), sign, px_raw / f)

    def _model_legs(self, idea, spot, day, sp):
        from .strategy import round_strikes, strike_grid

        if self.mode != "calendar":
            long_k, short_k = round_strikes(replace(idea, structure="debit" if self.mode == "debit" else "credit"), spot)
            e = day + pd.Timedelta(days=sp.target_dte)
            return [Leg("", idea.kind, long_k, e, +1), Leg("", idea.kind, short_k, e, -1)]
        k = round(idea.long_strike_target / strike_grid(spot)) * strike_grid(spot)
        ne = day + pd.Timedelta(days=CAL_NEAR[2])
        return [Leg("", idea.kind, k, ne + pd.Timedelta(days=CAL_GAP[2]), +1), Leg("", idea.kind, k, ne, -1)]

    @staticmethod
    def _leg_model(L, spot, day, r, vol):
        from .pricing import bs_price
        return bs_price(spot, L.k, max((L.expiry - day).days, 0) / 365.0, r, vol, L.kind)

    def _combine(self, legs, px, entry=False):
        """Value per share of the whole trade, with each leg's slippage: at entry what is paid (debit/calendar) or
        received (credit); later what closing it now would get back (debit/calendar) or cost (credit)."""
        if entry:
            for L in legs:   # first valuation: tie each real leg's estimate to its real entry price
                if L.entry_real is not None:
                    m = px[id(L)]
                    L.ratio = L.entry_real / m if m > 0 else 1.0
                    px[id(L)] = L.entry_real
            buy = sum(px[id(L)] * (1 + LEG_SLIP) for L in legs if L.sign > 0)
            sell = sum(px[id(L)] * (1 - LEG_SLIP) for L in legs if L.sign < 0)
        else:
            buy = sum(px[id(L)] * (1 - LEG_SLIP) for L in legs if L.sign > 0)   # we'd sell what we own
            sell = sum(px[id(L)] * (1 + LEG_SLIP) for L in legs if L.sign < 0)  # and buy back what we sold
        width = abs(legs[0].k - legs[1].k) if self.mode != "calendar" else math.inf
        if self.mode.startswith("credit"):
            v = sell - buy
            return min(max(v, 0.0), width)
        v = buy - sell
        return min(max(v, 0.0), width)

    def value(self, t, date, field, model, spot, vol):
        rec = self.trades[t.occ]
        d = date.strftime("%Y-%m-%d")
        f = self.factor(t.symbol, date)
        px, all_real = {}, True
        for L in rec["legs"]:
            b = self._bar(L.occ, d, field) if L.occ else None
            if b is None and L.occ and self.lookup is not None and self.lookup.client is not None \
                    and self.lookup.fetched.get(L.occ, "") < d:
                self.lookup._ensure_bars([L.occ], date, min(L.expiry, date + pd.Timedelta(days=30)))
                b = self._bar(L.occ, d, field)
            if b is not None:
                px[id(L)] = b[0] / f
            else:
                all_real = False
                px[id(L)] = self._leg_model(L, spot, date, self.rate, vol) * L.ratio
        rec["marks"][d, field] = all_real and rec["real_entry"]
        v = self._combine(rec["legs"], px)
        if field == "vw":
            rec["last"] = v
        return v

    # ---------------------------------------------------------------- Deflow rules
    def iv_series(self, symbol) -> pd.Series:
        """Daily implied vol of the near-the-money call 20-50 days out, from the saved real bars (wide data)."""
        if not hasattr(self, "_iv"):
            self._iv = {}
        if symbol in self._iv:
            return self._iv[symbol]
        p = WIDE / f"spot_{symbol}.csv.gz"
        out = {}
        if p.exists():
            spot = pd.read_csv(p, index_col=0).iloc[:, 0]
            by_day: dict[str, list] = {}
            for e, chain in self.chains.get((symbol, "call"), {}).items():
                for k, occ in chain:
                    for d, b in self.bars.get(occ, {}).items():
                        by_day.setdefault(d, []).append((k, e, b))
            for d, rows in by_day.items():
                s0 = spot.get(d)
                if s0 is None:
                    continue
                best = None
                for k, e, b in rows:
                    dte = (pd.Timestamp(e) - pd.Timestamp(d)).days
                    if 20 <= dte <= 50 and b[3] >= MIN_VOLUME and b[2] > 0 and abs(k / s0 - 1) <= 0.03:
                        score = abs(k / s0 - 1)
                        if best is None or score < best[0]:
                            best = (score, k, dte, b[2])
                if best:
                    iv = implied_vol(best[3], float(s0), best[1], best[2] / 365.0, self.rate, "call")
                    if iv:
                        out[d] = iv
        s = pd.Series(out, dtype=float).sort_index()
        s.index = pd.to_datetime(s.index)
        self._iv[symbol] = s
        return s

    def _deflow_idea(self, symbol, idea, spot, day, vol, bt):
        """Deflow's filter and strikes: sell only when options are pricey; sold leg near delta 0.23."""
        from scipy.stats import norm
        ivs = self.iv_series(symbol)
        hist = ivs[ivs.index < day]          # known before today's open
        if len(hist) < 60:
            self._why("Deflow: not enough implied-vol history yet")
            return None
        iv = float(hist.iloc[-1])
        rv = vol / bt.iv_multiplier if bt.iv_multiplier else vol
        yr = hist[hist.index >= day - pd.Timedelta(days=365)]
        lo, hi = float(yr.min()), float(yr.max())
        rank = (iv - lo) / (hi - lo) if hi > lo else 0.0
        if iv < rv + DX["iv_over_rv"] or rank < DX["iv_rank"]:
            self._why("Deflow: options not pricey enough (skipped)")
            return None
        t = DX["dte"][2] / 365.0
        d1 = norm.ppf(1 - DX["delta"][2]) if idea.kind == "put" else norm.ppf(DX["delta"][2])
        # strike whose option has the target delta: put delta = N(d1) - 1, call delta = N(d1)
        k_short = spot * math.exp((self.rate + iv * iv / 2) * t - d1 * iv * math.sqrt(t))
        sgn = -1 if idea.kind == "put" else 1
        return replace(idea, short_strike_target=k_short, long_strike_target=k_short * (1 + sgn * WIDTH))


# -------------------------------------------------------------------- running and scoring

def _max_dip(s: pd.Series) -> float:
    return float((s / s.cummax() - 1).min()) if len(s) else 0.0


def _rebased(curve: pd.Series, start: str) -> pd.Series:
    c = curve[curve.index >= pd.Timestamp(start)]
    return c / c.iloc[0] * 100_000.0 if len(c) else c


def _quarters(curve: pd.Series, spy: pd.Series) -> dict:
    from .quarter_blocks import block, kind, quarters
    rows = []
    for q in quarters(spy.index):
        b = block(curve, q)
        if b:
            rows.append({"quarter": str(q), **kind(spy, q), **b})
    by = {}
    for k in ("flat", "smooth", "jumpy"):
        rk = [r for r in rows if r["kind"] == k]
        by[k] = {"blocks": len(rk), "won": sum(r["change"] > 0 for r in rk),
                 "change": round(sum(r["change"] for r in rk), 2)}
    return {"blocks": rows, "by_kind": by}


def _real_share(res, book, start) -> dict:
    tr = res["_trades"]
    if not len(tr):
        return {"trades": 0}
    tr = tr[pd.to_datetime(tr["entry_date"]) >= pd.Timestamp(start)]
    n = len(tr)
    entry = full = 0
    for _, t in tr.iterrows():
        rec = book.trades.get(t["occ"]) if isinstance(book, WideBook) else None
        if rec is None:
            ok_e = bool(str(t.get("occ") or ""))
            entry += ok_e
            full += ok_e
            continue
        if rec["real_entry"]:
            entry += 1
            d = pd.Timestamp(t["exit_date"]).strftime("%Y-%m-%d")
            field = "c" if t["reason"] in ("end of backtest", "daily loss guard") else "vw"
            full += bool(rec["marks"].get((d, field)))
    return {"trades": int(n), "entry_both_legs_real": int(entry), "entry_and_exit_real": int(full),
            "real_share": round(full / n, 4) if n else None}


def summarise(name, res, book, spy, start) -> dict:
    curve = res["_curve"]
    c = _rebased(curve, start)
    tr = res["_trades"]
    tr2 = tr[pd.to_datetime(tr["entry_date"]) >= pd.Timestamp(start)] if len(tr) else tr
    share = _real_share(res, book, start)
    return {
        "name": name,
        "profit": round(float(c.iloc[-1] - 100_000), 2),
        "return": round(float(c.iloc[-1] / 100_000 - 1), 5),
        "worst_dip": round(_max_dip(c), 5),
        "trades": int(len(tr2)),
        "win_rate": round(float((tr2["pnl"] > 0).mean()), 4) if len(tr2) else None,
        "exit_reasons": tr2["reason"].value_counts().to_dict() if len(tr2) else {},
        **share,
        "real": bool(share.get("real_share") is not None and share["real_share"] >= 0.9),
        "quarters": _quarters(c, spy),
        "curve": [[d.strftime("%Y-%m-%d"), round(float(v), 2)] for d, v in c.items()],
        "missing_reasons": dict(book.stats.get("no_real_reason", {})) if isinstance(book, WideBook) else {},
    }


def main(argv=None) -> dict:
    from .backtest import run_backtest
    from .config import BACKTEST, RISK, TRAIN_UNIVERSE, WATCHLIST
    from .strategy import CREDIT_PROFIT_TAKE, for_model
    from .data import load_prices
    from .models import get_model
    import os

    from .real_options import BAR_CACHE, AlpacaOptions, OptionBook, load_factors, raw_factors

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--structures", default=",".join(STRUCTURES))
    ap.add_argument("--source", default="auto")
    ap.add_argument("--no-base", action="store_true", help="skip re-running the versions as they trade now")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--offsets", default="0,2,5,10,15", help="start dates: trading days before the usual window")
    ap.add_argument("--fetch", action="store_true", help="download missing contracts (needs Alpaca keys; half rate)")
    a = ap.parse_args(argv)
    bt = BACKTEST                                  # same 3-year run as the version packs, so forecasts match
    start = bt.real_prices_from
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    allp = load_prices(universe, years=bt.years + bt.warmup_years, source=a.source)
    trade = {s: allp[s] for s in WATCHLIST}
    extra = {s: df for s, df in allp.items() if s not in WATCHLIST}
    if a.source != "synthetic":      # same earnings dates as the version packs' runs, so forecasts match
        from .events import prefetch_earnings
        prefetch_earnings(list(allp))
    keys = bool(os.environ.get("ALPACA_API_KEY") and os.environ.get("ALPACA_SECRET_KEY"))
    client = AlpacaOptions(pause=0.6) if (a.fetch and keys) else None   # half the free limit: the key is shared
    factors = load_factors() or (raw_factors(WATCHLIST, trade) if keys else {})
    lookup = OptionBook(factors, client=client, cache_dir=CACHE, bt=bt, start=start)
    if not (CACHE / "bars.csv.gz").exists():         # start from v9's saved real prices (data/real_options)
        seed = OptionBook(factors, client=None, cache_dir=BAR_CACHE, bt=bt, start=start)
        for occ, rows in seed.bars.items():
            lookup.bars.setdefault(occ, {}).update(rows)
        lookup.fetched = {**seed.fetched, **lookup.fetched}
        lookup.contract_cache = {**seed.contract_cache, **lookup.contract_cache}
    out = {"generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "real_from": start,
           "what": __doc__.split("\n\n")[1].strip(), "rules": {"width": WIDTH, "leg_slippage": LEG_SLIP,
           "min_volume": MIN_VOLUME, "calendar_near_days": CAL_NEAR, "calendar_gap_days": CAL_GAP, "deflow": DX},
           "wide_names": sorted(p.name[5:-7] for p in WIDE.glob("bars_*.csv.gz")), "lines": []}
    offsets = [int(x) for x in a.offsets.split(",") if x.strip()]

    def one(key, st, off):
        """One line from one start date: `off` trading days earlier than the usual 3-year window."""
        factory = get_model(key)
        bt_o = replace(bt, years=bt.years + off / 252)
        if st == "single":                        # the version as it trades now
            return run_backtest(trade, model_factory=factory, bt=bt_o, train_prices=extra, book=lookup), lookup
        book = WideBook(st, WATCHLIST, start=start, factors=factors, lookup=lookup)
        own = for_model(factory)
        risk, overlay = RISK, None
        if st == "credit":                        # usual credit-spread exits: keep half the premium, or 2x stop
            own = replace(own, profit_take_pct=CREDIT_PROFIT_TAKE, stop_loss_pct=None, credit_stop_multiple=2.0)
        elif st in ("credit_dx", "credit_iv"):    # Deflow's exits
            own = replace(own, profit_take_pct=None, stop_loss_pct=DX["stop"], credit_stop_multiple=None)
            risk, overlay = replace(RISK, close_before_expiry_days=DX["close_dte"]), DeflowExits(book)
        # slippage is charged on each leg by the book instead of on the net price
        return run_backtest(trade, model_factory=factory, strategy=own, risk=risk, bt=replace(bt_o, slippage_pct=0.0),
                            train_prices=extra, book=book, overlay=overlay), book

    res0 = None
    structures = ([] if a.no_base else ["single"]) + [x for x in a.structures.split(",") if x]
    for key in [k for k in a.models.split(",") if k]:
        v = MODELS.get(key, key)
        for st in structures:
            name = f"{v} as it trades now (single call or put)" if st == "single" else f"{v} as {STRUCTURES[st]}"
            starts = []
            for off in offsets:
                t0 = time.time()
                res, book = one(key, st, off)
                row = summarise(name, res, book, _spy(allp, res, start), start)
                lookup.save()                    # keep what was downloaded even if a later run fails
                starts.append({"offset_days": off, **{k: row.get(k) for k in
                               ("profit", "return", "worst_dip", "trades", "real_share", "entry_both_legs_real")}})
                print(json.dumps({"offset": off, **{k: row.get(k) for k in ("name", "profit", "worst_dip", "trades",
                      "entry_both_legs_real", "real_share", "missing_reasons")}}), f"{time.time()-t0:.0f}s", flush=True)
                if off == offsets[0]:
                    main_row, res0 = row, res0 or res
            profits = sorted(x["profit"] for x in starts)
            out["lines"].append({"id": f"{v}_{st}", "version": v, "structure": st, **main_row, "starts": starts,
                                 "profit_median": profits[len(profits) // 2], "profit_range": [profits[0], profits[-1]],
                                 "real": all(x["real_share"] is not None and x["real_share"] >= 0.9 for x in starts)})
            Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    if res0 is not None:
        spy = _spy(allp, res0, start)
        sc = spy / spy.iloc[0] * 100_000
        out["spy"] = {"profit": round(float(sc.iloc[-1] - 100_000), 2), "worst_dip": round(_max_dip(sc), 5),
                      "quarters": _quarters(sc, spy),
                      "curve": [[d.strftime("%Y-%m-%d"), round(float(x), 2)] for d, x in sc.items()]}
    lookup.save()
    out["downloads"] = {"api_calls": client.calls if client else 0, "errors": lookup.errors[:10],
                        "refused_from": lookup.refused_from}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return out


def _spy(allp, res, start) -> pd.Series:
    c = res["_curve"]
    px = allp["SPY"]["close"].reindex(c.index).ffill()
    return px[px.index >= pd.Timestamp(start)].astype(float)


if __name__ == "__main__":
    main()
