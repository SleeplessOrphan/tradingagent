"""Overlays on the champion (research, backtested through the same gate; nothing here is traded yet).

WorstSelf ("trade against our own worst self"): a small logistic regression that learns, from the
champion's own past forecasts whose outcome is already known, when the champion tends to be WRONG
(how sure it was, its direction, market fear, breadth, volatility, trend, and its recent error streak).
When it thinks a call is likely wrong, the trade is skipped (or, in the flip variant, reversed).

EarningsTickets ("earnings lottery tickets"): just before a company's scheduled earnings (dates known in
advance; funds have none), buy one small, cheap out-of-the-money option in the champion's direction,
risking 0.5-1% of the account, and hold it for a few days. Either on top of the champion's trades or alone.

The backtest calls: setup(strategy, data), observe(i, day, forecasts, rows), adjust(i, day, fc) and
extra(i, day, forecasts) (see agent/backtest.py). Everything uses only information known on the day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import Forecast
from .strategy import resolve

META_INPUTS = ["mk_vix", "mk_vix_term", "mk_breadth", "vol_20", "gap_sma50", "ret_20"]


class Overlay:
    only_extra = False                # True: the champion's normal trades are not placed

    def setup(self, strategy, data) -> None:
        self.base = strategy

    def observe(self, i, day, forecasts, rows) -> None:
        pass

    def adjust(self, i, day, fc):
        return fc

    def extra(self, i, day, forecasts) -> list:
        return []


class WorstSelf(Overlay):
    def __init__(self, skip_above: float = 0.6, flip_above: float | None = None, min_samples: int = 150):
        self.skip_above, self.flip_above, self.min_samples = skip_above, flip_above, min_samples
        self.pending: list[dict] = []     # forecasts whose outcome is not known yet
        self.known: list[dict] = []       # forecasts with a known outcome (label_date <= today)
        self.now: dict = {}               # (date, symbol) -> features of today's forecasts
        self.clf, self.fit_at = None, -10**9
        self.skipped = self.flipped = 0

    def _resolve(self, day) -> None:
        still = []
        for r in self.pending:
            (self.known if pd.Timestamp(r["label_date"]) <= day else still).append(r)
        self.pending = still

    def _x(self, r) -> list[float]:
        return [abs(r["p_up"] - 0.5), 1.0 if r["p_up"] >= 0.5 else -1.0, r["recent_err"]] + [r[c] for c in META_INPUTS]

    def observe(self, i, day, forecasts, rows) -> None:
        self._resolve(day)
        last = self.known[-20:]
        recent_err = float(np.mean([k["wrong"] for k in last])) if last else np.nan
        self.now = {}
        for fc, (_, row) in zip(forecasts, rows.iterrows()):
            if abs(fc.p_up - 0.5) < 1e-9:     # the champion stands aside on this symbol
                continue
            r = {"p_up": float(fc.p_up), "recent_err": recent_err, "label_date": row.get("label_date"),
                 **{c: float(row[c]) if c in row and pd.notna(row[c]) else np.nan for c in META_INPUTS}}
            y = row.get("y")
            if pd.notna(y) and pd.notna(r["label_date"]):
                r["wrong"] = int((fc.p_up >= 0.5) != bool(y))
                self.pending.append(r)
            self.now[(fc.date, fc.symbol)] = r

    def _fit(self):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if len(self.known) < self.min_samples or len({k["wrong"] for k in self.known}) < 2:
            return None
        X = np.array([self._x(k) for k in self.known], float)
        y = np.array([k["wrong"] for k in self.known])
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             LogisticRegression(C=0.2, max_iter=2000)).fit(X, y)

    def adjust(self, i, day, fc):
        if i - self.fit_at >= 21:
            self.fit_at, self.clf = i, self._fit()
        r = self.now.get((fc.date, fc.symbol))
        if self.clf is None or r is None:
            return fc
        p_wrong = float(self.clf.predict_proba(np.array([self._x(r)], float))[0, 1])
        if self.flip_above is not None and p_wrong > self.flip_above:
            self.flipped += 1
            return Forecast(fc.symbol, fc.date, 1.0 - fc.p_up)
        if p_wrong > self.skip_above:
            self.skipped += 1
            return None
        return fc


TICKET = {"structure": "single", "strike_offset_pct": 0.05, "target_dte": 10, "min_dte": 5, "max_dte": 20,
          "hold_days": 3, "stop_loss_pct": None, "profit_take_pct": None, "up_threshold": 0.5,
          "down_threshold": 0.5, "direction": "both", "max_premium_pct": 0.05, "size_by_confidence": False,
          "dd_brake_pct": None}


EARNINGS_MOVE = 0.05   # assumed earnings-day move when a stock has no history yet


class EarningsTickets(Overlay):
    def __init__(self, risk: float = 0.0075, days_before: int = 1, only: bool = False):
        self.risk, self.days_before, self.only_extra = risk, days_before, only
        self.bought: set = set()
        self.tickets = 0

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        self.params, problems = resolve({**TICKET, "risk_per_trade_pct": self.risk}, base=strategy)
        if problems:
            raise ValueError(problems)
        self.rows, self.moves = {}, {}
        if "ev_days_to_earnings" in data:
            d = data.dropna(subset=["ev_days_to_earnings"])
            self.rows = {(r.date, r.symbol): float(r.ev_days_to_earnings) for r in d[["date", "symbol", "ev_days_to_earnings"]].itertuples()}
            for sym, g in data.sort_values("date").groupby("symbol"):   # each past earnings day's price move
                c, e = g["close"].astype(float).values, g["ev_days_to_earnings"].values
                dates = list(g["date"])
                self.moves[sym] = [(dates[t], max(abs(c[t] / c[t - 1] - 1), abs(c[t + 1] / c[t] - 1)))
                                   for t in range(1, len(c) - 1) if e[t] == 0]

    def entry_vol(self, fc, vol: float, dte: int) -> float:
        """Real options are dear just before earnings: the market prices in the expected jump. Add the stock's
        typical earnings-day move (average of its last 8, known by then; 5% if none) to the volatility used
        for the entry price. The exit, after the announcement, uses normal volatility again (the "IV crush")."""
        past = [m for d, m in self.moves.get(fc.symbol, []) if d < pd.Timestamp(fc.date)][-8:]
        move = float(np.mean(past)) if past else EARNINGS_MOVE
        return float(np.sqrt(vol ** 2 + move ** 2 * 365.0 / max(dte, 1)))

    def extra(self, i, day, forecasts) -> list:
        """Forecasts from yesterday's close whose symbol reports earnings within `days_before` trading days."""
        out = []
        for fc in forecasts:
            left = self.rows.get((fc.date, fc.symbol))
            if left is None or not (0 <= left <= self.days_before) or abs(fc.p_up - 0.5) < 1e-9:
                continue
            key = (fc.symbol, (pd.Timestamp(fc.date) + pd.offsets.BDay(int(left))).date())
            if key in self.bought:
                continue
            self.bought.add(key)
            self.tickets += 1
            out.append((fc, self.params))
        return out


OVERLAYS: dict[str, tuple] = {
    "worst_skip60": ("Skip trades a small model expects the current version to get wrong (over 60% likely)",
                     lambda: WorstSelf(skip_above=0.6)),
    "worst_skip55": ("Skip trades the small model thinks are more likely wrong than right (over 55%)",
                     lambda: WorstSelf(skip_above=0.55)),
    "worst_flip": ("Skip when 55-65% likely wrong, trade the opposite way when over 65%",
                   lambda: WorstSelf(skip_above=0.55, flip_above=0.65)),
    "earn_075": ("Current version + earnings lottery tickets (0.75% each)", lambda: EarningsTickets(0.0075)),
    "earn_1": ("Current version + earnings lottery tickets (1% each, bought 2 days before)",
               lambda: EarningsTickets(0.01, days_before=2)),
    "earn_only": ("Earnings lottery tickets only (1% each)", lambda: EarningsTickets(0.01, days_before=2, only=True)),
}


def make(name: str) -> Overlay:
    return OVERLAYS[name][1]()


def counts(o: Overlay) -> dict:
    return {k: getattr(o, k) for k in ("skipped", "flipped", "tickets") if hasattr(o, k)}
