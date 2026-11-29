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


class StopCooldown(Overlay):
    """After a stock's option is stopped out at -50%, do not buy that stock again for `days` trading days.
    In the slow, calm rally of mid-2025 to early 2026 the champion bought the same stock again straight
    after each stop (AAPL five times in a row around New Year 2026, MSFT three times in August 2025)."""

    def __init__(self, days: int = 10):
        self.days, self.last_stop, self.skipped = days, {}, 0

    def on_close(self, t, i) -> None:
        if t.reason == "stop loss":
            self.last_stop[t.symbol] = i

    def adjust(self, i, day, fc):
        j = self.last_stop.get(fc.symbol)
        if j is not None and i - j < self.days:
            self.skipped += 1
            return None
        return fc


INDEX_CALL = {"structure": "single", "strike_offset_pct": 0.0, "target_dte": 45, "min_dte": 30, "max_dte": 60,
              "hold_days": 20, "stop_loss_pct": None, "profit_take_pct": None, "up_threshold": 0.5,
              "down_threshold": 0.5, "direction": "long_only", "max_premium_pct": 0.05, "size_by_confidence": False,
              "dd_brake_pct": None}


class IndexCalls(Overlay):
    """When the playbook says we usually LAG (a broad, calm rally: most big stocks above their 50-day average
    and market fear low), also hold one at-the-money call on an index fund, renewed every 20 trading days
    while those conditions last. It is the part of a steady rise the champion's stock picks tend to miss.
    Uses only the readings from yesterday's close."""

    def __init__(self, symbol: str = "QQQ", risk: float = 0.02, breadth_min: float = 0.6, vix_max: float = 20.0,
                 stop: float | None = None, inner=None):
        self.symbol, self.risk, self.breadth_min, self.vix_max, self.stop = symbol, risk, breadth_min, vix_max, stop
        self.inner = inner            # optional second overlay (e.g. StopCooldown) applied to the champion's trades
        self.last, self.tickets = -10**9, 0

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        if self.inner is not None:
            self.inner.setup(strategy, data)
        self.params, problems = resolve({**INDEX_CALL, "risk_per_trade_pct": self.risk, "stop_loss_pct": self.stop},
                                        base=strategy)
        if problems:
            raise ValueError(problems)
        cols = [c for c in ("mk_breadth", "mk_vix") if c in data]
        self.read = data.groupby("date")[cols].first() if cols else pd.DataFrame()

    def on_close(self, t, i) -> None:
        if self.inner is not None and hasattr(self.inner, "on_close"):
            self.inner.on_close(t, i)

    def adjust(self, i, day, fc):
        return self.inner.adjust(i, day, fc) if self.inner is not None else fc

    def calm_broad_rally(self, d) -> bool:
        if self.read.empty or d not in self.read.index:
            return False
        r = self.read.loc[d]
        b, v = r.get("mk_breadth"), r.get("mk_vix")
        if b is None or pd.isna(b) or b < self.breadth_min:
            return False
        return self.vix_max is None or (v is not None and not pd.isna(v) and v < self.vix_max)

    def extra(self, i, day, forecasts) -> list:
        if not forecasts or i - self.last < self.params.hold_days:
            return []
        d = forecasts[0].date
        if not self.calm_broad_rally(d):
            return []
        self.last, self.tickets = i, self.tickets + 1
        return [(Forecast(self.symbol, d, 0.99), self.params)]


class _Rows(Overlay):
    """Keeps yesterday's feature row per (date, symbol), so adjust() can look at the stock itself."""

    def observe(self, i, day, forecasts, rows) -> None:
        super().observe(i, day, forecasts, rows)
        self.rows = {(fc.date, fc.symbol): row for fc, (_, row) in zip(forecasts, rows.iterrows())}

    def row(self, fc):
        return getattr(self, "rows", {}).get((fc.date, fc.symbol))


class TrendCheck(_Rows):
    """Only buy a call when the stock itself is rising: its price is above its own 50-day average
    (puts the other way round). Without it the champion bought calls on Apple four times as it slid in early
    2024 and five times around New Year 2026, and each was stopped out."""

    def __init__(self, margin: float = 0.0):
        self.margin, self.skipped = margin, 0

    def adjust(self, i, day, fc):
        r = self.row(fc)
        g = None if r is None else r.get("gap_sma50")
        if g is None or pd.isna(g) or abs(fc.p_up - 0.5) < 1e-9:
            return fc
        if (fc.p_up > 0.5 and g < -self.margin) or (fc.p_up < 0.5 and g > self.margin):
            self.skipped += 1
            return None
        return fc


class StopStreak(Overlay):
    """After `n` stop-losses in a row on the same stock, leave that stock alone for `days` trading days.
    A single stop does not pause it (the dip-buy straight after a stop often wins); a streak does."""

    def __init__(self, n: int = 2, days: int = 10, quiet_only: bool = False):
        self.n, self.days, self.streak, self.paused_at, self.skipped = n, days, {}, {}, 0
        self.quiet_only, self.quiet = quiet_only, None

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        if self.quiet_only:
            self.quiet = quiet_days(data)

    def on_close(self, t, i) -> None:
        if getattr(t, "style", "") == "extra":
            return
        if t.reason == "stop loss":
            self.streak[t.symbol] = self.streak.get(t.symbol, 0) + 1
            if self.streak[t.symbol] >= self.n:
                self.paused_at[t.symbol], self.streak[t.symbol] = i, 0
        else:
            self.streak[t.symbol] = 0

    def adjust(self, i, day, fc):
        j = self.paused_at.get(fc.symbol)
        if j is not None and i - j < self.days:
            if self.quiet is not None and not bool(self.quiet.get(pd.Timestamp(fc.date), False)):
                return fc        # quiet_only: after a sell-off the dip-buy is the trade we want
            self.skipped += 1
            return None
        return fc


class SelfCheck(_Rows):
    """Skip a stock while the champion's own recent up-or-down calls on it are mostly wrong: under `min_right`
    of its last `window` calls whose outcome is already known. From late 2025 to March 2026 its calls on Apple
    and Microsoft were right only about a third of the time."""

    def __init__(self, window: int = 20, min_right: float = 0.45, min_known: int = 10):
        self.window, self.min_right, self.min_known = window, min_right, min_known
        self.pending, self.known, self.skipped = [], {}, 0

    def observe(self, i, day, forecasts, rows) -> None:
        super().observe(i, day, forecasts, rows)
        still = []
        for d, sym, right in self.pending:
            if d <= day:
                self.known.setdefault(sym, []).append(right)
            else:
                still.append((d, sym, right))
        self.pending = still
        for fc, (_, row) in zip(forecasts, rows.iterrows()):
            y, ld = row.get("y"), row.get("label_date")
            if abs(fc.p_up - 0.5) < 1e-9 or y is None or pd.isna(y) or ld is None or pd.isna(ld):
                continue
            self.pending.append((pd.Timestamp(ld), fc.symbol, int((fc.p_up >= 0.5) == bool(y))))

    def adjust(self, i, day, fc):
        last = self.known.get(fc.symbol, [])[-self.window:]
        if len(last) >= self.min_known and np.mean(last) < self.min_right:
            self.skipped += 1
            return None
        return fc


class IdleIndexCall(IndexCalls):
    """Like IndexCalls, but only when none of the champion's own trades is open: puts money to work in
    calm, broad rallies the champion sits out (all of June 2025, late Oct to late Nov 2025)."""

    def extra(self, i, day, forecasts) -> list:
        if any(getattr(t, "style", "") != "extra" for t in getattr(self, "open_trades", [])):
            return []
        return super().extra(i, day, forecasts)


class Chain(Overlay):
    """Several overlays at once: each one's adjust() in turn, and all their extra trades."""

    def __init__(self, *parts):
        self.parts = parts
        self.trade_extra = tuple(x for o in parts for x in getattr(o, "trade_extra", ()))

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        for o in self.parts:
            o.setup(strategy, data)

    def observe(self, i, day, forecasts, rows) -> None:
        for o in self.parts:
            o.observe(i, day, forecasts, rows)

    def on_close(self, t, i) -> None:
        for o in self.parts:
            if hasattr(o, "on_close"):
                o.on_close(t, i)

    def adjust(self, i, day, fc):
        for o in self.parts:
            fc = o.adjust(i, day, fc)
            if fc is None:
                return None
        return fc

    def extra(self, i, day, forecasts) -> list:
        out = []
        for o in self.parts:
            o.open_trades = getattr(self, "open_trades", [])
            out += o.extra(i, day, forecasts)
        return out

    @property
    def skipped(self):
        return sum(getattr(o, "skipped", 0) for o in self.parts)

    @property
    def tickets(self):
        return sum(getattr(o, "tickets", 0) for o in self.parts)


QUIET = {"sma_days": 50, "up_days": 20, "vol_days": 20, "max_vol": 0.15}


def quiet_days(data: pd.DataFrame, symbol: str = "SPY", max_vol: float = QUIET["max_vol"]) -> pd.Series:
    """A "quiet" day (agreed definition, Nov 2026): the S&P (SPY) is above its 50-day average, higher than 20
    trading days ago, and its daily moves over the last 20 days work out at under `max_vol` a year (15% is
    roughly the VIX under 18-20). Known at that day's close."""
    g = data[data["symbol"] == symbol].sort_values("date").set_index("date")["close"].astype(float)
    if g.empty:
        return pd.Series(dtype=bool)
    vol = g.pct_change().rolling(QUIET["vol_days"]).std() * np.sqrt(252)
    return (g > g.rolling(QUIET["sma_days"]).mean()) & (g > g.shift(QUIET["up_days"])) & (vol < max_vol)


class QuietSectors(Overlay):
    """Also trade the sector funds in `symbols` (energy, banks, health care), but only on quiet days, when the
    champion's five tech names usually lag a steady rise led elsewhere. Same strategy and risk per trade."""

    def __init__(self, symbols=("XLE", "XLF", "XLV"), max_vol: float = QUIET["max_vol"], always: bool = False):
        self.trade_extra, self.max_vol, self.always, self.skipped = tuple(symbols), max_vol, always, 0

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        self.quiet = quiet_days(data, max_vol=self.max_vol)

    def adjust(self, i, day, fc):
        if fc.symbol in self.trade_extra and not self.always and not bool(self.quiet.get(pd.Timestamp(fc.date), False)):
            self.skipped += 1
            return None
        return fc


class QuietSectorsSized(QuietSectors):
    """QuietSectors, but the sector-fund trades use their own, smaller bet (`risk` of the account), at most
    one open per fund, so they cannot deepen a dip as much as full-size trades."""

    def __init__(self, risk: float = 0.01, **kw):
        super().__init__(**kw)
        self.risk, self.tickets = risk, 0

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        self.params, problems = resolve({"risk_per_trade_pct": self.risk}, base=strategy)
        if problems:
            raise ValueError(problems)

    def adjust(self, i, day, fc):
        return None if fc.symbol in self.trade_extra else fc

    def extra(self, i, day, forecasts) -> list:
        held = {t.symbol for t in getattr(self, "open_trades", [])}
        out = []
        for fc in forecasts:
            if (fc.symbol in self.trade_extra and fc.symbol not in held and fc.p_up >= self.base.up_threshold
                    and bool(self.quiet.get(pd.Timestamp(fc.date), False))):
                out.append((fc, self.params))
                self.tickets += 1
        return out


def quiet_switch(data: pd.DataFrame, off_days: int = 3) -> pd.Series:
    """The quiet-period switch, as it would run each evening: ON the first quiet day, OFF only after
    `off_days` non-quiet days in a row (so one wobbly day does not cause a costly round trip)."""
    raw = quiet_days(data)
    state, run, out = False, 0, []
    for x in raw.fillna(False):
        if x:
            state, run = True, 0
        else:
            run += 1
            if run >= off_days:
                state = False
        out.append(state)
    return pd.Series(out, index=raw.index, dtype=bool)


HOLD_CALL = {"structure": "single", "strike_offset_pct": -0.05, "target_dte": 60, "min_dte": 45, "max_dte": 90,
             "hold_days": 40, "stop_loss_pct": None, "profit_take_pct": None, "up_threshold": 0.5,
             "down_threshold": 0.5, "direction": "long_only", "max_premium_pct": 0.15, "size_by_confidence": False,
             "dd_brake_pct": None}


class QuietIndexHold(Overlay):
    """The quiet-period strategy: while the quiet switch is ON, hold `n` deep in-the-money S&P (SPY) calls
    (5% below the price, about 2 months to expiry), each risking `risk` of the account. Deep in-the-money
    calls move almost one-for-one with the S&P and carry little time value ("rent"), unlike the at-the-money
    and out-of-the-money calls that lost money in calm rallies. Sold when the switch goes OFF.
    `v8_off`: v8 opens no new trades while the switch is ON (a full hand-over); otherwise both run."""

    def __init__(self, symbol: str = "SPY", n: int = 3, risk: float = 0.05, v8_off: bool = False,
                 offset: float = -0.05, stop: float | None = None):
        self.symbol, self.n, self.risk, self.v8_off, self.offset = symbol, n, risk, v8_off, offset
        self.stop = stop            # sell all the S&P calls once the S&P closes this far below its high since the
        self.stopped = False        # first one was bought; no new ones until the switch goes OFF and ON again
        self.tickets = self.skipped = self.stops = 0
        self.last_entry = -10**9

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        self.on = quiet_switch(data)
        g = data[data["symbol"] == self.symbol].sort_values("date")
        self.px = pd.Series(g["close"].astype(float).values, index=pd.DatetimeIndex(g["date"]))
        self.held_from = None
        self.params, problems = resolve({**HOLD_CALL, "strike_offset_pct": self.offset, "risk_per_trade_pct": self.risk},
                                        base=strategy)
        if problems:
            raise ValueError(problems)

    def _on(self, d) -> bool:
        s = self.on.loc[:pd.Timestamp(d)]
        return bool(s.iloc[-1]) if len(s) else False

    def should_exit(self, t, i, day) -> bool:
        if getattr(t, "style", "") != "extra" or t.symbol != self.symbol:
            return False
        s = self.on.loc[:pd.Timestamp(day) - pd.Timedelta(days=1)]   # last evening's reading
        if not (bool(s.iloc[-1]) if len(s) else False):
            return True
        if self.stop is not None:
            start = self.held_from or pd.Timestamp(t.entry_date)
            px = self.px.loc[start:pd.Timestamp(day) - pd.Timedelta(days=1)]
            if len(px) and px.iloc[-1] < px.max() * (1 - self.stop):
                if not self.stopped:
                    self.stops += 1
                self.stopped = True
                return True
        return False

    def adjust(self, i, day, fc):
        if self.v8_off and self._on(fc.date):
            self.skipped += 1
            return None
        return fc

    def extra(self, i, day, forecasts) -> list:
        if not forecasts or not self._on(forecasts[0].date):
            self.stopped, self.held_from = False, None       # the switch is OFF: a stop is forgotten
            return []
        mine = [t for t in getattr(self, "open_trades", []) if getattr(t, "style", "") == "extra" and t.symbol == self.symbol]
        if not mine:
            self.held_from = None
        if self.stopped:
            return []
        if self.held_from is None and len(mine) < self.n and i - self.last_entry >= 10:
            self.held_from = pd.Timestamp(forecasts[0].date)
        if len(mine) >= self.n or i - self.last_entry < 10:         # build up one call every 2 weeks
            return []
        self.last_entry, self.tickets = i, self.tickets + 1
        return [(Forecast(self.symbol, forecasts[0].date, 0.99), self.params)]


# Wider stock lists (Nov 29): the contest does not limit symbols, so test trading more big, heavily traded names.
# Lists only add names with long price histories and very busy option markets.
WIDE_ADD_10 = ("AMZN", "GOOGL", "META", "AMD", "AVGO", "TSLA")            # already in the training list
WIDE_ADD_15 = WIDE_ADD_10 + ("JPM", "NFLX", "COST", "ORCL", "IWM")         # already in the training list
WIDE_ADD_20 = WIDE_ADD_15 + ("BAC", "INTC", "MU", "XOM", "BA")             # new names
WIDE_ADD_30 = WIDE_ADD_20 + ("C", "DIS", "WMT", "CSCO", "PFE", "UNH", "V", "CRM", "GE", "T")
WIDE_LIQUID = WIDE_ADD_10 + ("NFLX", "ORCL", "IWM")   # the 15 minus JPM and Costco (widest buy-sell gaps, liquidity check 29 Nov)
# Kirsten's rule (29 Nov): only names whose options are as cheap to trade as Apple's and Microsoft's or cheaper
# (median buy-sell gap at most ~12.7% on the liquidity check of 29 Nov). LIQ11 needs no new training names.
WIDE_LIQ11 = ("AMZN", "GOOGL", "META", "AVGO", "TSLA", "ORCL", "IWM")
WIDE_LIQ13 = WIDE_LIQ11 + ("UNH", "MU")
WIDE_NEW = tuple(s for s in WIDE_ADD_30 if s not in WIDE_ADD_15)           # not in TRAIN_UNIVERSE: loaded only for these tests


class WiderList(Overlay):
    """Trade more symbols with the current version's own rules and bet size. The usual limits still apply
    (at most 10 open, 25% of the account at risk, 5 new trades a day); when more ideas come up than fit, the
    most confident ones go first, as always. learn_only=True: learn from the extra names but trade only the
    usual ones (a control that shows how much of any change comes from the wider training data alone)."""

    def __init__(self, symbols, learn_only: bool = False):
        self.learn_extra = tuple(symbols)
        self.trade_extra = () if learn_only else tuple(symbols)
        self.when, self.skipped = None, 0


class WiderListWhen(WiderList):
    """WiderList, but the extra names are traded only while the whole market is healthy, known at the close:
    when="spy200": the S&P (SPY) is above its 200-day average; when="breadth50": at least half of the big
    names are above their own 50-day average. The usual names trade exactly as before. Aimed only at the
    stretches where the wider lists lost most (the 2022 fall, sharp sell-offs)."""

    def __init__(self, symbols, when: str = "spy200"):
        super().__init__(symbols)
        self.when = when

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        if self.when == "spy200":
            g = data[data["symbol"] == "SPY"].sort_values("date").set_index("date")["close"].astype(float)
            self.ok = g > g.rolling(200).mean()
        else:
            b = data.groupby("date")["mk_breadth"].first() if "mk_breadth" in data else pd.Series(dtype=float)
            self.ok = b >= 0.5

    def adjust(self, i, day, fc):
        if fc.symbol in self.trade_extra and not bool(self.ok.get(pd.Timestamp(fc.date), False)):
            self.skipped += 1
            return None
        return fc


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
    "cooldown10": ("No re-buying a stock for 10 trading days after it was stopped out", lambda: StopCooldown(10)),
    "cooldown20": ("No re-buying a stock for 20 trading days after it was stopped out", lambda: StopCooldown(20)),
    "index_qqq": ("Plus a QQQ call (2%) whenever the rally is broad and calm (breadth over 60%, VIX under 20)",
                  lambda: IndexCalls("QQQ")),
    "index_spy": ("Plus an S&P (SPY) call (2%) whenever the rally is broad and calm", lambda: IndexCalls("SPY")),
    "index_qqq_70": ("Plus a QQQ call (2%) only in very broad calm rallies (breadth over 70%, VIX under 18)",
                     lambda: IndexCalls("QQQ", breadth_min=0.7, vix_max=18.0)),
    "index_qqq_cool": ("QQQ call in broad calm rallies + no re-buying for 10 days after a stop",
                       lambda: IndexCalls("QQQ", inner=StopCooldown(10))),
    # fixes for the weak stretches (Jan-Apr 2024, Jun 2025-Mar 2026)
    "trend50": ("Only buy a call when the stock is above its own 50-day average", lambda: TrendCheck()),
    "trend50_2": ("Only buy a call unless the stock is more than 2% below its 50-day average", lambda: TrendCheck(0.02)),
    "streak2": ("Leave a stock alone for 10 trading days after 2 stop-losses in a row on it", lambda: StopStreak(2, 10)),
    "streak2_5": ("Leave a stock alone for 5 trading days after 2 stop-losses in a row on it", lambda: StopStreak(2, 5)),
    "selfcheck": ("Skip a stock while under 45% of the last 20 up-or-down calls on it were right", lambda: SelfCheck()),
    "selfcheck40": ("Skip a stock while under 40% of the last 20 up-or-down calls on it were right", lambda: SelfCheck(min_right=0.40)),
    "idle_spy": ("An S&P (SPY) call (2%) in broad, calm rallies, only when nothing else is open", lambda: IdleIndexCall("SPY")),
    "idle_qqq": ("A QQQ call (2%) in broad, calm rallies, only when nothing else is open", lambda: IdleIndexCall("QQQ")),
    "fix_trend_streak": ("Trend check + pause after 2 stops in a row", lambda: Chain(TrendCheck(), StopStreak(2, 10))),
    "fix_trend_idle": ("Trend check + S&P call when idle in calm rallies", lambda: Chain(TrendCheck(), IdleIndexCall("SPY"))),
    "fix_all": ("Trend check + pause after 2 stops + self-check + S&P call when idle",
                lambda: Chain(TrendCheck(), StopStreak(2, 10), SelfCheck(), IdleIndexCall("SPY"))),
    "sectors_quiet": ("Also trade the energy, banks and health-care funds (XLE, XLF, XLV), on quiet days only",
                      lambda: QuietSectors()),
    "sectors_quiet12": ("Also trade XLE, XLF and XLV on the calmest quiet days only (daily moves under 12% a year)",
                        lambda: QuietSectors(max_vol=0.12)),
    "sectors_always": ("Also trade XLE, XLF and XLV on every day (for comparison)", lambda: QuietSectors(always=True)),
    "fix_streak_idleqqq": ("Pause 5 days after 2 stops in a row + QQQ call when idle in calm rallies",
                           lambda: Chain(StopStreak(2, 5), IdleIndexCall("QQQ"))),
    "fix_streak_qqq70": ("Pause 5 days after 2 stops in a row + QQQ call in very broad calm rallies",
                         lambda: Chain(StopStreak(2, 5), IndexCalls("QQQ", breadth_min=0.7, vix_max=18.0))),
    # round 2: tuning the near-misses (Nov 29)
    "fix_s3_qqq70": ("Pause 5 days after 3 stops in a row + QQQ call in very broad calm rallies",
                     lambda: Chain(StopStreak(3, 5), IndexCalls("QQQ", breadth_min=0.7, vix_max=18.0))),
    "fix_s23_qqq70": ("Pause 3 days after 2 stops in a row + QQQ call in very broad calm rallies",
                      lambda: Chain(StopStreak(2, 3), IndexCalls("QQQ", breadth_min=0.7, vix_max=18.0))),
    "fix_sq_qqq70": ("Pause 5 days after 2 stops in a row, on quiet days only + QQQ call in very broad calm rallies",
                     lambda: Chain(StopStreak(2, 5, quiet_only=True), IndexCalls("QQQ", breadth_min=0.7, vix_max=18.0))),
    "fix_sq10_qqq70": ("Pause 10 days after 2 stops in a row, on quiet days only + QQQ call in very broad calm rallies",
                       lambda: Chain(StopStreak(2, 10, quiet_only=True), IndexCalls("QQQ", breadth_min=0.7, vix_max=18.0))),
    "sectors_quiet_1pct": ("Also trade XLE, XLF and XLV on quiet days only, with smaller 1% bets",
                           lambda: QuietSectorsSized(0.01)),
    "sectors_quiet_1pct_qqq70": ("Sector funds on quiet days (1% bets) + QQQ call in very broad calm rallies",
                                 lambda: Chain(QuietSectorsSized(0.01), IndexCalls("QQQ", breadth_min=0.7, vix_max=18.0))),
    # quiet-period strategy and hand-over (Nov 29)
    "quiet_hold3": ("v8 + hold 3 deep in-the-money S&P calls (5% each) while the quiet switch is on",
                    lambda: QuietIndexHold(n=3)),
    "quiet_hold2": ("v8 + hold 2 deep in-the-money S&P calls (5% each) while the quiet switch is on",
                    lambda: QuietIndexHold(n=2)),
    "quiet_hold4": ("v8 + hold 4 deep in-the-money S&P calls (5% each) while the quiet switch is on",
                    lambda: QuietIndexHold(n=4)),
    "quiet_switch3": ("Switch: deep in-the-money S&P calls (3 x 5%) in quiet periods, v8 the rest of the time",
                      lambda: QuietIndexHold(n=3, v8_off=True)),
    "quiet_switch4": ("Switch: deep in-the-money S&P calls (4 x 5%) in quiet periods, v8 the rest of the time",
                      lambda: QuietIndexHold(n=4, v8_off=True)),
    "quiet_hold3_qqq": ("v8 + hold 3 deep in-the-money QQQ calls (5% each) while the quiet switch is on",
                        lambda: QuietIndexHold(symbol="QQQ", n=3)),
    # round 3: the hold lost only when a quiet stretch turned into an S&P fall, so sell early on a fall
    "quiet_hold3_stop2": ("v8 + 3 deep in-the-money S&P calls while quiet, all sold if the S&P falls 2% from its high",
                          lambda: QuietIndexHold(n=3, stop=0.02)),
    "quiet_hold3_stop3": ("v8 + 3 deep in-the-money S&P calls while quiet, all sold if the S&P falls 3% from its high",
                          lambda: QuietIndexHold(n=3, stop=0.03)),
    "quiet_hold4_stop3": ("v8 + 4 deep in-the-money S&P calls while quiet, all sold if the S&P falls 3% from its high",
                          lambda: QuietIndexHold(n=4, stop=0.03)),
    "quiet_hold2_stop3": ("v8 + 2 deep in-the-money S&P calls while quiet, all sold if the S&P falls 3% from its high",
                          lambda: QuietIndexHold(n=2, stop=0.03)),
    "quiet_hold3_r3_stop3": ("v8 + 3 deep in-the-money S&P calls (3% each) while quiet, sold on a 3% S&P fall",
                             lambda: QuietIndexHold(n=3, risk=0.03, stop=0.03)),
    "fix_qqq70_trend": ("QQQ call in very broad calm rallies + trend check",
                        lambda: Chain(TrendCheck(), IndexCalls("QQQ", breadth_min=0.7, vix_max=18.0))),
    # wider stock lists (Nov 29)
    "wide10": ("Trade 10 names: + Amazon, Google, Meta, AMD, Broadcom, Tesla", lambda: WiderList(WIDE_ADD_10)),
    "wide15": ("Trade 15 names: the 10 + JPMorgan, Netflix, Costco, Oracle, small-company fund (IWM)",
               lambda: WiderList(WIDE_ADD_15)),
    "wide20": ("Trade 20 names: the 15 + Bank of America, Intel, Micron, Exxon, Boeing", lambda: WiderList(WIDE_ADD_20)),
    "wide30": ("Trade 30 names: the 20 + Citi, Disney, Walmart, Cisco, Pfizer, UnitedHealth, Visa, Salesforce, GE, AT&T",
               lambda: WiderList(WIDE_ADD_30)),
    "wide13liq": ("Trade 13 names: the 15 without JPMorgan and Costco (their options are the costliest to trade)",
                  lambda: WiderList(WIDE_LIQUID)),
    "wide10_spy200": ("10 names, the extra 6 only while the S&P is above its 200-day average",
                      lambda: WiderListWhen(WIDE_ADD_10, "spy200")),
    "wide15_spy200": ("15 names, the extra 11 only while the S&P is above its 200-day average",
                      lambda: WiderListWhen(WIDE_ADD_15, "spy200")),
    "wide20_spy200": ("20 names, the extra 16 only while the S&P is above its 200-day average",
                      lambda: WiderListWhen(WIDE_ADD_20, "spy200")),
    "wide10_br50": ("10 names, the extra 6 only while at least half the big names are above their 50-day average",
                    lambda: WiderListWhen(WIDE_ADD_10, "breadth50")),
    "wide15_br50": ("15 names, the extra 11 only while at least half the big names are above their 50-day average",
                    lambda: WiderListWhen(WIDE_ADD_15, "breadth50")),
    "liq11": ("11 names with cheap options: + Amazon, Google, Meta, Broadcom, Tesla, Oracle, IWM", lambda: WiderList(WIDE_LIQ11)),
    "liq13": ("13 names with cheap options: the 11 + UnitedHealth, Micron", lambda: WiderList(WIDE_LIQ13)),
    "liq11_spy200": ("11 cheap-option names, the extra 7 only while the S&P is above its 200-day average",
                     lambda: WiderListWhen(WIDE_LIQ11, "spy200")),
    "liq13_spy200": ("13 cheap-option names, the extra 9 only while the S&P is above its 200-day average",
                     lambda: WiderListWhen(WIDE_LIQ13, "spy200")),
    "learn30": ("Learn from all 30 names but trade only the usual ones (control)",
                lambda: WiderList(WIDE_ADD_30, learn_only=True)),
}


def make(name: str) -> Overlay:
    return OVERLAYS[name][1]()


def counts(o: Overlay) -> dict:
    return {k: getattr(o, k) for k in ("skipped", "flipped", "tickets") if hasattr(o, k)}
