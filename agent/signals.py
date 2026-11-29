"""Unusual public signals bolted onto the champion (research only; nothing here is traded).

Kirsten (29 Nov 2026): "push it as hard as possible within the bounds of the competition. Nothing is off the
table". Each signal below is a public, legal piece of information, and each is used only from the moment it
became public (the filing date, the day's close, the end of the week), never from the moment the thing happened.

Every add-on does one of three things to the champion's own trades, or adds its own:
  skip   - the champion's trade is not placed
  boost  - the champion's trade is placed at `mult` times its usual size (still inside the 5% contest limit)
  extra  - a separate trade of its own (an at-the-money call, 2% of the account)

Signal files live in data/signals/ (written by agent.signals_fetch from free government / public sources, and
from the saved option bars for the option-volume signal). A missing file means the add-on does nothing, and
the study says so.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT
from .model import Forecast
from .overlays import Overlay
from .strategy import resolve

SIG_DIR = ROOT / "data" / "signals"
EVENTS = ROOT / "agent" / "event_dates.json"
MAX_RISK = 0.05                       # contest limit per trade

ATM_CALL = {"structure": "single", "strike_offset_pct": 0.0, "target_dte": 35, "min_dte": 25, "max_dte": 50,
            "hold_days": 15, "stop_loss_pct": 0.5, "profit_take_pct": None, "up_threshold": 0.5,
            "down_threshold": 0.5, "direction": "long_only", "max_premium_pct": 0.05, "size_by_confidence": False,
            "dd_brake_pct": None}


def _read_csv(name: str) -> pd.DataFrame:
    f = SIG_DIR / name
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f)
    if "date" in d:
        d["date"] = pd.to_datetime(d["date"])
    return d


class SignalOverlay(Overlay):
    """Base: mult(fc) -> 0 (skip), 1 (as usual) or >1 (boost); own(i, day, forecasts) -> extra trades."""

    def __init__(self):
        self.skipped = self.boosted = self.tickets = 0
        self._skip: set = set()

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        self.closes = data.pivot_table(index="date", columns="symbol", values="close").sort_index()
        self.load()

    def load(self) -> None:
        pass

    def mult(self, fc) -> float:
        return 1.0

    def own(self, i, day, forecasts) -> list:
        return []

    def _params(self, overrides: dict, base=None):
        p, problems = resolve(overrides, base=base or self.base)
        if problems:
            raise ValueError(problems)
        return p

    def extra(self, i, day, forecasts) -> list:
        out, self._skip = [], set()
        for fc in forecasts:
            if abs(fc.p_up - 0.5) < 1e-9:
                continue
            m = float(self.mult(fc))
            if m == 1.0:
                continue
            self._skip.add((fc.date, fc.symbol))
            if m <= 0:
                self.skipped += 1
            else:
                r = min(self.base.risk_per_trade_pct * m, MAX_RISK)
                out.append((fc, self._params({"risk_per_trade_pct": r})))
                self.boosted += 1
        for x in self.own(i, day, forecasts):
            self.tickets += 1
            out.append(x)
        return out

    def adjust(self, i, day, fc):
        return None if (fc.date, fc.symbol) in self._skip else fc

    def atm_call(self, symbol: str, d, risk: float = 0.02, hold: int = 15):
        return (Forecast(symbol, d, 0.99), self._params({**ATM_CALL, "risk_per_trade_pct": risk, "hold_days": hold}))


# ---------------------------------------------------------------- 1. Fed days and big scheduled releases
def _event_days(kinds=("fomc",)) -> list[pd.Timestamp]:
    d = json.loads(EVENTS.read_text())
    return sorted(pd.Timestamp(x) for k in kinds for x in d.get(k, []))


class EventDays(SignalOverlay):
    """mode "skip_before": no new champion trade on the day before or the day of the event (the trade would
    open into the announcement); "boost_after": the champion's trades on the day after the event at `m` x size
    (the uncertainty is gone and option prices have dropped back); "skip_on": no new trade on the event day."""

    def __init__(self, kinds=("fomc",), mode: str = "skip_before", m: float = 1.5):
        super().__init__()
        self.kinds, self.mode, self.m = kinds, mode, m

    def load(self) -> None:
        self.days = set(_event_days(self.kinds))

    def mult(self, fc) -> float:
        d = pd.Timestamp(fc.date)                       # yesterday's close; the trade opens today
        today = d + pd.offsets.BDay(1)
        tomorrow = d + pd.offsets.BDay(2)
        if self.mode == "skip_before":
            return 0.0 if (today in self.days or tomorrow in self.days) else 1.0
        if self.mode == "skip_on":
            return 0.0 if today in self.days else 1.0
        if self.mode == "boost_after":
            return self.m if d in self.days else 1.0
        return 1.0


class PreFomcDrift(SignalOverlay):
    """The "pre-FOMC drift" (Lucca and Moench, 2015): the S&P has tended to rise in the 24 hours before a
    scheduled Fed decision. Buy one at-the-money SPY call at the open the day before, sell 2 days later."""

    def __init__(self, symbol: str = "SPY", risk: float = 0.02):
        super().__init__()
        self.symbol, self.risk = symbol, risk

    def load(self) -> None:
        self.days = set(_event_days(("fomc",)))

    def own(self, i, day, forecasts) -> list:
        if not forecasts:
            return []
        d = pd.Timestamp(forecasts[0].date)
        if d + pd.offsets.BDay(2) in self.days:        # today is the day before the decision
            return [self.atm_call(self.symbol, forecasts[0].date, self.risk, hold=2)]
        return []


# ---------------------------------------------------------------- 2. unusual option buying (volume spikes)
class OptionVolume(SignalOverlay):
    """Daily call and put volume per stock, summed over the saved ladder of real contracts (data/signals/
    option_volume.csv, built from the saved option bars; known at that day's close).
    call_x = today's call volume / its average over the previous 20 days (put_x the same for puts).
    mode "boost": the champion's call at `m` x when call_x >= `x` (the crowd is buying calls with us);
    mode "skip": no champion call when put_x >= `x` and call_x < 1.5 (heavy put buying against us);
    mode "extra": also buy an at-the-money call when call_x >= `x` and the stock closed up that day."""

    def __init__(self, mode: str = "boost", x: float = 2.0, m: float = 1.5):
        super().__init__()
        self.mode, self.x, self.m = mode, x, m

    def load(self) -> None:
        v = _read_csv("option_volume.csv")
        self.v = {}
        if v.empty:
            return
        for sym, g in v.sort_values("date").groupby("symbol"):
            g = g.set_index("date")
            cx = g["call_v"] / g["call_v"].rolling(20).mean().shift(1)
            px = g["put_v"] / g["put_v"].rolling(20).mean().shift(1)
            self.v[sym] = pd.DataFrame({"call_x": cx, "put_x": px})
        self.used = set()

    def _get(self, sym, d):
        t = self.v.get(sym)
        if t is None or d not in t.index:
            return None
        return t.loc[d]

    def mult(self, fc) -> float:
        if self.mode not in ("boost", "skip", "crowd_skip", "quiet_boost"):
            return 1.0
        r = self._get(fc.symbol, pd.Timestamp(fc.date))
        if r is None or pd.isna(r["call_x"]) or pd.isna(r["put_x"]):
            return 1.0
        up = fc.p_up > 0.5
        mine, theirs = (r["call_x"], r["put_x"]) if up else (r["put_x"], r["call_x"])
        if self.mode == "boost" and mine >= self.x:
            return self.m
        if self.mode == "skip" and theirs >= self.x and mine < 1.5:
            return 0.0
        if self.mode == "crowd_skip" and mine >= self.x:          # everyone is already buying our side
            return 0.0
        if self.mode == "quiet_boost" and mine < self.x:          # nobody is buying our side yet
            return self.m
        return 1.0

    def own(self, i, day, forecasts) -> list:
        if self.mode != "extra" or not forecasts:
            return []
        d = pd.Timestamp(forecasts[0].date)
        out = []
        for fc in forecasts:
            r = self._get(fc.symbol, d)
            if r is None or pd.isna(r["call_x"]) or r["call_x"] < self.x:
                continue
            c = self.closes[fc.symbol].loc[:d].dropna() if fc.symbol in self.closes else pd.Series(dtype=float)
            if len(c) < 2 or c.iloc[-1] <= c.iloc[-2] or (fc.symbol, d) in self.used:
                continue
            self.used.add((fc.symbol, d))
            out.append(self.atm_call(fc.symbol, fc.date, 0.02, hold=10))
        return out


# ---------------------------------------------------------------- 3. company insiders (SEC Form 4)
class InsiderWave(SignalOverlay):
    """Market-wide insider buying (data/signals/insider_market.csv: per FILING date, how many different US
    companies had an officer or director buy their own shares on the open market, SEC Form 4 code "P").
    Insiders tend to buy in big sell-offs. wave = companies with buying in the last 5 filing days / the median
    5-day figure over the previous year. mode "boost": champion calls at `m` x while wave >= `x`;
    mode "spy": also hold an at-the-money SPY call (2%, 15 days) when a wave starts."""

    def __init__(self, mode: str = "boost", x: float = 2.0, m: float = 1.5, symbol: str = "SPY"):
        super().__init__()
        self.mode, self.x, self.m, self.symbol = mode, x, m, symbol
        self.last = -10**9

    def load(self) -> None:
        d = _read_csv("insider_market.csv")
        self.wave = pd.Series(dtype=float)
        if d.empty:
            return
        s = d.set_index("date")["companies_buying"].astype(float).sort_index()
        s = s.resample("B").sum()                                # filing days (weekends dropped)
        five = s.rolling(5).sum()
        self.wave = five / five.rolling(250, min_periods=120).median().shift(5)

    def _w(self, d):
        w = self.wave.loc[:d]
        return float(w.iloc[-1]) if len(w) and pd.notna(w.iloc[-1]) else np.nan

    def mult(self, fc) -> float:
        if self.mode not in ("boost", "skip") or fc.p_up <= 0.5:
            return 1.0
        w = self._w(pd.Timestamp(fc.date))
        if not (pd.notna(w) and w >= self.x):
            return 1.0
        return self.m if self.mode == "boost" else 0.0

    def own(self, i, day, forecasts) -> list:
        if self.mode != "spy" or not forecasts or i - self.last < 15:
            return []
        w = self._w(pd.Timestamp(forecasts[0].date))
        if pd.notna(w) and w >= self.x:
            self.last = i
            return [self.atm_call(self.symbol, forecasts[0].date, 0.02, hold=15)]
        return []


class InsiderSelling(SignalOverlay):
    """Company insiders SELLING outside a pre-set trading plan (SEC Form 4 code "S" without the 10b5-1 box),
    data/signals/insider_names.csv per filing date and stock: no champion call on that stock for `days` trading
    days after such sales add up to at least `usd`."""

    def __init__(self, usd: float = 5e6, days: int = 10):
        super().__init__()
        self.usd, self.days = usd, days

    def load(self) -> None:
        d = _read_csv("insider_names.csv")
        self.flag = {}
        if d.empty:
            return
        d = d[(d["code"] == "S") & (~d["plan"].astype(bool))]
        for (sym, day), g in d.groupby(["symbol", "date"]):
            if g["value"].sum() >= self.usd:
                self.flag.setdefault(sym, []).append(pd.Timestamp(day))

    def mult(self, fc) -> float:
        if fc.p_up <= 0.5:
            return 1.0
        d = pd.Timestamp(fc.date)
        for f in self.flag.get(fc.symbol, []):
            if f <= d and len(pd.bdate_range(f, d)) - 1 < self.days:
                return 0.0
        return 1.0


# ---------------------------------------------------------------- 4. politicians (Trump's disclosed trades)
class DisclosedTrades(SignalOverlay):
    """data/signals/politician_trades.csv: symbol, trade date, PUBLIC date (the day the disclosure was
    released), buy/sell. On the first trading day after a disclosure that shows net buying of a watchlist stock,
    buy an at-the-money call on it (2%, held 15 days). The trade date is never used, only the public date."""

    def __init__(self, who: str = "trump"):
        super().__init__()
        self.who = who

    def load(self) -> None:
        d = _read_csv("politician_trades.csv")
        self.todo = {}
        if d.empty:
            return
        d = d[d["who"] == self.who]
        d["public"] = pd.to_datetime(d["public_date"])
        for (pub, sym), g in d.groupby(["public", "symbol"]):
            net = (g["side"] == "buy").sum() - (g["side"] == "sell").sum()
            if net > 0:
                self.todo.setdefault(pd.Timestamp(pub), []).append(sym)
        self.done = set()

    def own(self, i, day, forecasts) -> list:
        if not forecasts:
            return []
        d = pd.Timestamp(forecasts[0].date)
        out = []
        for pub, syms in self.todo.items():
            if pub <= d and pub not in self.done:
                self.done.add(pub)
                out += [self.atm_call(s, forecasts[0].date, 0.02, hold=15) for s in syms if s in self.closes]
        return out


# ---------------------------------------------------------------- 5. retail attention (Google searches)
class SearchFear(SignalOverlay):
    """Weekly Google search interest in "stock market crash" (data/signals/google_trends.csv, the week's figure
    is used only from the Monday after the week ends). When it is at least `x` times its median over the
    previous 26 weeks, the crowd is scared: mode "boost" = champion calls at `m` x (contrarian), mode "skip"
    = no champion calls (follow the fear)."""

    def __init__(self, term: str = "stock market crash", mode: str = "boost", x: float = 2.0, m: float = 1.5):
        super().__init__()
        self.term, self.mode, self.x, self.m = term, mode, x, m

    def load(self) -> None:
        d = _read_csv("google_trends.csv")
        self.ratio = pd.Series(dtype=float)
        if d.empty or self.term not in d.columns:
            return
        s = d.set_index("date")[self.term].astype(float).sort_index()
        s.index = s.index + pd.Timedelta(days=8)          # week starting Sunday -> usable the Monday after it ends
        self.ratio = s / s.rolling(26, min_periods=13).median().shift(1)

    def mult(self, fc) -> float:
        if fc.p_up <= 0.5 or self.ratio.empty:
            return 1.0
        r = self.ratio.loc[:pd.Timestamp(fc.date)]
        if not len(r) or pd.isna(r.iloc[-1]) or r.iloc[-1] < self.x:
            return 1.0
        return self.m if self.mode == "boost" else 0.0


# ---------------------------------------------------------------- 6. Trump's posts (tariffs)
class TariffPosts(SignalOverlay):
    """data/signals/trump_posts.csv: per day (US Eastern, posts after 4 pm count for the next trading day), how
    many of Trump's Truth Social posts mention tariffs. mode "skip": no champion call the day after `n`+ tariff
    posts. mode "dip": the "he usually backs down" trade: after a day with `n`+ tariff posts on which QQQ fell
    2% or more, buy an at-the-money QQQ call (2%, held 10 days)."""

    def __init__(self, mode: str = "skip", n: int = 2, symbol: str = "QQQ"):
        super().__init__()
        self.mode, self.n, self.symbol = mode, n, symbol
        self.last = -10**9

    def load(self) -> None:
        d = _read_csv("trump_posts.csv")
        self.cnt = d.set_index("date")["tariff_posts"].astype(float) if not d.empty else pd.Series(dtype=float)

    def _c(self, d) -> float:
        return float(self.cnt.get(pd.Timestamp(d), 0.0)) if len(self.cnt) else 0.0

    def mult(self, fc) -> float:
        if self.mode != "skip" or fc.p_up <= 0.5:
            return 1.0
        return 0.0 if self._c(fc.date) >= self.n else 1.0

    def own(self, i, day, forecasts) -> list:
        if self.mode != "dip" or not forecasts or i - self.last < 10 or self.symbol not in self.closes:
            return []
        d = pd.Timestamp(forecasts[0].date)
        c = self.closes[self.symbol].loc[:d].dropna()
        if len(c) < 2 or c.iloc[-1] / c.iloc[-2] - 1 > -0.02 or self._c(d) < self.n:
            return []
        self.last = i
        return [self.atm_call(self.symbol, forecasts[0].date, 0.02, hold=10)]


class SearchFearDaily(SignalOverlay):
    """The same 'stock market crash' search signal on DAILY Google figures (agent/search_signal.py): no champion
    call when the last 7 days' searches are at least `x` times their usual (182-day median) level."""

    def __init__(self, x: float = 2.0, kind: str = "daily"):
        super().__init__()
        self.x, self.kind = x, kind

    def mult(self, fc) -> float:
        if fc.p_up <= 0.5:
            return 1.0
        from .search_signal import ratio
        r = ratio([pd.Timestamp(fc.date)], self.kind)[0]
        return 0.0 if (pd.notna(r) and r >= self.x) else 1.0


class CrowdFear(SignalOverlay):
    """Second opinions on the Google 'crash' signal from other free crowd-mood data (Kirsten 29 Nov 22:05):
    a column of a daily/weekly CSV in data/signals/, made into a 'how unusual is it' reading known at a day's close.
      how="ratio": the last `win` rows' average / the median of that average over the previous `base` rows
      how="low":   minus the z-score of the `win`-row average against the previous `base` rows (gloomy news tone)
      how="level": the raw value (e.g. the AAII bearish share)
    `lag` days: a row dated d is only usable from d + lag. mode "skip": no champion call when reading >= x;
    mode "boost": calls at `m` x then (contrarian)."""

    def __init__(self, file: str, col: str, x: float, how: str = "ratio", win: int = 7, base: int = 182,
                 lag: int = 1, mode: str = "skip", m: float = 1.5):
        super().__init__()
        self.file, self.col, self.x, self.how, self.win, self.nbase, self.lag = file, col, x, how, win, base, lag  # not .base (the strategy's params)
        self.mode, self.m = mode, m

    def load(self) -> None:
        self.r = reading(self.file, self.col, self.how, self.win, self.nbase, self.lag)

    def mult(self, fc) -> float:
        if fc.p_up <= 0.5 or self.r.empty:
            return 1.0
        r = self.r.loc[:pd.Timestamp(fc.date)]
        if not len(r) or pd.isna(r.iloc[-1]) or (pd.Timestamp(fc.date) - r.index[-1]).days > 12 or r.iloc[-1] < self.x:
            return 1.0
        return self.m if self.mode == "boost" else 0.0


def reading(file: str, col: str, how: str = "ratio", win: int = 7, base: int = 182, lag: int = 1) -> pd.Series:
    d = _read_csv(file)
    if d.empty or col not in d.columns:
        return pd.Series(dtype=float)
    s = d.set_index("date")[col].astype(float).sort_index()
    s = s[~s.index.duplicated(keep="last")].dropna()
    if how == "level":
        r = s
    else:
        a = s.rolling(win, min_periods=max(1, win - 2)).mean()
        if how == "low":
            mu = a.rolling(base, min_periods=base // 2).mean().shift(1)
            sd = a.rolling(base, min_periods=base // 2).std().shift(1)
            r = -(a - mu) / sd
        else:
            r = a / a.rolling(base, min_periods=base // 2).median().shift(1)
    r = r.replace([np.inf, -np.inf], np.nan).dropna()
    r.index = r.index + pd.Timedelta(days=lag)
    return r


class SellOffSkip(SignalOverlay):
    """Control for the search signal: is it just "don't buy calls in a sell-off"? No champion call when market
    fear (VIX, yesterday's close) is at least `vix`, or the S&P closed at least `dip` below its 20-day high."""

    def __init__(self, vix: float | None = 25.0, dip: float | None = None):
        super().__init__()
        self.vix, self.dip = vix, dip

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        self.v = data.groupby("date")["mk_vix"].first() if "mk_vix" in data else pd.Series(dtype=float)
        spy = self.closes["SPY"].dropna() if "SPY" in self.closes else pd.Series(dtype=float)
        self.dd = spy / spy.rolling(20).max() - 1

    def mult(self, fc) -> float:
        if fc.p_up <= 0.5:
            return 1.0
        d = pd.Timestamp(fc.date)
        if self.vix is not None and d in self.v.index and pd.notna(self.v.loc[d]) and self.v.loc[d] >= self.vix:
            return 0.0
        if self.dip is not None and d in self.dd.index and pd.notna(self.dd.loc[d]) and self.dd.loc[d] <= -self.dip:
            return 0.0
        return 1.0


class _Chained(SignalOverlay):
    """Several skip/boost signals at once: the smallest multiplier wins (any skip skips)."""

    def __init__(self, *parts):
        super().__init__()
        self.parts = parts

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        for p in self.parts:
            p.setup(strategy, data)

    def mult(self, fc) -> float:
        return min(p.mult(fc) for p in self.parts)


def _chain(*parts):
    return _Chained(*parts)


SIGNALS: dict[str, tuple] = {
    # 1. Fed days and big releases (agent/event_dates.json)
    "sig_fomc_skip": ("v9, but no new trade the day before or the day of a Fed decision", lambda: EventDays(("fomc",), "skip_before")),
    "sig_macro_skip": ("v9, but no new trade the day before or the day of a Fed decision, inflation (CPI) or jobs report",
                       lambda: EventDays(("fomc", "cpi", "jobs"), "skip_before")),
    "sig_fomc_boost": ("v9, with its trades the day after a Fed decision at 1.5x size", lambda: EventDays(("fomc",), "boost_after")),
    "sig_prefomc": ("v9 + an S&P call bought the day before each Fed decision, sold 2 days later", lambda: PreFomcDrift()),
    # 2. unusual option buying
    "sig_uoa_boost": ("v9, with its trade at 1.5x when that stock's call buying is 2x its usual", lambda: OptionVolume("boost", 2.0)),
    "sig_uoa_skip": ("v9, skipping a call when that stock's put buying is 2x its usual", lambda: OptionVolume("skip", 2.0)),
    # round 2 (29 Nov): the boost lost 28-37 points from every start, so crowded call buying may be a warning
    "sig_uoa_crowd2": ("v9, skipping its trade when that stock's call buying is already 2x its usual", lambda: OptionVolume("crowd_skip", 2.0)),
    "sig_uoa_crowd15": ("v9, skipping its trade when that stock's call buying is already 1.5x its usual", lambda: OptionVolume("crowd_skip", 1.5)),
    "sig_uoa_quiet": ("v9, with its trade at 1.5x when that stock's call buying is under 0.7x its usual", lambda: OptionVolume("quiet_boost", 0.7)),
    "sig_uoa_extra": ("v9 + a call when a stock's call buying is 3x its usual on an up day", lambda: OptionVolume("extra", 3.0)),
    # 3. company insiders
    "sig_insider_boost": ("v9, with calls at 1.5x while insiders across the market buy at 2x the usual rate",
                          lambda: InsiderWave("boost", 2.0)),
    "sig_insider_spy": ("v9 + an S&P call when insiders across the market buy at 2x the usual rate", lambda: InsiderWave("spy", 2.0)),
    "sig_insider_sell": ("v9, skipping calls on a stock for 10 days after $5m+ of insider selling outside a set plan",
                         lambda: InsiderSelling()),
    # 4. politicians
    "sig_trump": ("v9 + a call on a stock the day after Trump's disclosure shows him buying it", lambda: DisclosedTrades("trump")),
    # 5. Google searches
    "sig_fear_boost": ("v9, with calls at 1.5x when searches for 'stock market crash' are 2x usual (contrarian)",
                       lambda: SearchFear(mode="boost")),
    "sig_fear_skip": ("v9, with no calls when searches for 'stock market crash' are 2x usual", lambda: SearchFear(mode="skip")),
    # round 3 (29 Nov): skipping calls on 'crash' search spikes beat v9 from all 5 starts; check it is not a fluke
    "sig_fear_skip15": ("v9, with no calls when 'stock market crash' searches are 1.5x usual", lambda: SearchFear(mode="skip", x=1.5)),
    "sig_fear_skip25": ("v9, with no calls when 'stock market crash' searches are 2.5x usual", lambda: SearchFear(mode="skip", x=2.5)),
    "sig_fear_skip3": ("v9, with no calls when 'stock market crash' searches are 3x usual", lambda: SearchFear(mode="skip", x=3.0)),
    "sig_dip_skip": ("v9, with no calls when 'buy the dip' searches are 2x usual", lambda: SearchFear("buy the dip", mode="skip")),
    "sig_insider_skip": ("v9, with no calls while insiders across the market buy at 2x the usual rate (a sell-off)",
                         lambda: InsiderWave("skip", 2.0)),
    "sig_fear_crowd": ("'Crash' search skip + skip when our side's option buying is already 1.5x usual",
                       lambda: _chain(SearchFear(mode="skip"), OptionVolume("crowd_skip", 1.5))),
    "sig_fear_insider": ("'Crash' search skip + no calls during a market-wide insider buying wave",
                         lambda: _chain(SearchFear(mode="skip"), InsiderWave("skip", 2.0))),
    # round 5 (Kirsten 18:32 "yes please"): the same signal on finer daily Google figures
    "sig_fear_d15": ("v9, no calls when daily 'stock market crash' searches (7-day average) are 1.5x usual", lambda: SearchFearDaily(1.5)),
    "sig_fear_d2": ("v9, no calls when daily 'stock market crash' searches (7-day average) are 2x usual", lambda: SearchFearDaily(2.0)),
    "sig_fear_d25": ("v9, no calls when daily 'stock market crash' searches (7-day average) are 2.5x usual", lambda: SearchFearDaily(2.5)),
    "sig_fear_d3": ("v9, no calls when daily 'stock market crash' searches (7-day average) are 3x usual", lambda: SearchFearDaily(3.0)),
    "sig_fear_w2": ("v9, no calls when weekly 'crash' searches are 2x usual (shared reader, should match sig_fear_skip)",
                    lambda: SearchFearDaily(2.0, "weekly")),
    # round 6 (Kirsten 22:05 "yes please"): second opinions from other free crowd-mood data
    "sig_wiki_crash2": ("v9, no calls when Wikipedia reads of 'Stock market crash' (7-day avg) are 2x usual",
                        lambda: CrowdFear("wiki_views.csv", "Stock_market_crash", 2.0)),
    "sig_wiki_crash15": ("v9, no calls when Wikipedia reads of 'Stock market crash' (7-day avg) are 1.5x usual",
                         lambda: CrowdFear("wiki_views.csv", "Stock_market_crash", 1.5)),
    "sig_wiki_crash3": ("v9, no calls when Wikipedia reads of 'Stock market crash' (7-day avg) are 3x usual",
                        lambda: CrowdFear("wiki_views.csv", "Stock_market_crash", 3.0)),
    "sig_wiki_recess2": ("v9, no calls when Wikipedia reads of 'Recession' (7-day avg) are 2x usual",
                         lambda: CrowdFear("wiki_views.csv", "Recession", 2.0)),
    "sig_news_crash2": ("v9, no calls when the share of US news stories saying 'stock market crash' (7-day avg) is 2x usual",
                        lambda: CrowdFear("gdelt_news.csv", "crash_share", 2.0)),
    "sig_news_crash3": ("v9, no calls when the share of US news stories saying 'stock market crash' (7-day avg) is 3x usual",
                        lambda: CrowdFear("gdelt_news.csv", "crash_share", 3.0)),
    "sig_news_gloom2": ("v9, no calls when the tone of US stock-market news (7-day avg) is 2 spreads gloomier than usual",
                        lambda: CrowdFear("gdelt_news.csv", "market_tone", 2.0, how="low")),
    "sig_aaii_bear50": ("v9, no calls in weeks when 50%+ of AAII small investors say they are bearish",
                        lambda: CrowdFear("aaii.csv", "bearish", 0.5, how="level")),
    "sig_aaii_bear15x": ("v9, no calls when the AAII bearish share is 1.5x its usual (26-week median) level",
                         lambda: CrowdFear("aaii.csv", "bearish", 1.5, win=1, base=26)),
    "sig_aaii_boost": ("v9, calls at 1.5x in weeks when 50%+ of AAII investors are bearish (the classic contrarian buy)",
                       lambda: CrowdFear("aaii.csv", "bearish", 0.5, how="level", mode="boost")),
    # controls: does the search signal add anything to plain "skip calls in a sell-off" rules?
    "ctl_vix25": ("Control: v9 with no calls when the VIX closed at 25 or more", lambda: SellOffSkip(vix=25.0)),
    "ctl_vix22": ("Control: v9 with no calls when the VIX closed at 22 or more", lambda: SellOffSkip(vix=22.0)),
    "ctl_spy5": ("Control: v9 with no calls when the S&P is 5% or more below its 20-day high", lambda: SellOffSkip(vix=None, dip=0.05)),
    "ctl_spy3": ("Control: v9 with no calls when the S&P is 3% or more below its 20-day high", lambda: SellOffSkip(vix=None, dip=0.03)),
    # 6. Trump's tariff posts
    "sig_tariff_skip": ("v9, with no new call the day after 2+ Trump posts about tariffs", lambda: TariffPosts("skip")),
    "sig_tariff_dip": ("v9 + a QQQ call after a 2% QQQ fall on a day with 2+ Trump tariff posts", lambda: TariffPosts("dip")),
}
