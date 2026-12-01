"""Shadow books for the Magic 8 Ball ideas #45, #54 and #62 (Kirsten, 30 Nov 2026).

These three "crazy ideas" made money with hindsight inside the stretches where the champion lost money
(research/magic8.py). Kirsten asked to practice-trade them every day from now on, logged only, so we can see how
they do on live prices before any switching rule exists. Nothing is ever sent to a broker.

Each idea gets its own $100,000 practice book that starts on START and trades every day (not only on the
champion's bad days: we don't yet know when to switch, so the log shows what each idea would do on any day).
The rules are the same as in the research, on our 15 names:

- #45 odd one out: always hold one call on whichever name moved least like the other 14 over the last 60 trading
  days; 2% out of the money, about 35 days to expiry, sold after 15 trading days or once it has lost half its cost.
- #54 left behind on a good day: when a name falls more than 1% on a day that at least 12 of the other 14 rose,
  buy a call on it (2% out of the money, about 35 days); sold after 5 trading days or at a 50% loss.
- #62 round-number magnet: when a calm name (20-day swings below its usual, price above its 50-day average) sits
  less than 1% under a round number (the next $10, or the next $50 above $200), buy a call at that round number;
  sold after 10 trading days or at a 50% loss.

Each trade risks 2.3% of the book, at most 5 trades and 25% of the book at risk at once. Daily stock closes are real
(the same prices the nightly shadow uses); option prices are our Black-Scholes estimate (implied vol = 20-day
realised vol x 1.15, floor 12%) with 3% slippage each way, so these are simulated fills on live stock prices.
Also #138: the three books side by side, a third of the money each.
Results go to scores/shadow.json under "crazy" (agent/shadow.py calls run()) and the Magic 8 Ball section.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from .config import BACKTEST
from .pricing import bs_price

NAMES = ("SPY", "QQQ", "AAPL", "MSFT", "NVDA", "IWM", "META", "TSLA", "AMZN", "GOOGL", "AMD", "AVGO", "ORCL",
         "NFLX", "DIA")
BOOK = 100_000.0
RISK = 0.023
MAX_OPEN = 5
MAX_AT_RISK = 0.25
SLIP = 0.03
DTE = 35

IDEAS = {
    "odd45": {"n": 45, "name": "#45 odd one out", "magic8": "v11_odd45",
              "rule": "Always hold one call on the name moving least like the other 14 (last 60 days)."},
    "left54": {"n": 54, "name": "#54 left behind on a good day", "magic8": "v11_left54",
               "rule": "Buy a call on a name that fell over 1% on a day at least 12 of the other 14 rose."},
    "round62": {"n": 62, "name": "#62 round-number magnet", "magic8": "v11_round62",
                "rule": "Buy a call at the round number just above a calm name sitting less than 1% under it."},
    # Kirsten (1 Dec): #113 is one of the three books the gap-switch rule can hand the money to (agent/switcher.py)
    "loner113": {"n": 113, "name": "#113 loner going up", "magic8": None,
                 "rule": "Like #45, but only buy the loner while it is above its 50-day average."},
}
THREE = ("odd45", "left54", "round62")   # the parts of #138


def closes(prices: dict) -> pd.DataFrame:
    cols = {}
    for s in NAMES:
        df = prices.get(s)
        if df is None or len(df) == 0:
            continue
        c = df["close"] if isinstance(df, pd.DataFrame) and "close" in df else df
        cols[s] = pd.Series(c).astype(float)
    out = pd.DataFrame(cols).sort_index()
    out.index = pd.DatetimeIndex(out.index).tz_localize(None) if getattr(out.index, "tz", None) else pd.DatetimeIndex(out.index)
    return out.ffill()


def _strike(spot: float, otm: float) -> float:
    return round(spot * (1 + otm), 0 if spot > 50 else 1)


class Book:
    """A practice book of bought calls, marked each day with the Black-Scholes estimate."""

    def __init__(self, cl: pd.DataFrame):
        self.cl, self.cash, self.open, self.closed = cl, BOOK, [], []
        self.ret = cl.pct_change()
        self.vol20 = self.ret.rolling(20).std() * math.sqrt(252)

    def price(self, sym: str, strike: float, expiry: pd.Timestamp, day: pd.Timestamp) -> float:
        vol = self.vol20.at[day, sym]
        vol = float(vol) if np.isfinite(vol) else 0.25
        iv = max(vol * BACKTEST.iv_multiplier, BACKTEST.iv_floor)
        return bs_price(float(self.cl.at[day, sym]), strike, max((expiry - day).days, 0) / 365.0,
                        BACKTEST.risk_free_rate, iv, "call")

    def value(self, day) -> float:
        return self.cash + sum(self.price(p["symbol"], p["strike"], p["_expiry"], day) * 100 * p["qty"] for p in self.open)

    def has(self, sym: str) -> bool:
        return any(p["symbol"] == sym for p in self.open)

    def buy(self, sym: str, strike: float, day, i: int, hold: int, stop: float = 0.5, why: str = "") -> bool:
        if self.has(sym) or len(self.open) >= MAX_OPEN or not np.isfinite(self.cl.at[day, sym]):
            return False
        expiry = day + pd.Timedelta(days=DTE)
        unit = self.price(sym, strike, expiry, day) * (1 + SLIP) * 100
        if unit <= 0:
            return False
        eq = self.value(day)
        at_risk = sum(p["cost"] for p in self.open)
        qty = int(min(RISK * eq, MAX_AT_RISK * eq - at_risk, self.cash) // unit)
        if qty < 1:
            return False
        self.cash -= qty * unit
        self.open.append({"date": day.date().isoformat(), "symbol": sym, "strike": strike,
                          "expiry": expiry.date().isoformat(), "qty": qty, "entry_price": round(unit / 100, 4),
                          "cost": round(qty * unit, 2), "why": why, "pnl": None,
                          "_i": i, "_expiry": expiry, "_hold": hold, "_stop": stop})
        return True

    def step(self, day, i: int) -> None:
        for p in list(self.open):
            val = self.price(p["symbol"], p["strike"], p["_expiry"], day)
            worth = val * 100 * p["qty"]
            reason = ("near expiry" if (p["_expiry"] - day).days <= 2 else
                      "stop loss" if worth <= (1 - p["_stop"]) * p["cost"] else
                      "holding period over" if i - p["_i"] >= p["_hold"] else None)
            p["last_price"] = round(val, 4)
            if reason:
                proceeds = worth * (1 - SLIP)
                self.cash += proceeds
                p.update(exit_date=day.date().isoformat(), exit_price=round(val * (1 - SLIP), 4), reason=reason,
                         pnl=round(proceeds - p["cost"], 2))
                self.open.remove(p)
                self.closed.append(p)


def _odd_one(ret: pd.DataFrame, i: int, window: int = 60) -> list[str]:
    w = ret.iloc[max(0, i - window + 1): i + 1].dropna(axis=1, how="all")
    if len(w) < 40 or w.shape[1] < 3:
        return []
    return list(((w.corr().sum() - 1) / (w.shape[1] - 1)).dropna().sort_values().index)


def rule_odd45(b: Book, day, i: int) -> None:
    if b.open:
        return
    for s in _odd_one(b.ret, i)[:3]:
        if b.buy(s, _strike(float(b.cl.at[day, s]), 0.02), day, i, hold=15, why="moved least like the others"):
            return


def rule_left54(b: Book, day, i: int) -> None:
    r = b.ret.iloc[i]
    for s in b.cl.columns:
        others = r.drop(s)
        if r[s] < -0.01 and (others > 0).sum() >= 12:
            b.buy(s, _strike(float(b.cl.at[day, s]), 0.02), day, i, hold=5,
                  why=f"fell {r[s]:.1%} while {(others > 0).sum()} of the others rose")


def rule_round62(b: Book, day, i: int) -> None:
    for s in b.cl.columns:
        c = b.cl[s].iloc[: i + 1]
        v = b.vol20[s].iloc[: i + 1]
        if len(c) < 60 or not np.isfinite(v.iloc[-1]):
            continue
        px = float(c.iloc[-1])
        usual = float(v.dropna().median()) if v.notna().sum() >= 60 else float("nan")
        ma50 = float(c.tail(50).mean())
        step = 50 if px > 200 else 10
        nxt = math.ceil(px / step) * step
        if np.isfinite(usual) and v.iloc[-1] < usual and px > ma50 and 0 < (nxt - px) / px < 0.01:
            b.buy(s, float(nxt), day, i, hold=10, why=f"calm and {(nxt - px) / px:.1%} under {nxt}")


def rule_loner113(b: Book, day, i: int) -> None:
    if b.open:
        return
    for s in _odd_one(b.ret, i)[:3]:
        c = b.cl[s].iloc[: i + 1]
        if len(c) >= 50 and float(c.iloc[-1]) > float(c.tail(50).mean()) and \
                b.buy(s, _strike(float(b.cl.at[day, s]), 0.02), day, i, hold=15, why="loner, above its 50-day average"):
            return


RULES = {"odd45": rule_odd45, "left54": rule_left54, "round62": rule_round62, "loner113": rule_loner113}


def simulate(prices: dict, start: str, idea: str) -> dict:
    """One idea's practice book from `start` (signals may use the history before it)."""
    cl = closes(prices)
    days = [d for d in cl.index if d >= pd.Timestamp(start)]
    b = Book(cl)
    curve = []
    for day in days:
        i = cl.index.get_loc(day)
        b.step(day, i)
        RULES[idea](b, day, i)
        curve.append([day.date().isoformat(), round(float(b.value(day)), 2)])
    trades = b.closed + b.open
    for t in trades:
        if t["pnl"] is None:   # still open: value at the last close, after slippage
            t["open_pnl"] = round(t.get("last_price", t["entry_price"]) * (1 - SLIP) * 100 * t["qty"] - t["cost"], 2)
    trades = [{k: v for k, v in t.items() if not k.startswith("_")} for t in trades]
    trades.sort(key=lambda t: t["date"])
    info = IDEAS[idea]
    return {"id": idea, "n": info["n"], "name": info["name"], "rule": info["rule"], "magic8": info["magic8"],
            "curve": curve, "return": float(curve[-1][1] / BOOK - 1) if curve else None,
            "trades": len(trades), "closed": len(b.closed), "open": len(b.open),
            "wins": sum(1 for t in b.closed if t["pnl"] > 0), "entries": trades[-30:]}


def split138(books: list[dict]) -> dict:
    """#138: hold #45, #54 and #62 side by side with a third of the money each (research: made money in both of
    the champion's losing stretches, A +5.4%, B +14.7%). Its value is the average of the three books."""
    parts = [b for b in books if b.get("id") in THREE and not b.get("error")]
    if len(parts) != len(THREE):
        raise ValueError("needs all three idea books")
    days = [d for d, _ in parts[0]["curve"]]
    vals = [dict(b["curve"]) for b in parts]
    curve = [[d, round(sum(v[d] for v in vals) / len(vals), 2)] for d in days if all(d in v for v in vals)]
    entries = sorted((e for b in parts for e in b.get("entries", [])), key=lambda e: e["date"])
    return {"id": "split138", "n": 138, "name": "#138 three-way split",
            "rule": "#45, #54 and #62 side by side, a third of the money in each.", "magic8": None,
            "curve": curve, "return": float(curve[-1][1] / BOOK - 1) if curve else None,
            "trades": sum(b["trades"] for b in parts), "closed": sum(b["closed"] for b in parts),
            "open": sum(b["open"] for b in parts), "wins": sum(b["wins"] for b in parts), "entries": entries[-30:]}


RACE_DAYS = 10


def race(champ_curve: list, idea: dict, champ: str, n: int = RACE_DAYS) -> dict:
    """Kirsten (30 Nov): the 10-day race. Each day the money sits with whichever of the champion's practice book and
    the idea's book made more over the previous n trading days (decided on yesterday's close, so no peeking), and
    earns that book's return for the day. Research, 2 Jan 2024 to 23 Oct 2026 on real option prices: v12 vs #62
    +75% (S&P +60.5%, v12 alone +40%), v12 vs #138 +60%."""
    c = dict(champ_curve or [])
    i = dict(idea.get("curve") or [])
    days = sorted(i)
    value, curve, holding, switches, prev = BOOK, [], "", 0, None
    for k, d in enumerate(days):
        if k:
            y = days[k - 1]
            def ret(book):
                return book[d] / book[y] - 1 if d in book and y in book and book[y] else 0.0
            value *= 1 + (ret(i) if holding == "idea" else ret(c))
        # tomorrow's holder: whichever did better over the last n days (champion until both have n days)
        if k >= n and d in c and days[k - n] in c:
            a, b = days[k - n], d
            pick = "idea" if i[b] / i[a] > c[b] / c[a] else "champ"
        else:
            pick = "champ"
        if prev is not None and pick != prev:
            switches += 1
        holding = prev = pick
        curve.append([d, round(value, 2)])
    name = idea["name"].split(" ")[0]
    return {"id": "race_" + idea["id"], "n": None, "name": f"10-day race: {champ} vs {name}",
            "rule": f"Each day hold whichever of {champ} and {idea['name']} did better over the last {n} trading days.",
            "magic8": None, "curve": curve, "return": float(curve[-1][1] / BOOK - 1) if curve else None,
            "trades": None, "closed": 0, "open": None, "wins": 0, "entries": [], "switches": switches,
            "holding": (idea["name"] if holding == "idea" else champ) if curve else None}


def add_races(crazy: dict, champ_curve: list, champ: str) -> None:
    """Append the races (champion vs #62, champion vs #138) to the practice books; never raises."""
    books = {b.get("id"): b for b in crazy.get("ideas", [])}
    for key in ("round62", "split138"):
        b = books.get(key)
        if not b or b.get("error"):
            continue
        try:
            crazy["ideas"].append(race(champ_curve, b, champ))
        except Exception as exc:
            crazy["ideas"].append({"id": "race_" + key, "name": f"10-day race: {champ} vs {key}", "error": repr(exc)})


GAP_DAYS, GAP_IN, GAP_OUT, WARMUP = 20, 0.0, 0.02, 45


def gap_switch(prices: dict, start: str, champ_curve: list, champ_history: list, champ: str,
               n: int = GAP_DAYS, go_in: float = GAP_IN, go_out: float = GAP_OUT) -> dict:
    """Kirsten (1 Dec): the Switcher's same-day rule as a practice book. At each close, if the champion made `go_in` or
    less (a flat, sitting-out champion counts) over the last n trading days, the money moves (from the next day) to whichever of #138, #113 and #62 made
    the most over the same n days; it goes back to the champion once the champion's last n days are above `go_out`.
    Research (agent/switcher.py, 2 Jan 2024 to 23 Oct 2026, real option prices, 5 start days): v14 + this rule +109%
    against v14 alone +80%, better from 5 of 5 starts.

    So the rule can work from day one, the look-back uses the champion's real-price replay before `start`
    (champ_history) and idea books that started WARMUP trading days early. Only the days from `start` count."""
    cl = closes(prices)
    days_all = list(cl.index)
    k0 = next((k for k, d in enumerate(days_all) if d >= pd.Timestamp(start)), None)
    if k0 is None:
        raise ValueError("no trading days from the start date")
    warm = days_all[max(0, k0 - WARMUP)].date().isoformat()
    books = {k: dict(simulate(prices, warm, k)["curve"]) for k in ("odd45", "left54", "round62", "loner113")}
    cdays = [d for d in books["odd45"] if all(d in b for b in books.values())]
    books["split138"] = {d: sum(books[k][d] for k in THREE) / 3 for d in cdays}
    names = {"split138": "#138 three-way split", "loner113": "#113 loner going up", "round62": "#62 round-number magnet"}
    # the champion: its replay before the start, then its practice book (scaled to join up)
    hist = {d: float(v) for d, v in (champ_history or []) if d < start}
    live = {d: float(v) for d, v in (champ_curve or []) if d >= start}
    if hist and live:
        first = min(live)
        joint = float(dict(champ_history).get(first) or hist[max(hist)])
        live = {d: v / live[first] * joint for d, v in live.items()}
    base = {**hist, **live}
    bdays = sorted(base)
    days = sorted(d for d in live if d in books["split138"])
    value, curve, holding, switches, log = BOOK, [], None, 0, []

    def ret(book, d, y):
        return book[d] / book[y] - 1 if d in book and y in book and book[y] else 0.0
    for k, d in enumerate(days):
        if k:
            y = days[k - 1]
            value *= 1 + ret(books[holding] if holding else base, d, y)
        j = bdays.index(d)
        if j >= n:
            t = base[d] / base[bdays[j - n]] - 1      # known at today's close
            if holding is None and t <= go_in + 1e-9:   # Kirsten (1 Dec): a flat champion counts as a gap
                ci = cdays.index(d) if d in cdays else -1
                if ci >= n:
                    a = cdays[ci - n]
                    holding = max(("split138", "loner113", "round62"), key=lambda c: books[c][d] / books[c][a])
                    switches += 1
                    log.append({"date": d, "to": names[holding], "why": f"{champ} made {t:+.1%} over the last {n} days"})
            elif holding and t > go_out:
                holding = None
                switches += 1
                log.append({"date": d, "to": champ, "why": f"{champ} made {t:+.1%} over the last {n} days"})
        curve.append([d, round(value, 2)])
    return {"id": "switch_gap", "n": None, "name": f"Gap switch: {champ} or the best of #138, #113, #62",
            "rule": (f"Hold {champ}; when it made {go_in:.0%} or less (flat counts) over the last {n} trading days, switch to "
                     f"whichever of #138, #113 and #62 made the most over those days; switch back once {champ}'s "
                     f"last {n} days are above +{go_out:.0%}."),
            "magic8": None, "curve": curve, "return": float(curve[-1][1] / BOOK - 1) if curve else None,
            "trades": None, "closed": 0, "open": None, "wins": 0, "entries": [], "switches": switches,
            "switch_log": log[-30:], "holding": (names[holding] if holding else champ) if curve else None}


def add_gap_switch(crazy: dict, prices: dict, start: str, champ_curve: list, champ_history: list, champ: str) -> None:
    """Append the gap-switch book to the practice books; never raises."""
    try:
        crazy["ideas"].append(json.loads(json.dumps(gap_switch(prices, start, champ_curve, champ_history, champ),
                                                    default=lambda o: o.item() if hasattr(o, "item") else str(o))))
    except Exception as exc:
        crazy["ideas"].append({"id": "switch_gap", "name": f"Gap switch: {champ}", "error": repr(exc)})


def run(prices: dict, start: str) -> dict:
    out = {"start": start, "book": BOOK, "ideas": [],
           "note": ("practice only, never sent to a broker: real daily stock closes, estimated option prices "
                    "(Black-Scholes) with 3% slippage each way; a trade still open is valued at the last close")}
    for idea in IDEAS:
        try:
            out["ideas"].append(simulate(prices, start, idea))
        except Exception as exc:   # one broken idea must not hide the others
            out["ideas"].append({"id": idea, "name": IDEAS[idea]["name"], "error": repr(exc)})
    # Kirsten (30 Nov): #138 three-way split, a third of the money in each of the three books above
    try:
        out["ideas"].append(split138(out["ideas"]))
    except Exception as exc:
        out["ideas"].append({"id": "split138", "name": "#138 three-way split", "error": repr(exc)})
    # plain numbers only (numpy values would be saved as text)
    return json.loads(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
