"""Scratch research (not for main): which backtest days lost the most, and what did they have in common?

Runs the champion over 7 years (yfinance, no keys) in the normal, 2x-slippage and missed-fill settings and
prints, for every day that lost 3.5% or more, the conditions that morning and that day, next to the same
conditions on ordinary days. Then tries targeted rules on the same history and prints their cost.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import BACKTEST, TRAIN_UNIVERSE, WATCHLIST


def features(prices: dict, vix: pd.Series | None) -> pd.DataFrame:
    spy = prices["SPY"]
    c, o = spy["close"].astype(float), spy["open"].astype(float)
    f = pd.DataFrame(index=spy.index)
    f["spy_day"] = c.pct_change()
    f["spy_gap"] = o / c.shift(1) - 1                                   # open vs yesterday's close
    f["spy_vol20"] = np.log(c).diff().rolling(20).std().shift(1) * np.sqrt(252)   # known that morning
    f["spy_5d"] = (c / c.shift(5) - 1).shift(1)                          # last week's move, known that morning
    f["spy_vs_50d"] = (c / c.rolling(50).mean() - 1).shift(1)
    if vix is not None:
        v = vix.reindex(f.index).ffill()
        f["vix_prev"] = v.shift(1)
        f["vix_jump_prev"] = (v / v.shift(1) - 1).shift(1)
    return f


def day_table(res: dict, prices: dict, feat: pd.DataFrame) -> pd.DataFrame:
    eq = res["_curve"].astype(float)
    tr = res["_trades"].copy()
    tr["entry_date"] = pd.to_datetime(tr["entry_date"])
    tr["exit_date"] = pd.to_datetime(tr["exit_date"])
    tr["risk"] = tr["entry_price"].astype(float) * 100 * tr["qty"].astype(float)
    rows = []
    idx = eq.index
    for k in range(1, len(idx)):
        d, p = idx[k], idx[k - 1]
        held = tr[(tr["entry_date"] <= d) & (tr["exit_date"] >= d)]
        opened = tr[tr["entry_date"] == d]
        rows.append({"date": d, "ret": eq.iloc[k] / eq.iloc[k - 1] - 1,
                     "open_risk": held["risk"].sum() / eq.iloc[k - 1], "positions": len(held),
                     "opened_today": len(opened), "calls": int((held["kind"] == "call").sum()),
                     "puts": int((held["kind"] == "put").sum()),
                     "symbols": ",".join(sorted(held["symbol"].unique()))})
    t = pd.DataFrame(rows).set_index("date")
    t.index = pd.DatetimeIndex(t.index).tz_localize(None)
    f = feat.copy()
    f.index = pd.DatetimeIndex(f.index).tz_localize(None)
    return t.join(f, how="left")


def main() -> int:
    from .data import load_prices
    from .market import prefetch, load as load_market
    from .backtest import run_backtest
    from .models.challengers import load_file
    from .stress import CHALLENGERS, MissFills, champion

    years = 7.0
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    prices = load_prices(universe, years=years + BACKTEST.warmup_years, source="yfinance", use_cache=False)
    prefetch(years=years + BACKTEST.warmup_years + 1)
    try:
        mk = load_market()
        vix = mk["vix"] if "vix" in mk else None
    except Exception:
        vix = None
    key, file = champion()
    cls = load_file(CHALLENGERS / f"{file}.py", file)
    trade = {k: prices[k] for k in WATCHLIST if k in prices}
    extra = {k: v for k, v in prices.items() if k not in trade}
    feat = features(prices, vix)
    out = {"champion": key}
    runs = {"normal": ({}, None), "prices_2x": ({"slippage_pct": BACKTEST.slippage_pct * 2}, None),
            "missed_fills": ({}, 0.25)}
    tables = {}
    for name, (btover, miss) in runs.items():
        bt = replace(BACKTEST, years=years, **btover)
        res = run_backtest(trade, model_factory=cls, bt=bt, train_prices=extra, overlay=MissFills(miss) if miss else None)
        t = day_table(res, prices, feat)
        tables[name] = t
        bad = t[t["ret"] <= -0.035].sort_values("ret")
        normal_days = t[t["ret"] > -0.035]
        out[name] = {
            "total_return": round(float(res["full"]["total_return"]), 4),
            "worst_days": [{"date": str(d.date()), **{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                                       for k, v in r.items()}} for d, r in bad.iterrows()],
            "typical_day": {c: round(float(normal_days[c].median()), 4) for c in
                            ["open_risk", "positions", "spy_gap", "spy_vol20", "vix_prev", "spy_5d"] if c in t},
            "share_of_days_open_risk_over": {str(x): round(float((t["open_risk"] > x).mean()), 4) for x in (0.06, 0.08, 0.10)},
        }
        # how often the bad-day conditions occur on all days (so a targeted rule's reach can be judged)
        out[name]["condition_frequency"] = {
            "vix_prev>25": round(float((t.get("vix_prev", pd.Series(dtype=float)) > 25).mean()), 4),
            "spy_vol20>0.25": round(float((t["spy_vol20"] > 0.25).mean()), 4),
            "spy_gap<-1%": round(float((t["spy_gap"] < -0.01).mean()), 4),
        }
    print("DAYLOSSES_JSON_BEGIN")
    print(json.dumps(out, indent=1, default=str))
    print("DAYLOSSES_JSON_END")
    return 0


if __name__ == "__main__":
    sys.exit(main())
