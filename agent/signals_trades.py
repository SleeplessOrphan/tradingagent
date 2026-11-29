"""Per-trade check of the unusual signals (research): for every trade v9 really made (real option prices, all 5
start dates pooled, the same trade counted once), was the signal "on" when it was placed, and how did those
trades do compared with the rest? Much steadier than whole-run totals, which swing on a handful of big winners.

    python -m agent.signals_trades     # reads scores/signals_study_s*.json and data/signals/, writes
                                       # scores/signals_trades.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import SCORE_DIR
from . import signals as S


def v9_trades() -> pd.DataFrame:
    rows = []
    for f in sorted(SCORE_DIR.glob("signals_study_s*.json")):
        d = json.loads(f.read_text())
        for r in d["results"]:
            if r["id"] == "v9" and r.get("trade_list"):
                for t in r["trade_list"]:
                    rows.append({**t, "offset": d["offset"]})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t = t[t["exit_price"].notna() & (t["occ"].astype(str).str.len() > 0)]     # closed, real-priced
    t = t.drop_duplicates(["date", "symbol", "kind", "occ"])
    t["ret"] = t["exit_price"] / t["price"] - 1
    t["date"] = pd.to_datetime(t["date"])
    t["fc_date"] = t["date"] - pd.offsets.BDay(1)            # the forecast's close: what was known
    return t.reset_index(drop=True)


def flags(t: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    fomc = set(S._event_days(("fomc",)))
    macro = set(S._event_days(("fomc", "cpi", "jobs")))
    out["Fed decision today or tomorrow"] = t["date"].map(lambda d: d in fomc or d + pd.offsets.BDay(1) in fomc)
    out["Fed / CPI / jobs today or tomorrow"] = t["date"].map(lambda d: d in macro or d + pd.offsets.BDay(1) in macro)
    out["day after a Fed decision"] = t["fc_date"].map(lambda d: d in fomc)
    ov = S.OptionVolume()
    ov.load()
    def vx(r, col):
        x = ov._get(r.symbol, r.fc_date)
        return np.nan if x is None else x[col]
    cx = t.apply(lambda r: vx(r, "call_x"), axis=1)
    px = t.apply(lambda r: vx(r, "put_x"), axis=1)
    calls = t["kind"] == "call"
    mine = np.where(calls, cx, px)
    out["our side's option buying >= 2x usual"] = pd.Series(mine >= 2, index=t.index)
    out["our side's option buying >= 1.5x usual"] = pd.Series(mine >= 1.5, index=t.index)
    out["our side's option buying < 0.7x usual"] = pd.Series(mine < 0.7, index=t.index)
    out["_has_volume"] = pd.Series(~np.isnan(mine), index=t.index)
    tp = S._read_csv("trump_posts.csv")
    if not tp.empty:
        c = tp.set_index("date")["tariff_posts"]
        out["2+ Trump tariff posts the day before"] = t["fc_date"].map(lambda d: c.get(d, 0) >= 2)
        out["_has_posts"] = t["fc_date"] <= tp["date"].max()
    iw = S.InsiderWave()
    iw.load()
    if len(iw.wave):
        out["market-wide insider buying >= 2x usual"] = t["fc_date"].map(lambda d: (iw._w(d) or 0) >= 2)
        out["_has_insider"] = t["fc_date"] <= iw.wave.index.max()
    sf = S.SearchFear()
    sf.load()
    if len(sf.ratio):
        out["'stock market crash' searches >= 2x usual"] = t["fc_date"].map(
            lambda d: bool(len(sf.ratio.loc[:d]) and sf.ratio.loc[:d].iloc[-1] >= 2))
    return out


def summarise(t: pd.DataFrame) -> dict:
    fl = flags(t)
    rng = np.random.default_rng(0)
    res = []
    for name, on in fl.items():
        if name.startswith("_"):
            continue
        cover = fl.get("_has_volume" if "option buying" in name else "_has_posts" if "tariff" in name
                       else "_has_insider" if "insider" in name else "", pd.Series(True, index=t.index))
        sub = t[cover.astype(bool)]
        on = on[cover.astype(bool)].astype(bool)
        a, b = sub.loc[on, "ret"], sub.loc[~on, "ret"]
        if len(a) == 0:
            res.append({"signal": name, "on": 0})
            continue
        # how often would a random pick of the same number of trades do this badly (or well)?
        diff = a.mean() - b.mean()
        sims = [rng.choice(sub["ret"].values, len(a), replace=False).mean() - sub["ret"].mean() for _ in range(4000)]
        p = float(np.mean(np.abs(sims) >= abs(a.mean() - sub["ret"].mean())))
        res.append({"signal": name, "on": int(len(a)), "off": int(len(b)),
                    "avg_return_on": round(float(a.mean()), 4), "avg_return_off": round(float(b.mean()), 4),
                    "win_rate_on": round(float((a > 0).mean()), 3), "win_rate_off": round(float((b > 0).mean()), 3),
                    "difference": round(float(diff), 4), "chance_it_is_luck": round(p, 3)})
    return {"trades": int(len(t)), "first": str(t["date"].min().date()), "last": str(t["date"].max().date()),
            "avg_return_all": round(float(t["ret"].mean()), 4), "win_rate_all": round(float((t["ret"] > 0).mean()), 3),
            "signals": res}


def main() -> int:
    t = v9_trades()
    if t.empty:
        print("no v9 trades with exit prices yet")
        return 1
    out = summarise(t)
    (SCORE_DIR / "signals_trades.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
