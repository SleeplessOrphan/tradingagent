"""Weekly table for the next-week market-type forecaster: one row per trading week (Monday to Friday).

Label of a week (the repo's quarter rule from agent.quarter_blocks, scaled from a ~63-day quarter to a 5-day week):
  jumpy  - daily moves add up to 15%/yr or more, or the S&P fell 2.25% or more from a high inside the week
           (quarter rule: 8% dip; 8% x sqrt(5/63) = 2.25%)
  flat   - not jumpy and the S&P ended the week less than 0.85% up or down (quarter rule: 3%; 3% x sqrt(5/63))
  calm   - not jumpy and moved more than that: a steady climb or slide (the quarter rule calls it "smooth")
Every week is measured from the last close before it, like the quarter rule.

Two kinds of inputs:
  observed  - known only once a week is over (returns, jumpiness, VIX, yields...)
  known     - on the calendar in advance (Fed, inflation and jobs report days, option expiry, holidays,
              earnings season, big IPOs, US elections), so the forecaster may use NEXT week's values
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
REPO = Path(__file__).resolve().parents[2]
JUMPY_VOL, WEEK_DIP, WEEK_FLAT = 0.15, 0.0225, 0.0085
KINDS = ["calm", "flat", "jumpy"]
BIG_IPO = 1e9   # dollars raised; "big" IPO

OBSERVED = ["ret_w", "vol_w", "dip_w", "lab_calm", "lab_flat", "lab_jumpy", "vol_20d", "vol_60d", "vix", "vix_chg_w",
            "vix_term", "tnx_chg_w", "dist_ma50", "dist_ma200", "dd_52w", "ret_4w", "jumpy_share_8w"]
KNOWN = ["n_days", "fomc", "cpi", "jobs", "opex", "quad_witch", "month_end", "quarter_end", "earn_season",
         "holiday_short", "ipo_big_n", "ipo_big_usd", "ipo_all_n", "election", "first_week_year"]
IPO_COLS = ["ipo_big_n", "ipo_big_usd", "ipo_all_n"]


def _dates(name: str) -> pd.DatetimeIndex:
    s = set()
    f = DATA / f"{name}.csv"
    if f.exists():
        s |= set(pd.to_datetime(pd.read_csv(f)["date"]).tolist())
    ev = REPO / "agent" / "event_dates.json"   # the repo's own list (2019 on) fills any gaps
    if ev.exists():
        s |= set(pd.to_datetime(json.loads(ev.read_text()).get(name, [])).tolist())
    if name in ("cpi", "jobs") and not (DATA / f"{name}.csv").exists():
        s |= set(_rule_dates(name))
    return pd.DatetimeIndex(sorted(s))


def _rule_dates(name: str, before: str = "2019-01-01") -> list[pd.Timestamp]:
    """Approximate dates for years the free lists don't cover (BLS refuses automated downloads).
    jobs: BLS releases on the third Friday after the week holding the 12th of the previous month (matches the
          real week 93% of the time on 2019-2026 dates).  cpi: the week holding the 11th (91% on 2019-2026)."""
    out = []
    for y in range(2004, pd.Timestamp(before).year):
        for m in range(1, 13):
            if name == "jobs":
                py, pm = (y, m - 1) if m > 1 else (y - 1, 12)
                d12 = pd.Timestamp(py, pm, 12)
                sat = d12 + pd.Timedelta(days=(5 - d12.weekday()) % 7)
                out.append(sat + pd.Timedelta(days=20))
            else:
                out.append(pd.Timestamp(y, m, 11))
    return out


def _label(path: pd.Series) -> tuple[str, float, float, float]:
    move = float(path.iloc[-1] / path.iloc[0] - 1)
    vol = float(path.pct_change().std() * np.sqrt(252)) if len(path) > 2 else 0.0
    dip = float((path / path.cummax() - 1).min())
    k = "jumpy" if vol >= JUMPY_VOL or dip <= -WEEK_DIP else ("flat" if abs(move) < WEEK_FLAT else "calm")
    return k, move, vol, dip


def elections() -> list[pd.Timestamp]:
    """US general elections: the Tuesday after the first Monday of November, even years."""
    out = []
    for y in range(2004, 2031, 2):
        d = pd.Timestamp(y, 11, 2)
        while d.weekday() != 1:
            d += pd.Timedelta(days=1)
        out.append(d)
    return out


def build() -> pd.DataFrame:
    px = pd.read_csv(DATA / "prices.csv", parse_dates=["date"]).set_index("date").sort_index()
    spx = px["GSPC"].dropna()
    days = spx.index
    wk = days.to_period("W-FRI")
    ret = spx.pct_change()
    vix = px["VIX"].reindex(days).ffill()
    vix3m = px["VIX3M"].reindex(days).ffill() if "VIX3M" in px else pd.Series(np.nan, index=days)
    tnx = px["TNX"].reindex(days).ffill() if "TNX" in px else pd.Series(np.nan, index=days)
    vol20 = ret.rolling(20).std() * np.sqrt(252)
    vol60 = ret.rolling(60).std() * np.sqrt(252)
    ma50, ma200 = spx.rolling(50).mean(), spx.rolling(200).mean()
    hi52 = spx.rolling(252, min_periods=60).max()

    from agent.events import holidays, opex_dates
    hol = pd.DatetimeIndex(holidays("2004-01-01", "2030-12-31"))
    opex = pd.DatetimeIndex(opex_dates("2004-01-01", "2030-12-31"))
    fomc, cpi, jobs = _dates("fomc"), _dates("cpi"), _dates("jobs")
    ipo = pd.read_csv(DATA / "ipos.csv") if (DATA / "ipos.csv").exists() else pd.DataFrame(columns=["date", "deal_size"])
    ipo["date"] = pd.to_datetime(ipo["date"])
    ipo["wk"] = ipo["date"].dt.to_period("W-FRI")
    big = ipo[ipo["deal_size"] >= BIG_IPO]
    elec = pd.DatetimeIndex(elections())

    # every calendar week from the first to the week after the last close, so next week exists for the forecast
    weeks = pd.period_range(wk[0], wk[-1] + 1, freq="W-FRI")
    rows = []
    for w in weeks:
        bdays = pd.bdate_range(w.start_time, w.end_time.normalize())
        tdays = bdays[~bdays.isin(hol)]
        r = {"week": w, "start": w.start_time.normalize(), "n_days": len(tdays)}
        inwk = lambda idx: int(((idx >= w.start_time) & (idx <= w.end_time)).any())  # noqa: E731
        r.update(fomc=inwk(fomc), cpi=inwk(cpi), jobs=inwk(jobs), opex=inwk(opex),
                 quad_witch=int(inwk(opex) and w.end_time.month in (3, 6, 9, 12)),
                 election=inwk(elec), first_week_year=int(w.start_time.month == 1 and w.start_time.day <= 7 or
                                                           w.end_time.month == 1 and w.end_time.day <= 7))
        nxt = w.end_time + pd.Timedelta(days=3)
        r["month_end"] = int(nxt.month != w.start_time.month or w.end_time.month != w.start_time.month)
        r["quarter_end"] = int(r["month_end"] and w.start_time.month in (3, 6, 9, 12))
        # earnings season: big US companies mostly report 2-6 weeks after a quarter ends
        qend = (w.end_time.to_period("Q") - 1).end_time
        r["earn_season"] = int(14 <= (w.end_time - qend).days <= 45)
        r["holiday_short"] = int(len(tdays) < 5)
        r["ipo_big_n"] = int((big["wk"] == w).sum())
        r["ipo_big_usd"] = float(np.log1p(big.loc[big["wk"] == w, "deal_size"].sum() / 1e6))
        r["ipo_all_n"] = int((ipo["wk"] == w).sum())
        inside = spx[wk == w]
        if len(inside):
            before = spx[spx.index < w.start_time]
            path = pd.concat([before.iloc[-1:], inside]) if len(before) else inside
            k, move, vol, dip = _label(path)
            last = inside.index[-1]
            vb = vix[vix.index < w.start_time]
            tb = tnx[tnx.index < w.start_time]
            r.update(kind=k, ret_w=move, vol_w=vol, dip_w=dip, vol_20d=vol20[last], vol_60d=vol60[last], vix=vix[last],
                     vix_chg_w=(vix[last] / vb.iloc[-1] - 1) if len(vb) else 0.0,
                     vix_term=(vix[last] / vix3m[last]) if pd.notna(vix3m[last]) else np.nan,
                     tnx_chg_w=(tnx[last] - tb.iloc[-1]) if len(tb) else 0.0,
                     dist_ma50=spx[last] / ma50[last] - 1, dist_ma200=spx[last] / ma200[last] - 1,
                     dd_52w=spx[last] / hi52[last] - 1, last_day=last)
        rows.append(r)
    df = pd.DataFrame(rows).set_index("week")
    for k in KINDS:
        df[f"lab_{k}"] = (df["kind"] == k).astype(float).where(df["kind"].notna())
    df["ret_4w"] = (1 + df["ret_w"]).rolling(4).apply(np.prod, raw=True) - 1
    df["jumpy_share_8w"] = df["lab_jumpy"].rolling(8).mean()
    df["vix_term"] = df["vix_term"].fillna(1.0)   # VIX3M starts in late 2007
    df["y"] = df["kind"].map({k: i for i, k in enumerate(KINDS)})
    return df
