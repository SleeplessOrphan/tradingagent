"""Market playbook: when do we beat the S&P 500, when do we lag, and which style did best each time?

1. Cuts the 3-year simulation into calendar months. For each month: did the current version beat simply
   holding SPY, and which tested version (earlier champions, bet sizes, brakes, switching rules, add-ons;
   scores/versions.json) did best that month.
2. Reads the market at the START of each month, using only what was known then:
     breadth     share of the 23 training symbols above their 50-day average
     trend       SPY versus its 200-day average
     vix         VIX level; vix_trend = its 20-day change; vix_term = VIX / VIX3M
     rv_iv       SPY's 20-day realised volatility versus VIX (cheap vs dear options)
     rates       20-day change in the 10-year yield; dollar = 20-day dollar return
     leader      which sector fund led over the last 20 days (tech, banks, energy, health, shops, industry)
     events      Fed / CPI / jobs announcements in the coming month
3. For each indicator, splits the months into low / middle / high thirds and records how often we beat SPY
   and which version won most, with the number of months behind it. Entries resting on fewer than 4
   months are dropped.
4. Writes scores/playbook.json (plus scores/playbook.md in plain English) with TODAY's readings and the
   entries they fall into. The account 2 judge sees that each morning as advice.

Caveat (also given to the judge): 36 months is very little, and this is fitted on the same past the
versions were chosen on, so it can easily find patterns that will not repeat. Advisory only; live
results decide.

    python -m agent.playbook --source auto
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SCORE_DIR, TRAIN_UNIVERSE

OUT, MD = SCORE_DIR / "playbook.json", SCORE_DIR / "playbook.md"
SECTORS = {"XLK": "tech", "XLF": "banks", "XLE": "energy", "XLV": "health care", "XLY": "shops", "XLI": "industry"}
WORDS = {
    "breadth": "share of big stocks above their 50-day average",
    "trend": "S&P 500 versus its 200-day average",
    "vix": "market fear (VIX)",
    "vix_trend": "change in market fear over the last month",
    "vix_term": "short-term fear versus 3-month fear (above 1 = stress)",
    "rv_iv": "how much the S&P actually moved versus what options expected",
    "rates": "change in the 10-year interest rate over the last month",
    "dollar": "change in the US dollar over the last month",
    "events": "Fed, inflation and jobs announcements in the coming month",
}
MIN_MONTHS = 4
# One representative per kind of style, so "best" means something (near-duplicates would split the wins)
STYLES = ["v5", "v6", "v7", "trend_cut60", "rule_vix", "brake_soft", "worst_skip55", "earn_075"]
# (bet sizes are left out: a bigger bet "wins" every rising month, which says nothing about style)


def indicators(prices: dict[str, pd.DataFrame], market: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per trading day: every reading uses only data up to that day's close."""
    from . import market as mk

    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in prices.items()}).sort_index()
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None) if getattr(closes.index, "tz", None) else pd.DatetimeIndex(closes.index)
    spy = closes["SPY"]
    out = pd.DataFrame(index=closes.index)
    out["breadth"] = (closes > closes.rolling(50).mean()).where(closes.notna()).mean(axis=1)
    out["trend"] = spy / spy.rolling(200).mean() - 1
    m = mk.load() if market is None else market
    if not m.empty:
        m = m.reindex(m.index.union(out.index)).sort_index().ffill().reindex(out.index)
    vix = m["vix"] if "vix" in m else pd.Series(np.nan, index=out.index)
    out["vix"] = vix
    out["vix_trend"] = vix.pct_change(20)
    out["vix_term"] = vix / m["vix3m"] if "vix3m" in m else np.nan
    out["rv_iv"] = spy.pct_change().rolling(20).std() * np.sqrt(252) / (vix / 100)
    out["rates"] = m["tnx"].diff(20) if "tnx" in m else np.nan
    out["dollar"] = m["usd"].pct_change(20) if "usd" in m else np.nan
    sect = [s for s in SECTORS if s in closes]
    if sect:
        r20 = closes[sect].pct_change(20)
        ok = r20.notna().any(axis=1)
        out["leader"] = None
        out.loc[ok, "leader"] = r20[ok].idxmax(axis=1).map(SECTORS)
    try:
        from .events import macro_dates
        ev = pd.DatetimeIndex(sorted(pd.to_datetime(np.concatenate([np.asarray(v) for v in macro_dates().values()]))))
        out["events"] = [int(((ev > d) & (ev <= d + pd.Timedelta(days=30))).sum()) for d in out.index]
    except Exception:
        out["events"] = np.nan
    return out


def monthly(curves: dict[str, list], spy: list) -> pd.DataFrame:
    """Each version's and SPY's return per calendar month (from the previous month's last value)."""
    def series(c):
        s = pd.Series({pd.Timestamp(d): float(v) for d, v in c}).sort_index()
        return s.groupby(s.index.to_period("M")).last()
    df = pd.DataFrame({k: series(c) for k, c in curves.items()})
    df["SPY"] = series(spy)
    return df.pct_change().iloc[1:]


def build(prices: dict, versions: dict[str, dict], spy_curve: list, base: str = "v7", market=None) -> dict:
    ind = indicators(prices, market)
    versions = {k: v for k, v in versions.items() if k in STYLES or k == base}
    rets = monthly({k: v["curve"] for k, v in versions.items()}, spy_curve).dropna(subset=[base, "SPY"])
    rows = []
    for per, r in rets.iterrows():
        before = ind[ind.index < per.start_time]
        if before.empty:
            continue
        reading = before.iloc[-1]
        vers = r.drop("SPY").dropna()
        best = vers.idxmax()
        rows.append({"month": str(per), "ours": round(float(r[base]), 4), "spy": round(float(r["SPY"]), 4),
                     "beat_spy": bool(r[base] > r["SPY"]), "best": best, "best_return": round(float(vers.max()), 4),
                     **{k: (None if pd.isna(v) else (v if isinstance(v, str) else round(float(v), 4)))
                        for k, v in reading.items()}})
    months = pd.DataFrame(rows)
    entries = []
    for col in [c for c in WORDS if c in months]:
        x = months[col].astype(float)
        if x.notna().sum() < 3 * MIN_MONTHS:
            continue
        lo, hi = x.quantile([1 / 3, 2 / 3])
        for band, mask in (("low", x <= lo), ("middle", (x > lo) & (x <= hi)), ("high", x > hi)):
            entries.append(_entry(months[mask], col, band, float(x[mask].min()), float(x[mask].max()), base, versions))
    if "leader" in months:
        for lead, g in months.groupby("leader"):
            entries.append(_entry(g, "leader", lead, None, None, base, versions))
    entries = [e for e in entries if e and e["months"] >= MIN_MONTHS]
    today = ind.iloc[-1]
    readings = {k: (None if pd.isna(v) else (v if isinstance(v, str) else round(float(v), 4))) for k, v in today.items()}
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "base": base,
            "as_of": str(ind.index[-1].date()), "months": len(months), "beat_spy_months": int(months["beat_spy"].sum()) if len(months) else 0,
            "caveat": ("Fitted on 3 years (about 36 months) that the versions were also chosen on. Small samples "
                       "and hindsight: treat as advice, never as a rule. Live results decide."),
            "today": readings, "today_entries": [e for e in entries if _matches(e, readings)],
            "entries": sorted(entries, key=lambda e: (e["indicator"], e["band"])), "month_table": rows}


def _entry(g: pd.DataFrame, col: str, band: str, lo, hi, base: str, versions: dict) -> dict | None:
    if g.empty:
        return None
    wins = g["best"].value_counts()
    top = wins.index[0]
    name = lambda k: versions.get(k, {}).get("name", k)  # noqa: E731
    return {"indicator": col, "band": band, "range": None if lo is None else [round(lo, 4), round(hi, 4)],
            "months": int(len(g)), "beat_spy_share": round(float(g["beat_spy"].mean()), 3),
            "avg_ours": round(float(g["ours"].mean()), 4), "avg_spy": round(float(g["spy"].mean()), 4),
            "most_often_best": top, "most_often_best_name": name(top), "best_count": int(wins.iloc[0]),
            "about": WORDS.get(col, "sector fund that led the last month")}


def _matches(e: dict, readings: dict) -> bool:
    v = readings.get(e["indicator"])
    if v is None:
        return False
    if e["range"] is None:
        return v == e["band"]
    lo, hi = e["range"]
    return (e["band"] == "low" and v <= hi) or (e["band"] == "high" and v >= lo) or (e["band"] == "middle" and lo <= v <= hi)


def markdown(p: dict) -> str:
    pct = lambda x: "n/a" if x is None else f"{x * 100:+.1f}%"  # noqa: E731
    lines = [f"# Market playbook (as of {p['as_of']})", "", p["caveat"], "",
             f"Over {p['months']} months the current version beat simply holding the S&P 500 in {p['beat_spy_months']}.", "",
             "## Today", ""]
    for e in p["today_entries"]:
        lines.append(f"- **{e['about']}** is {e['band']}: in the {e['months']} months like this we beat the S&P "
                     f"{e['beat_spy_share']:.0%} of the time (us {pct(e['avg_ours'])} a month vs S&P {pct(e['avg_spy'])}); "
                     f"best version most often: {e['most_often_best_name']} ({e['best_count']} of {e['months']}).")
    lines += ["", "## All entries", ""]
    for e in p["entries"]:
        lines.append(f"- {e['about']}, {e['band']}" + (f" ({e['range'][0]:g} to {e['range'][1]:g})" if e["range"] else "") +
                     f": {e['months']} months, beat S&P {e['beat_spy_share']:.0%}, us {pct(e['avg_ours'])} vs S&P "
                     f"{pct(e['avg_spy'])}, best most often: {e['most_often_best_name']}.")
    return "\n".join(lines) + "\n"


def for_judge(path: Path = OUT, champion_version: str | None = None) -> dict | None:
    """Today's readings and matching entries, compact, for the AI judge's briefing.
    Only when the playbook was measured on the version that is trading: an older one (the v7 playbook on
    estimated option prices, 29 Nov 2026) is not given to the judge at all (Kirsten agreed, 29 Nov 2026)."""
    try:
        p = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if champion_version is None:
        try:
            champion_version = json.loads((SCORE_DIR / "champion.json").read_text()).get("champion")
        except (OSError, ValueError):
            champion_version = None
    if not champion_version or p.get("base") != champion_version:
        return None
    keep = ("indicator", "band", "months", "beat_spy_share", "avg_ours", "avg_spy", "most_often_best_name")
    return {"as_of": p.get("as_of"), "caveat": p.get("caveat"), "today_readings": p.get("today"),
            "matching_entries": [{k: e.get(k) for k in keep} for e in p.get("today_entries", [])]}


def current_base(versions: dict[str, dict]) -> str:
    """The tested version that is the current champion, so the playbook follows promotions.
    A new champion that has not been through the versions run yet falls back to the newest one there."""
    try:
        from .models import champion_key
        from .regimes import BASE, VERSIONS
        key = champion_key()
        for vid, (_, stem) in VERSIONS.items():
            if stem == key and vid in versions:
                return vid
        for vid, v in versions.items():
            if v.get("file") == key or v.get("model_key") == key:
                return vid
        return BASE if BASE in versions else next(iter(versions))
    except Exception:
        return "v7"


def qqq_closes(prices: dict) -> list:
    """[[date, close], ...] for QQQ, for the dashboard's Nasdaq-100 line. Empty if QQQ is missing."""
    df = prices.get("QQQ")
    if df is None or not len(df):
        return []
    c = df["close"].astype(float).dropna()
    return [[str(pd.Timestamp(d).date()), round(float(v), 4)] for d, v in c.items()]


def run(source: str = "auto") -> dict:
    from .data import load_prices
    from .events import prefetch_earnings

    versions = {v["id"]: v for v in json.loads((SCORE_DIR / "versions.json").read_text()).get("versions", [])}
    bench = pd.read_csv(SCORE_DIR / "champion_backtest" / "benchmark.csv")
    spy_curve = list(zip(bench["date"], bench["spy_buy_and_hold"]))
    prices = load_prices(tuple(TRAIN_UNIVERSE), years=4.5, source=source)
    if source != "synthetic":
        prefetch_earnings(["SPY"])   # also refreshes the VIX / yield / dollar cache
    p = build(prices, versions, spy_curve, base=current_base(versions))
    try:   # the dashboard's "Today's market" panel (agent/market_now.py); never stops the playbook
        from .market_now import EXTRA_FUNDS, build as market_now, load_world
        extra, world = {}, {}
        if source != "synthetic":
            try:   # panel-only prices: never added to the training names
                extra = load_prices(EXTRA_FUNDS, years=1.5, source=source)
            except Exception:
                extra = {}
            world = load_world()
        p["market_now"] = market_now(prices, extra=extra, world=world)
    except Exception as exc:
        p["market_now"] = {"error": repr(exc)[:200]}
    # Nasdaq-100 (QQQ) closes for the dashboard's second "line to beat" (Kirsten, 1 Dec 2026)
    p["benchmarks"] = {"qqq": qqq_closes(prices)}
    OUT.write_text(json.dumps(p, indent=1, default=str))
    MD.write_text(markdown(p))
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the market playbook")
    ap.add_argument("--source", default="auto")
    a = ap.parse_args(argv)
    p = run(a.source)
    print(markdown(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
