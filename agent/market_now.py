"""Today's market in plain English (Kirsten, 30 Nov 2026): the dashboard's "Today's market" panel.

Built each night by agent/playbook.py from the same prices (the 23 training names, VIX cache, Google
"stock market crash" searches) and saved in scores/playbook.json under "market_now". Description only: it
reads the market through the lenses the project already uses and quotes what past studies found for that
kind of market. It never changes what any version trades, and it is not a switching rule.

Lenses
  trend      S&P (SPY) versus its 20-, 50- and 200-day averages; last week / month; fall from its 1-year high
  jumpiness  last 20 days' volatility (yearly) and average daily move, versus the past year
  fear       VIX level and its change over 20 days; crash-search reading (2x usual = the pause)
  together   average correlation of the 23 names' daily moves over 20 days versus its past-year median,
             plus the share of names above their 50-day average
  tech       QQQ versus SPY over 20 days; which sector fund led over 20 days
  breadth    equal-weight S&P (RSP) and small companies (Russell 2000, IWM) versus the S&P over 20 days
  world      last day and last month for Japan (Nikkei 225), Hong Kong (Hang Seng), the UK (FTSE 100) and Europe
             (Euro Stoxx 50). Context only: Alpaca trades US-listed securities, so we can't trade those markets
             directly, and research/world_markets.py found whether an overnight move there tells us anything
  kind       the dashboard's quarter label applied to the last 3 months (jumpy: volatility >= 15% a year or a
             fall of 8% or more from a high; flat: moved less than 3%; smooth: otherwise)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

SECTORS = {"XLK": "tech", "XLF": "banks", "XLE": "energy", "XLV": "health care", "XLY": "shops", "XLI": "industry"}
JUMPY_VOL, JUMPY_DIP, FLAT_MOVE = 0.15, 0.08, 0.03   # the same rule as agent/quarter_blocks.py
PAUSE_X = 2.0
# Extra prices loaded only for this panel (never for training): US-listed funds and the world indices themselves.
EXTRA_FUNDS = ("RSP",)
WORLD = {"^N225": "Japan (Nikkei 225)", "^HSI": "Hong Kong (Hang Seng)", "^FTSE": "UK (FTSE 100)",
         "^STOXX50E": "Europe (Euro Stoxx 50)"}

# What past studies found for each kind of market (hand-entered from the 30 Nov 2026 studies; hindsight, real
# option prices, Jan 2024 to Oct 2026). Sources: research/results/market_types.md, the crazy-ideas switch-in study
# (stretch B1 = tariff crash Dec 2024-Jun 2025, B2 = calm slide Jul 2025-Mar 2026), the crash-search pause study.
SUITS = {
    "jumpy": [
        "Main system: weakest here. In the 5 jumpy quarters since 2024, v11 won 2 and lost about $5,400 overall.",
        "Magic ideas in the closest past match (the tariff crash, Dec 2024 to Jun 2025): #54 +3.1%, #62 +1.6%, "
        "#138 +0.1%, #45 -4.4%.",
    ],
    "smooth_up": [
        "Main system: its best market. v11 won 2 of the 4 steady quarters (+$25,900) and v9 won 3 of 4.",
        "Magic ideas were only tested where the main system lost, so there is no fair number for them here.",
    ],
    "slide": [
        "Main system: struggles. In the calm slide of Jul 2025 to Mar 2026 its calls kept getting stopped out.",
        "Magic ideas in that calm slide: #62 +21.5%, #138 +9.1%, #45 +4.2%, #54 +1.4%.",
    ],
    "flat": [
        "Main system: roughly breaks even. v11 won 2 of the 3 flat quarters (+$3,800 in total).",
        "Magic ideas in the calm slide (the nearest match): #62 +21.5%, #138 +9.1%, #45 +4.2%, #54 +1.4%.",
    ],
}
PAUSE_NOTE = ("Crash searches are at {x:.1f}x usual, so the main system buys no new calls. On past days like this, "
              "buying any option lost money (#45 -5.7%, puts -12.3%) and cash did best.")


def _r(x, n=4):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


def _pct(x, n=1):
    return f"{x * 100:+.{n}f}%"


def kind_of(spy: pd.Series) -> dict:
    """The dashboard's quarter label for the last 63 trading days (about 3 months)."""
    s = spy.dropna().iloc[-64:]
    rets = s.pct_change().dropna()
    vol = float(rets.std() * math.sqrt(252)) if len(rets) > 2 else float("nan")
    move = float(s.iloc[-1] / s.iloc[0] - 1)
    dip = float((s / s.cummax() - 1).min())
    if vol >= JUMPY_VOL or dip <= -JUMPY_DIP:
        k = "jumpy"
    elif abs(move) < FLAT_MOVE:
        k = "flat"
    else:
        k = "smooth_up" if move > 0 else "slide"
    return {"kind": k, "move": _r(move), "vol": _r(vol), "dip": _r(dip)}


def _vs_spy(x: pd.Series, spy: pd.Series, n: int = 20):
    """How much x beat (+) or lagged (-) the S&P over the last n trading days, on the S&P's dates."""
    x = x.reindex(spy.index).ffill().dropna()
    if len(x) <= n:
        return None
    s = spy.reindex(x.index)
    return _r((x.iloc[-1] / x.iloc[-n - 1]) / (s.iloc[-1] / s.iloc[-n - 1]) - 1)


def world_readings(world: dict[str, pd.Series] | None) -> list[dict]:
    """Last day's and last month's move for each world index (each on its own trading days)."""
    out = []
    for sym, name in WORLD.items():
        x = (world or {}).get(sym)
        if x is None:
            continue
        x = x.dropna()
        if len(x) < 23:
            continue
        out.append({"symbol": sym, "name": name, "as_of": str(pd.Timestamp(x.index[-1]).date()),
                    "day": _r(x.iloc[-1] / x.iloc[-2] - 1), "month": _r(x.iloc[-1] / x.iloc[-22] - 1),
                    "from_high": _r(x.iloc[-1] / x.iloc[-252:].max() - 1)})
    return out


def readings(closes: pd.DataFrame, market: pd.DataFrame | None = None, crash: float | None = None,
             world: dict[str, pd.Series] | None = None) -> dict:
    """Every reading uses data up to the last close only."""
    closes = closes.sort_index().ffill()
    spy = closes["SPY"].dropna()
    rets = spy.pct_change().dropna()
    last = spy.iloc[-1]
    out = {"as_of": str(pd.Timestamp(spy.index[-1]).date())}
    for n in (20, 50, 200):
        out[f"vs_{n}"] = _r(last / spy.iloc[-n:].mean() - 1) if len(spy) >= n else None
    out["week"] = _r(last / spy.iloc[-6] - 1) if len(spy) > 6 else None
    out["month"] = _r(last / spy.iloc[-22] - 1) if len(spy) > 22 else None
    year = spy.iloc[-252:]
    out["from_high"] = _r(last / year.max() - 1)
    out["high_date"] = str(pd.Timestamp(year.idxmax()).date())
    vol20 = rets.rolling(20).std() * math.sqrt(252)
    out["vol20"] = _r(vol20.iloc[-1])
    out["vol_norm"] = _r(vol20.iloc[-252:].median())
    out["move20"] = _r(rets.iloc[-20:].abs().mean())
    out["move_norm"] = _r(rets.iloc[-252:].abs().mean())
    out["big_days"] = int((rets.iloc[-20:].abs() > 0.01).sum())
    # stocks moving together: average pairwise correlation of daily moves over 20 days (every 5th day for the norm)
    names = [c for c in closes.columns if c not in EXTRA_FUNDS and closes[c].notna().sum() > 60]
    r = closes[names].pct_change().iloc[-272:]

    def avg_corr(w):
        c = w.corr().values
        k = c.shape[0]
        return float((np.nansum(c) - k) / (k * (k - 1))) if k > 1 else float("nan")
    out["corr20"] = _r(avg_corr(r.iloc[-20:]))
    past = [avg_corr(r.iloc[i - 20:i]) for i in range(20, len(r), 5)]
    out["corr_norm"] = _r(float(np.nanmedian(past))) if past else None
    above = (closes[names] > closes[names].rolling(50).mean()).iloc[-1]
    out["breadth"] = _r(float(above.mean()))
    if "QQQ" in closes:
        q = closes["QQQ"].dropna()
        out["qqq_vs_spy"] = _r((q.iloc[-1] / q.iloc[-21]) / (last / spy.iloc[-21]) - 1) if len(q) > 21 else None
    for sym, key in (("RSP", "rsp_vs_spy"), ("IWM", "iwm_vs_spy")):
        if sym in closes:
            out[key] = _vs_spy(closes[sym], spy)
    out["world"] = world_readings(world)
    sect = [s for s in SECTORS if s in closes]
    if sect:
        r20 = closes[sect].iloc[-1] / closes[sect].iloc[-21] - 1
        out["leader"] = SECTORS[r20.idxmax()]
    if market is not None and not market.empty and "vix" in market:
        v = market["vix"].dropna()
        v = v[v.index <= spy.index[-1]]
        if len(v):
            out["vix"] = _r(v.iloc[-1], 2)
            out["vix_change"] = _r(v.iloc[-1] / v.iloc[-21] - 1) if len(v) > 21 else None
    out["crash_search"] = _r(crash, 2) if crash is not None and math.isfinite(crash) else None
    out.update({f"q_{k}": v for k, v in kind_of(spy).items()})
    return out


def words(r: dict) -> dict:
    """Plain-English lines for the panel."""
    k = r.get("q_kind")
    head = {"jumpy": "Jumpy", "smooth_up": "Steady climb", "slide": "Steady slide", "flat": "Flat"}.get(k, "Unclear")
    lines = []
    t = r.get("vs_50")
    if t is not None:
        side = lambda x: "above" if x >= 0 else "below"  # noqa: E731
        lines.append(("Trend", f"The S&P is {abs(t) * 100:.1f}% {side(t)} its 50-day average, "
                      f"{abs(r['vs_20'] or 0) * 100:.1f}% {side(r['vs_20'] or 0)} its 20-day average and "
                      f"{abs(r['vs_200'] or 0) * 100:.1f}% {side(r['vs_200'] or 0)} its 200-day average. "
                      f"Last week {_pct(r['week'] or 0)}, last month {_pct(r['month'] or 0)}, "
                      f"{abs(r['from_high'] or 0) * 100:.1f}% below its high of the past year."))
    if r.get("move20") is not None:
        jumpy = (r["move20"] or 0) > 1.3 * (r["move_norm"] or 1)
        calm = (r["move20"] or 0) < 0.8 * (r["move_norm"] or 0)
        lines.append(("Calm or jumpy", f"{'Jumpy' if jumpy else 'Calm' if calm else 'Normal'}: the average daily move "
                      f"over the last 4 weeks is {r['move20'] * 100:.1f}% (normal for the past year "
                      f"{(r['move_norm'] or 0) * 100:.1f}%); {r['big_days']} of the last 20 days moved more than 1%."))
    fear = []
    if r.get("vix") is not None:
        ch = r.get("vix_change")
        fear.append(f"the VIX (the market's fear gauge) is {r['vix']:.0f}" +
                    (f", {'up' if ch >= 0 else 'down'} {abs(ch) * 100:.0f}% in a month" if ch is not None else ""))
    if r.get("crash_search") is not None:
        fear.append(f"Google searches for \"stock market crash\" are {r['crash_search']:.1f}x usual"
                    + (" (the pause level is 2x)" if r["crash_search"] >= PAUSE_X else ""))
    if fear:
        txt = "; ".join(fear)
        lines.append(("Fear", txt[0].upper() + txt[1:] + "."))
    if r.get("corr20") is not None:
        c, n = r["corr20"], r.get("corr_norm") or 0
        how = "moving together more than usual" if c > n + 0.1 else "moving apart more than usual" if c < n - 0.1 else "moving together about as usual"
        lines.append(("Stocks together or apart", f"Big stocks are {how} (how alike their daily moves are: {c:.2f}, "
                      f"usual {n:.2f}, where 1 = all the same). {round((r.get('breadth') or 0) * 100)}% are above "
                      f"their 50-day average."))
    if r.get("qqq_vs_spy") is not None:
        q = r["qqq_vs_spy"]
        lines.append(("Tech", f"Tech (QQQ) is {'leading' if q > 0.005 else 'lagging' if q < -0.005 else 'level with'} the "
                      f"S&P over the last month ({_pct(q)} against it)."
                      + (f" The sector fund that led: {r['leader']}." if r.get("leader") else "")))
    eq, sm = r.get("rsp_vs_spy"), r.get("iwm_vs_spy")
    if eq is not None or sm is not None:
        how = lambda x: "ahead of" if x > 0.005 else "behind" if x < -0.005 else "level with"  # noqa: E731
        parts = []
        if eq is not None:
            parts.append(f"the equal-weight S&P (RSP, every company counted the same) is {how(eq)} the normal S&P over the "
                         f"last month ({_pct(eq)})" + (", so a few giants are doing the lifting" if eq < -0.01 else
                                                        ", so most stocks are joining in" if eq > 0.01 else ""))
        if sm is not None:
            parts.append(f"small companies (Russell 2000, IWM) are {how(sm)} it ({_pct(sm)})"
                         + (", a sign of confidence" if sm > 0.01 else ", a sign of caution" if sm < -0.01 else ""))
        txt = "; ".join(parts)
        lines.append(("Big or broad", txt[0].upper() + txt[1:] + "."))
    w = r.get("world") or []
    if w:
        lines.append(("World markets", "Last close: " + "; ".join(
            f"{x['name']} {_pct(x['day'])} on the day, {_pct(x['month'])} over a month" for x in w)
            + ". Shown for context only: we can only trade US-listed funds and shares."))
    suits = list(SUITS.get(k, []))
    if (r.get("crash_search") or 0) >= PAUSE_X:
        suits.insert(0, PAUSE_NOTE.format(x=r["crash_search"]))
    label = (f"{head}: over the last 3 months the S&P moved {_pct(r.get('q_move') or 0)}, jumpiness "
             f"{(r.get('q_vol') or 0) * 100:.0f}% a year, biggest fall {abs(r.get('q_dip') or 0) * 100:.1f}%.")
    return {"headline": head, "label": label, "lines": [{"lens": a, "text": b} for a, b in lines], "suits": suits,
            "caveat": ("Description only: nothing here changes what any version trades. 'What has done best' quotes "
                       "past studies on real option prices (Jan 2024 to Oct 2026), judged with hindsight on few periods.")}


def _close(df) -> pd.Series:
    x = (df["close"] if isinstance(df, pd.DataFrame) else df).astype(float)
    idx = pd.DatetimeIndex(x.index)
    x.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return x[~x.index.duplicated(keep="last")].sort_index()


def load_world(years: float = 1.5) -> dict[str, pd.Series]:
    """World index closes from Yahoo Finance (no key). Empty if Yahoo can't be reached; never raises."""
    try:
        import yfinance as yf
        raw = yf.download(list(WORLD), period=f"{max(1, int(years * 365))}d", auto_adjust=True, progress=False,
                          group_by="ticker", threads=False)
        out = {}
        for sym in WORLD:
            try:
                out[sym] = _close(raw[sym]["Close"].dropna())
            except Exception:
                pass
        return {k: v for k, v in out.items() if len(v)}
    except Exception:
        return {}


def build(prices: dict, market: pd.DataFrame | None = None, extra: dict | None = None,
          world: dict[str, pd.Series] | None = None) -> dict:
    """prices: the training names. extra: more US-listed funds for this panel only (RSP). world: index closes."""
    closes = pd.DataFrame({s: _close(df) for s, df in {**(extra or {}), **prices}.items()}).sort_index()
    if market is None:
        try:
            from . import market as mk
            market = mk.load()
        except Exception:
            market = None
    crash = None
    try:
        from .search_signal import ratio
        crash = float(ratio([closes.index[-1]])[0])
    except Exception:
        pass
    r = readings(closes, market, crash, world)
    return {**words(r), "readings": r}
