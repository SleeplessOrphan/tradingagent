"""Practice books for the tech ideas #178 and #187 (Kirsten, 1 Dec 2026). Log only, never sent to a broker.

Research (30 Nov, real option prices on 18 tech names, scored inside v14's bad spells; report in the project folder
crazy-ideas/switch-in-study/tech-ideas-report.md):
- #187 cybersecurity calls after a big AI launch: tariff crash (Dec 2024-Jun 2025) +16.5% from 5/5 start days,
  but -5.7% in early 2024.
- #178 cybersecurity calls after a burst of hacking news: tariff crash +8.3% (5/5), whole period +22%.

Rules, the same as the research:
- #178: when public interest in hacks jumps (Wikipedia reads of "Data breach" + "Ransomware" at least 1.5x their
  usual, or Hacker News stories about breaches/hacks at least 1.5x their usual week), buy a call on the cybersecurity
  name that rose most over the last 20 days. 2% out of the money, about 35 days, sold after 10 trading days or at a
  50% loss. A day's reads are only known the next day, and a week's stories from the Monday after it.
- #187: on the first trading day after a big AI model launch, buy calls on CrowdStrike, Palo Alto Networks and
  Zscaler; sold after 5 trading days or at a 50% loss. Launches: the research's list of 20 big releases, plus any
  day when Wikipedia reads of ChatGPT, Claude and Gemini together jump to at least 2x their usual (catches new ones).

Same practice-book settings as agent/shadow_crazy.py: $100k, 2.3% a trade, at most 5 open and 25% at risk, real daily
stock closes, Black-Scholes option prices (implied vol = 20-day realised x 1.15, floor 12%), 3% slippage each way.
Every outside download is optional: if it fails the book simply finds no signal that day.
"""
from __future__ import annotations

import time
from datetime import date, timedelta

import pandas as pd

from . import shadow_crazy as sc

CYBER = ("CRWD", "PANW", "ZS", "FTNT", "OKTA", "NET")
LAUNCH_BUYS = ("CRWD", "PANW", "ZS")
# Big public AI model releases used in the research (dates as announced)
AI_LAUNCHES = ("2024-02-15", "2024-03-04", "2024-05-13", "2024-06-20", "2024-09-12", "2024-12-05", "2024-12-11",
               "2025-01-20", "2025-01-31", "2025-02-24", "2025-02-27", "2025-03-25", "2025-04-05", "2025-04-16",
               "2025-05-22", "2025-08-05", "2025-08-07", "2025-09-29", "2025-11-18", "2025-11-24")
HACK_PAGES = ("Data_breach", "Ransomware")
AI_PAGES = ("ChatGPT", "Claude_(language_model)", "Gemini_(language_model)")
IDEAS = {
    "cyber178": {"n": 178, "name": "#178 cyber calls after hack news",
                 "rule": "When hacking news jumps, buy a call on the strongest cybersecurity name (10-day hold)."},
    "cyber187": {"n": 187, "name": "#187 cyber calls after AI launches",
                 "rule": "The day after a big AI model launch, buy calls on CrowdStrike, Palo Alto and Zscaler (5-day hold)."},
}
UA = {"User-Agent": "tradingagent-research/1.0 (personal research project)"}


# ------------------------------------------------------------------ outside data (optional)
def wiki_daily(pages, since: str) -> pd.Series:
    """Sum of daily Wikipedia reads of `pages` (empty if the download fails)."""
    import requests

    total = None
    for p in pages:
        url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
               f"{requests.utils.quote(p, safe='')}/daily/{since.replace('-', '')}/{date.today():%Y%m%d}")
        try:
            r = requests.get(url, headers=UA, timeout=30)
            if not r.ok:
                continue
            s = pd.Series({pd.Timestamp(i["timestamp"][:8]): i["views"] for i in r.json().get("items", [])}, dtype=float)
            total = s if total is None else total.add(s, fill_value=0)
        except Exception:
            continue
        time.sleep(0.5)
    return total if total is not None else pd.Series(dtype=float)


def hn_weekly(words, since: str) -> pd.Series:
    """Weekly count of Hacker News stories (50+ points) matching any of `words`, indexed by week start (Monday)."""
    import requests

    weeks = pd.date_range(pd.Timestamp(since) - pd.Timedelta(days=pd.Timestamp(since).weekday()), date.today(), freq="W-MON")
    out = {}
    for a, b in zip(weeks[:-1], weeks[1:]):
        n = 0
        for w in words:
            try:
                r = requests.get("https://hn.algolia.com/api/v1/search", timeout=30, headers=UA, params={
                    "query": w, "tags": "story", "hitsPerPage": 0,
                    "numericFilters": f"created_at_i>={int(a.timestamp())},created_at_i<{int(b.timestamp())},points>=50"})
                n += int(r.json().get("nbHits") or 0) if r.ok else 0
            except Exception:
                pass
        out[a] = n
    return pd.Series(out, dtype=float)


def fetch_signals(start: str) -> dict:
    """Everything the two rules need, from 180 days before `start` (for the 'usual' levels). Never raises."""
    since = (pd.Timestamp(start) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    out = {}
    for key, f in (("hack_wiki", lambda: wiki_daily(HACK_PAGES, since)),
                   ("hack_hn", lambda: hn_weekly(("breach", "hacked"), since)),
                   ("ai_wiki", lambda: wiki_daily(AI_PAGES, since))):
        try:
            out[key] = f()
        except Exception:
            out[key] = pd.Series(dtype=float)
    return out


# ------------------------------------------------------------------ signals (only what was public before the day)
def _jump(s: pd.Series, x: float, win: int, min_periods: int) -> pd.Series:
    s = s.sort_index()
    return s >= x * s.shift(1).rolling(win, min_periods=min_periods).median()


def daily_flag_days(s: pd.Series, x: float, days) -> set:
    """Trading days whose previous 1-4 calendar days include a jump (a day's reads are published after that day)."""
    if s is None or s.empty:
        return set()
    hits = s.index[_jump(s, x, 60, 30)]
    return {d for d in days if any(d - pd.Timedelta(days=4) <= h < d for h in hits)}


def weekly_flag_days(s: pd.Series, x: float, days) -> set:
    """Trading days in the week after a week with a jump (usable from the Monday after the week ends)."""
    if s is None or s.empty:
        return set()
    hits = s.index[_jump(s, x, 12, 6)]
    return {d for d in days if any(h + pd.Timedelta(days=7) <= d < h + pd.Timedelta(days=14) for h in hits)}


def launch_days(days, ai_wiki: pd.Series | None = None) -> set:
    days = sorted(days)
    out = set()
    for x in AI_LAUNCHES:
        nxt = [d for d in days if d > pd.Timestamp(x)]
        if nxt:
            out.add(nxt[0])
    return out | daily_flag_days(ai_wiki, 2.0, days)


# ------------------------------------------------------------------ the two practice books
def _strongest(b: sc.Book, i: int, names) -> str | None:
    if i < 20:
        return None
    r = (b.cl[list(names)].iloc[i] / b.cl[list(names)].iloc[i - 20] - 1).dropna()
    return str(r.idxmax()) if len(r) else None


def simulate(cl: pd.DataFrame, start: str, idea: str, signal_days: set) -> dict:
    days = [d for d in cl.index if d >= pd.Timestamp(start)]
    b = sc.Book(cl)
    curve = []
    for day in days:
        i = cl.index.get_loc(day)
        b.step(day, i)
        if day in signal_days:
            if idea == "cyber178":
                s = _strongest(b, i, [c for c in CYBER if c in cl])
                if s:
                    b.buy(s, sc._strike(float(cl.at[day, s]), 0.02), day, i, hold=10, why="hacking news jumped")
            else:
                for s in LAUNCH_BUYS:
                    if s in cl:
                        b.buy(s, sc._strike(float(cl.at[day, s]), 0.02), day, i, hold=5, why="day after a big AI launch")
        curve.append([day.date().isoformat(), round(float(b.value(day)), 2)])
    trades = b.closed + b.open
    for t in trades:
        if t["pnl"] is None:
            t["open_pnl"] = round(t.get("last_price", t["entry_price"]) * (1 - sc.SLIP) * 100 * t["qty"] - t["cost"], 2)
    trades = sorted(({k: v for k, v in t.items() if not k.startswith("_")} for t in trades), key=lambda t: t["date"])
    info = IDEAS[idea]
    return {"id": idea, "n": info["n"], "name": info["name"], "rule": info["rule"], "magic8": None,
            "curve": curve, "return": float(curve[-1][1] / sc.BOOK - 1) if curve else None,
            "trades": len(trades), "closed": len(b.closed), "open": len(b.open),
            "wins": sum(1 for t in b.closed if t["pnl"] > 0), "entries": trades[-30:]}


def run(prices: dict, start: str, signals: dict | None = None) -> list[dict]:
    """Both books; `prices` must hold the cybersecurity names. `signals` from fetch_signals() (fetched if None)."""
    cols = {s: prices[s]["close"] if isinstance(prices[s], pd.DataFrame) else prices[s] for s in CYBER if s in prices}
    cl = pd.DataFrame(cols).astype(float).sort_index()
    if getattr(cl.index, "tz", None) is not None:
        cl.index = cl.index.tz_localize(None)
    cl = cl.ffill()
    signals = fetch_signals(start) if signals is None else signals
    days = list(cl.index)
    hack = (daily_flag_days(signals.get("hack_wiki"), 1.5, days) | weekly_flag_days(signals.get("hack_hn"), 1.5, days))
    launch = launch_days(days, signals.get("ai_wiki"))
    out = []
    for idea, sig in (("cyber178", hack), ("cyber187", launch)):
        try:
            out.append(simulate(cl, start, idea, sig))
        except Exception as exc:
            out.append({"id": idea, "name": IDEAS[idea]["name"], "error": repr(exc)})
    return out
