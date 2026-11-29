"""Plain-English analysis of the current champion, for the "Money over time" section of the dashboard.

Written from templates and the saved numbers only (no AI calls, so it costs nothing). It is rebuilt with
the dashboard, so it follows every promotion and every new backtest automatically. Sources:
  scores/champion.json                    3-year result and the six half-year windows
  scores/champion_backtest/*.csv          daily value, S&P and cash; every simulated trade
  scores/playbook.json                    when we beat or lag the S&P (market readings at each month start)
  scores/attempts.jsonl, regimes.json     what is being tried next
"""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

from .config import BACKTEST, SCORE_DIR


def _csv(p: Path) -> list[dict]:
    try:
        with p.open() as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def _json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _pct(x: float | None, signed: bool = True, digits: int = 0) -> str:
    if x is None:
        return "n/a"
    s = f"{abs(x) * 100:.{digits}f}%"
    return (("+" if x >= 0 else "−") + s) if signed else s


def _money(x: float) -> str:
    return ("−" if x < 0 else "") + f"${abs(x):,.0f}"


def _day(d: str) -> str:
    try:
        return date.fromisoformat(d[:10]).strftime("%-d %b %Y")
    except ValueError:
        return d


def _month(d: str) -> str:
    try:
        return date.fromisoformat(d[:10]).strftime("%b %Y")
    except ValueError:
        return d


def _value_on(series: list[tuple[str, float]], day: str, after: bool = False) -> float | None:
    """Value on the last date <= day (or the first date >= day)."""
    if after:
        return next((v for d, v in series if d >= day), None)
    out = None
    for d, v in series:
        if d > day:
            break
        out = v
    return out


def build(score_dir: Path = SCORE_DIR, attempts: list[dict] | None = None, title: str | None = None,
          backtest_key: str | None = None, backtest_version: str | None = None) -> dict:
    """backtest_key: set when scores/champion_backtest/ still holds an earlier champion's run (after a promotion
    by hand, until the next Improve cycle refreshes it). The text then names that version, not the champion."""
    champ = _json(score_dir / "champion.json", {})
    eq = [(r["date"], float(r["equity"])) for r in _csv(score_dir / "champion_backtest" / "equity.csv")]
    bench = _csv(score_dir / "champion_backtest" / "benchmark.csv")
    spy = [(r["date"], float(r["spy_buy_and_hold"])) for r in bench if r.get("spy_buy_and_hold")]
    cash = [(r["date"], float(r["cash"])) for r in bench if r.get("cash")]
    trades = _csv(score_dir / "champion_backtest" / "trades.csv")
    if len(eq) < 2:
        return {"paragraphs": [], "bullets": {}}
    name = champ.get("champion") or "the current version"
    title = title or champ.get("model_key", "")
    stale = bool(backtest_key and backtest_key != champ.get("model_key"))
    if stale:
        name, title = (backtest_version or "the previous version"), backtest_key
    sections: dict[str, list[str]] = {}

    # ---- headline
    r = eq[-1][1] / eq[0][1] - 1
    rs = spy[-1][1] / spy[0][1] - 1 if spy else None
    rc = cash[-1][1] / cash[0][1] - 1 if cash else None
    dip = _dip(eq)
    sdip = _dip(spy) if spy else None
    verdict = ("ahead of" if rs is not None and r > rs + 0.02 else
               "level with" if rs is not None and abs(r - rs) <= 0.02 else "behind")
    head = (f"{name[0].upper() + name[1:]} ({title}) turned $100,000 into {_money(eq[-1][1])} ({_pct(r)}) between "
            f"{_day(eq[0][0])} and {_day(eq[-1][0])} in the simulation. That is {verdict} simply holding the S&P 500 "
            f"({_pct(rs)})" + (f" and well ahead of cash ({_pct(rc)})" if rc is not None and r > rc else "") + ". "
            f"Its worst dip was {_pct(dip, False)}" +
            (f", against {_pct(sdip, False)} for the S&P, so it {'had a calmer ride' if dip > sdip else 'had a bumpier ride'}"
             if sdip is not None else "") + ".")

    # ---- half-year periods
    per = []
    for w in ([] if stale else champ.get("windows") or []):  # champion.json's windows belong to the champion
        a, b = w["start"], w["end"]
        s0, s1 = _value_on(spy, a, after=True), _value_on(spy, b)
        sr = (s1 / s0 - 1) if s0 and s1 else None
        per.append((a, b, w["total_return"], sr, w.get("trades")))
    if per:
        beat = [p for p in per if p[3] is not None and p[2] > p[3]]
        lines = [f"{_month(a)} to {_month(b)}: {_pct(x)} vs S&P {_pct(s)}" + (f" ({n} trades)" if n is not None else "")
                 for a, b, x, s, n in per]
        sections["Half-year by half-year"] = [f"It beat the S&P in {len(beat)} of {len(per)} half-years."] + lines

    # ---- how it trades
    if trades:
        pnl = [float(t["pnl"]) for t in trades if t.get("pnl")]
        wins, losses = [p for p in pnl if p > 0], [p for p in pnl if p <= 0]
        held, idle, longest, start_idle = _invested(trades, [d for d, _ in eq])
        aw = sum(wins) / len(wins) if wins else 0
        al = -sum(losses) / len(losses) if losses else 0
        how = [f"{len(pnl)} trades in {len(eq) / 252:.0f} years, about {len(pnl) / max(1, len(eq) / 21):.1f} a month. "
               f"{len(wins)} won ({len(wins) / len(pnl):.0%}).",
               f"An average win made {_money(aw)}; an average loss cost {_money(al)}"
               + (f", so one win pays for about {aw / al:.1f} losses." if al else "."),
               f"Money was in a trade on {held:.0%} of days. The longest idle spell was {longest} trading days"
               + (f", from {_day(start_idle)}." if start_idle else ".")]
        sections["How it trades"] = how
        tops = sorted(trades, key=lambda t: -float(t["pnl"] or 0))
        fmt = lambda t: (f"{t['symbol']} {t['kind']} bought {_day(t['entry_date'])}, sold {_day(t['exit_date'])}: "  # noqa: E731
                         f"{_money(float(t['pnl']))} ({_reason(t.get('reason'))})")
        sections["Biggest winners"] = [fmt(t) for t in tops[:3]]
        sections["Biggest losers"] = [fmt(t) for t in tops[::-1][:3] if float(t["pnl"] or 0) < 0]
        months = _best_month(eq)
        if months:
            m, v, key = months
            inm = sorted((t for t in trades if (t.get("exit_date") or "")[:7] == key), key=lambda t: -float(t["pnl"] or 0))
            contrib = ", ".join(f"{t['symbol']} calls" if t["kind"] == "call" else f"{t['symbol']} puts"
                                for t in inm[:3] if float(t["pnl"] or 0) > 0)
            contrib = f"{contrib} closed that month" if contrib else ""
            sections["How it trades"].append(
                f"Its best month was {m} ({_pct(v)}). " + (f"Most of that came from {contrib}." if contrib else ""))

    # ---- strengths and weaknesses
    strong, weak = [], []
    if dip and sdip and dip > sdip:
        strong.append(f"Smaller worst dip than the S&P ({_pct(dip, False)} vs {_pct(sdip, False)}).")
    if trades and al and aw / al >= 2:
        strong.append("Wins are much bigger than losses: the −50% stop caps the damage and winners run for the full hold.")
    if trades and wins and len(wins) / len(pnl) < 0.45:
        weak.append(f"Most trades lose ({1 - len(wins) / len(pnl):.0%}); results depend on a few big winners, "
                    "so there can be long flat or slightly falling stretches between them.")
    if trades and held < 0.6:
        weak.append(f"It sits out {1 - held:.0%} of days. When the market rises steadily without it, it falls behind.")
    pb = _json(score_dir / "playbook.json", {})
    # The playbook is used only when it was measured on the version this text is about. An older one (v7, on
    # estimated option prices) is left out rather than passed off as advice for this version (29 Nov 2026).
    if not pb.get("base") or pb.get("base") != name:
        pb = {}
    pb_note = ""
    ents = [e for e in pb.get("entries", []) if e.get("months", 0) >= 6]
    if ents:
        worst = min(ents, key=lambda e: e["beat_spy_share"])
        best = max(ents, key=lambda e: e["beat_spy_share"])
        weak.append(f"It lags most when {_band(worst)}: it beat the S&P in only {worst['beat_spy_share']:.0%} of "
                    f"those {worst['months']} months{pb_note}. {_best_name(worst)} did best in those months.")
        strong.append(f"It does best when {_band(best)}: it beat the S&P in {best['beat_spy_share']:.0%} of those "
                      f"{best['months']} months.")
    if strong:
        sections["Strengths"] = strong
    if weak:
        sections["Weaknesses"] = weak

    # ---- today
    if pb.get("today_entries"):
        t = pb["today_entries"]
        good = [e for e in t if e["beat_spy_share"] >= 0.5]
        sections["Today's market, from the playbook"] = [
            f"{len(good)} of {len(t)} of today's readings point to months when it usually beat the S&P."] + [
            f"{e['about'][0].upper() + e['about'][1:]} is {e['band']}: beat the S&P {e['beat_spy_share']:.0%} of {e['months']} similar months."
            for e in t[:4]]

    # ---- next
    nxt = []
    tried = [a for a in (attempts or []) if (a.get("plan") or {}).get("title")][-5:]
    if tried:
        nxt.append("The improvement loop's latest ideas: " + "; ".join(
            f"{(a['plan']['title'])} ({_outcome(a.get('outcome'))})" for a in tried) + ".")
    sh = _json(score_dir / "shadow.json", {})
    if sh.get("tracks"):
        nxt.append("Forward-tested on live prices since " + _day(sh.get("start", "")) + ": " +
                   ", ".join(t.get("name", t.get("id", "")) for t in sh["tracks"]) + ".")
    reg = _json(score_dir / "regimes.json", {})
    if reg.get("base") != name:  # research run on an older base version (estimated add-ons): not this version's
        reg = {}
    near = [x for x in reg.get("results", []) if (x.get("gate_vs_v7") or {}).get("failed") and x.get("return") is not None]
    if near:
        n = min(near, key=lambda x: len(x["gate_vs_v7"]["failed"]) * 10 - x["return"])
        nxt.append(f"Closest research near-miss: {n['name']} ({_pct(n['return'])}, worst dip {_pct(n.get('worst_dip'), False)}), "
                   f"held back by {', '.join(_check(c) for c in n['gate_vs_v7']['failed'])}.")
    if nxt:
        sections["What is being tried next"] = nxt
    if stale:
        cv = champ.get("champion") or "the new version"
        head = (f"Note: this is still {name}'s latest automatic run. {cv} took over by hand, and its own run "
                f"replaces this one after the next improvement cycle. ") + head
    rows = [t for t in trades if (t.get("entry_date") or "") >= BACKTEST.real_prices_from]
    real = sum(1 for t in rows if (t.get("occ") or "").strip()) / len(rows) if rows else None
    priced = (f"{real:.0%} of its trades since January 2024 used real option prices"
              if real is not None else "option prices may be estimated")
    return {"headline": head, "sections": sections,
            "note": "Written automatically from the simulation each time the page is rebuilt; " + priced +
                    ". The live accounts are the real test."}


def _dip(series) -> float:
    peak, dip = None, 0.0
    for _, v in series:
        peak = v if peak is None else max(peak, v)
        dip = min(dip, v / peak - 1)
    return dip


def _invested(trades, days):
    held = set()
    for t in trades:
        a, b = (t.get("entry_date") or "")[:10], (t.get("exit_date") or days[-1])[:10]
        held.update(d for d in days if a <= d <= b)
    longest, run, start, cur = 0, 0, None, None
    for d in days:
        if d in held:
            run = 0
        else:
            if run == 0:
                cur = d
            run += 1
            if run > longest:
                longest, start = run, cur
    return len(held & set(days)) / len(days), len(days) - len(held), longest, start


def _best_month(eq):
    by = {}
    for d, v in eq:
        by[d[:7]] = v
    ks = sorted(by)
    if len(ks) < 2:
        return None
    rets = {ks[i]: by[ks[i]] / by[ks[i - 1]] - 1 for i in range(1, len(ks))}
    m = max(rets, key=rets.get)
    return _month(m + "-01"), rets[m], m


REASONS = {"holding period over": "held for the full period", "stop loss": "stopped out at −50%",
           "profit take": "profit taken", "expiry": "held to expiry"}


def _reason(r):
    return REASONS.get(r or "", r or "closed")


def _band(e):
    if e["indicator"] == "leader":
        return f"{e['band']} stocks were leading the market"
    return f"{e['about']} was {e['band']}"


def _best_name(e):
    n = e.get("most_often_best_name") or e.get("most_often_best") or "another version"
    return n[0].upper() + n[1:]


def _outcome(o):
    return {"promoted": "became the champion", "not_selected": "lost to another idea", "gate_failed": "not good enough",
            "planner_failed": "no usable plan", "build_failed": "code did not work"}.get(o or "", (o or "").replace("_", " "))


def _check(c):
    return {"holdout_not_worse": "the last 6 months", "drawdown_not_bigger": "a bigger dip",
            "no_window_much_worse": "one weaker half-year", "beats_by_margin": "not enough gain",
            "wins_enough_windows": "too few half-years won"}.get(c, c)
