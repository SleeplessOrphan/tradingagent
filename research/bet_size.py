"""Research: does the champion do better with bigger bets on every trade (aim A1)?

Runs the champion from the 5 start dates of research/multi_start.py at its own bet size and at bigger ones, using
signal_test._one with a changed strategy. Every trade still goes through the normal risk gate, and no size ever
goes above the contest's per-trade cap.

    python -m research.bet_size [--source auto|synthetic] [--years Y] [--sizes 0.03,0.04,0.05]
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime, timezone

from agent.config import BACKTEST, IMPROVE, RISK, TRAIN_UNIVERSE, WATCHLIST
from agent.version_pack import REAL_SHARE
from research import signal_test
from research.multi_start import FIRST_REAL_DAY, START_DATES
from research.signal_test import OUT_DIR, _pct, _share

MAX_DIP = 0.30   # a bigger size whose worst dip is deeper than this cannot be kept


def decide(rows: list[dict]) -> dict:
    """keep / drop / needs more data for a bigger bet size. Drop is checked first, even on estimated prices.

    Unlike signal_test.decide there is no "changed trades" rule: bigger bets change trade size, not which trades happen.
    """
    n = len(rows)
    wins = sum(1 for r in rows if r["big_return"] > r["plain_return"])   # a tie is not a win
    avg_plain = sum(r["plain_return"] for r in rows) / n
    avg_big = sum(r["big_return"] for r in rows) / n
    shares = [r.get(k) for r in rows for k in ("plain_real_share", "big_real_share")]
    real = all(s is not None and s >= REAL_SHARE - 1e-9 for s in shares)
    deepest = min(r["big_dip"] for r in rows)
    base = f"The bigger size beat the champion's own size from {wins} of {n} start dates"
    if wins <= 1:
        return {"verdict": "drop", "reason": f"{base} (it needs at least 3 to be kept), so it is not helping."}
    if avg_big < avg_plain:
        return {"verdict": "drop", "reason": f"{base}, but its average return is lower."}
    if not real:
        return {"verdict": "needs more data",
                "reason": f"{base}, but at least one run had fewer than 90% of its trades priced from real option "
                          "prices, so it cannot be kept yet."}
    if deepest < -MAX_DIP - 1e-9:
        return {"verdict": "needs more data",
                "reason": f"{base}, but its worst dip reached {_pct(deepest)}, deeper than the {MAX_DIP * 100:.0f}% allowed."}
    if wins >= 3 and avg_big > avg_plain:
        return {"verdict": "keep", "reason": f"{base}, its average return is higher, every run used real option "
                                             f"prices and no worst dip was deeper than {MAX_DIP * 100:.0f}%."}
    return {"verdict": "needs more data", "reason": f"{base}: not enough to keep it, but not bad enough to drop it."}


def _size_row(start: str, plain: dict, big: dict) -> dict:
    return {"start": plain["period"][0] or start, "plain_return": plain["full"]["total_return"],
            "big_return": big["full"]["total_return"], "spy_return": plain.get("spy_return"),
            "plain_dip": plain["full"]["max_drawdown"], "big_dip": big["full"]["max_drawdown"],
            "plain_trades": plain["full"]["trades"], "big_trades": big["full"]["trades"],
            "plain_real_share": _share(plain), "big_real_share": _share(big)}


def report(results: list[dict]) -> str:
    best = max(results, key=lambda s: sum(r["big_return"] for r in s["rows"]))
    n = len(best["rows"])
    avg = sum(r["big_return"] for r in best["rows"]) / n
    avg_p = sum(r["plain_return"] for r in best["rows"]) / n
    dip = min(r["big_dip"] for r in best["rows"])
    dip_p = min(r["plain_dip"] for r in best["rows"])
    out = ["# Bet size test", "",
           f"The best size was {best['size'] * 100:.0f}% of the account per trade, averaging {_pct(avg)} against "
           f"{_pct(avg_p)} at the champion's own size, and its verdict is {best['verdict']}. "
           f"Its deepest worst dip was {_pct(dip)}, compared with {_pct(dip_p)} at the champion's own size.", "",
           "Bet size is how much of the account we risk on each trade, and the worst dip is the biggest fall the "
           "account took from a high point on the way.", ""]
    for s in results:
        out += [f"## {s['size'] * 100:.0f}% of the account per trade", ""]
        if s["capped"]:
            out += [f"You asked for {s['requested'] * 100:.0f}%, so this size was capped at the contest's "
                    f"{s['size'] * 100:.0f}% limit.", ""]
        out += [f"Verdict: {s['verdict']}. {s['reason']}", "",
                "| Start date | Return at own size | Return at bigger size | S&P 500 | Worst dip at own size | "
                "Worst dip at bigger size | Real-priced own | Real-priced bigger |", "|" + " --- |" * 8]
        for r in s["rows"]:
            out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['big_return'])} | {_pct(r['spy_return'])} | "
                       f"{_pct(r['plain_dip'])} | {_pct(r['big_dip'])} | {_pct(r['plain_real_share'])} | "
                       f"{_pct(r['big_real_share'])} |")
        out.append("")
    return "\n".join(out)


def run(sizes: list[float], source: str = "auto", years: float | None = None) -> list[dict]:
    from agent.data import load_prices
    from agent.improve.loop import real_years
    from agent.models.challengers import load_file
    from agent.regimes import CHALLENGERS
    from agent.strategy import for_model

    vid, stem = signal_test.champion_file()
    if source == "synthetic":   # same offline stand-in as signal_test.compare
        from agent.model import ForecastModel
        cls = ForecastModel
        base = replace(for_model(cls), up_threshold=0.5, down_threshold=0.5)
    else:
        cls = load_file(CHALLENGERS / f"{stem}.py", stem)
        base = for_model(cls)
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    if not years:
        rough = round((date.today() - FIRST_REAL_DAY).days / 365.25, 4)
        prices = load_prices(universe, years=rough + BACKTEST.warmup_years, source=source)
        years = real_years(prices) or rough
    else:
        prices = load_prices(universe, years=years + BACKTEST.warmup_years, source=source)
    spans = [round(years - off / 252, 4) for off in IMPROVE.multi_start_offsets]
    plains = [signal_test._one(cls, prices, y, None, base) for y in spans]   # the champion's own size, run once
    results: list[dict] = []
    for want in sizes:
        used = min(want, RISK.max_risk_per_trade_pct)
        strat = replace(base, risk_per_trade_pct=used)
        rows = [_size_row(st, p, signal_test._one(cls, prices, y, None, strat))
                for st, y, p in zip(START_DATES, spans, plains)]
        v = decide(rows)
        results.append({"size": used, "requested": want, "capped": want > RISK.max_risk_per_trade_pct + 1e-12,
                        "verdict": v["verdict"], "reason": v["reason"], "rows": rows})
        OUT_DIR.mkdir(parents=True, exist_ok=True)   # saved after each size so a cut-short run keeps its work
        (OUT_DIR / "bet_size.json").write_text(json.dumps(
            {"champion_version": vid, "champion_model_key": stem, "sizes": results,
             "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1, default=str))
        (OUT_DIR / "bet_size.md").write_text(report(results))
    return results


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Test the champion with bigger bets on every trade")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--sizes", default="0.03,0.04,0.05")
    a = ap.parse_args(argv)
    for s in run([float(x) for x in a.sizes.split(",")], a.source, a.years):
        print(f"{s['size'] * 100:.0f}%: {s['verdict']} - {s['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
