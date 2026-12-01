"""Research: bet bigger on the champion only while no jumpy-market warning is on (aims A1 and A4).

The warning comes from research/jumpy_warning.py (imported, not copied) and the "is it on today" logic is reused from
research/jumpy_switch.py. The champion's own trades are handed back unchanged, each with a bigger bet size on calm
days. Every trade still goes through the normal risk gate; the size is capped at the contest's 5%.

Each variant is judged with research/bet_size.py's verdict rule (bigger bets change trade size, not which trades
happen), and the report is saved after every variant so a run cut short keeps its work.

    python -m research.calm_size --source synthetic --years 1
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from agent import quarter_blocks as qb
from agent.config import RISK
from research import bet_size, jumpy_switch, jumpy_warning, signal_test

OUT_DIR = signal_test.OUT_DIR
LABELS = jumpy_warning.LABELS
VARIANTS = [("slide", 0.03), ("slide", 0.04), ("fast_moves", 0.03)]


class CalmSize(jumpy_switch.JumpyPause):
    """Hand back the champion's forecasts, sized up on calm days and at the champion's own size on warning days."""
    only_extra = True

    def __init__(self, warning: str, size: float):
        super().__init__(warning)
        # capped, never above what the contest allows per trade
        self.size = min(float(size), RISK.max_risk_per_trade_pct)

    def adjust(self, i, day, fc):
        return fc

    def extra(self, i, day, forecasts) -> list:
        # fc.date is the forecast's evening, so the warning uses S&P closes up to then and nothing later
        return [(fc, replace(self.base, risk_per_trade_pct=self.base.risk_per_trade_pct if self.warning_on(fc.date)
                             else self.size)) for fc in forecasts]


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _title(w: str, size: float) -> str:
    return f"{LABELS[w]} warning, {size:.0%} bets"


def _rule(w: str, size: float) -> list[str]:
    if w == "slide":
        measure = [f"- **Measure:** how far the S&P (SPY) closed below its highest close of the last "
                   f"{jumpy_warning.SLIDE_DAYS} trading days.",
                   f"- **Threshold:** more than {jumpy_warning.SLIDE_DROP:.0%} below that high."]
    else:
        measure = [f"- **Measure:** how big the S&P's (SPY) daily moves were over the last {jumpy_warning.VOL_DAYS} "
                   "trading days, worked out as a yearly figure.",
                   f"- **Threshold:** above {qb.JUMPY_VOL:.0%} a year."]
    return measure + [
        f"- **Calm days (no warning):** each trade risks {size:.0%} of the account.",
        "- **Warned days (warning is on):** each trade risks the champion's own size, as usual.",
        "- **Safety:** the warning only uses S&P closes up to that evening, and every trade still passes the "
        "normal risk gate (never above 5% per trade)."]


def _gain(r: dict) -> float:
    return sum(x["big_return"] - x["plain_return"] for x in r["rows"]) / len(r["rows"])


def _judge(rows: list[dict]) -> dict:
    """Re-label signal_test's rows the way bet_size.decide reads them (looked up at call time, not copied)."""
    big = [{**x, "big_return": x["signal_return"], "big_dip": x["signal_dip"],
            "big_real_share": x["signal_real_share"]} for x in rows]
    v = bet_size.decide(big)
    return {"verdict": v["verdict"], "reason": v["reason"], "rows": big}


def _summary(results: dict, failed: dict) -> list[str]:
    if not results:
        return [f"No version has a result yet, and {len(failed)} of {len(VARIANTS)} failed. "
                "Live trading is not changed.", ""]
    best = min(results, key=lambda k: (jumpy_switch.RANK.get(results[k]["verdict"], 3), -_gain(results[k])))
    w, size = best
    return [f"The best version was the {LABELS[w]} warning with {size:.0%} bets on calm days, and its verdict is "
            f"{results[best]['verdict']}. It changed the champion's average return by {_gain(results[best]) * 100:+.1f} "
            "percentage points compared with the plain champion.", ""]


def build_report(results: dict, failed: dict | None = None) -> str:
    failed = failed or {}
    out = ["# Bigger bets only while the market is calm", ""] + _summary(results, failed)
    for key in VARIANTS:
        w, size = key
        out += [f"## {_title(w, size)}", ""]
        if key in failed:
            out += [f"This version failed ({failed[key]}), so it has no result. The other versions carried on.", ""]
            continue
        if key not in results:
            out += ["Not run yet.", ""]
            continue
        r = results[key]
        out += _rule(w, size) + [
            "", f"Verdict: {r['verdict']}. {r['reason']}", "",
            "| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed |",
            "|" + " --- |" * 6]
        for x in r["rows"]:
            out.append(f"| {x['start']} | {_pct(x['plain_return'])} | {_pct(x['big_return'])} | "
                       f"{_pct(x.get('plain_dip'))} | {_pct(x.get('big_dip'))} | {x.get('trades_changed')} |")
        out.append("")
    out.append("A version is kept only if it wins from at least 3 of the 5 start dates, its average return is "
               "higher, every run priced at least 90% of its trades from real option prices, and no worst dip is "
               "deeper than 30%. Bigger bets change how much we risk, not which trades happen, so the "
               "trades-changed count is not used. This is research only; live trading is not changed.")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test bigger bets while no jumpy-market warning is on")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    results: dict = {}
    failed: dict = {}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for w, size in VARIANTS:
        name = f"calm_size_{w}_{round(size * 100)}"
        try:
            r = signal_test.compare(lambda w=w, size=size: CalmSize(w, size), name, a.source, a.years,
                                    out=OUT_DIR / f"{name}.json")
            results[(w, size)] = _judge(r["rows"])
        except Exception as e:   # one broken variant must not stop the others
            failed[(w, size)] = f"the run stopped with a {type(e).__name__}"
        (OUT_DIR / "calm_size.md").write_text(build_report(results, failed))
    for (w, size), r in results.items():
        print(w, f"{size:.0%}", r["verdict"], "-", r["reason"])
    for (w, size), why in failed.items():
        print(w, f"{size:.0%}", "failed -", why)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
