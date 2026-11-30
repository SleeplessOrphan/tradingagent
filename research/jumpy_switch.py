"""Research: does pausing new trades while a jumpy-market warning is on help the champion? (aim A4)

The three warnings come from research/jumpy_warning.py (imported, not copied). On any evening the chosen warning
is on, the champion's new trades for the next morning are skipped; trades already open run as usual. Each warning
is one variant of the with-and-without test in research/signal_test.py:

    python -m research.jumpy_switch --source synthetic --years 1
"""
from __future__ import annotations

import argparse

import pandas as pd

from agent import quarter_blocks as qb
from agent.overlays import QUIET, Overlay
from research import jumpy_warning, signal_test

OUT_DIR = signal_test.OUT_DIR
LABELS = jumpy_warning.LABELS
RANK = {"keep": 0, "needs more data": 1, "drop": 2}


class JumpyPause(Overlay):
    """Skip the champion's new trades after any S&P close on which the chosen warning is on."""
    only_extra = False

    def __init__(self, warning: str):
        if warning not in jumpy_warning.WARNINGS:
            raise ValueError(f"unknown warning {warning!r}; pick one of {jumpy_warning.WARNINGS}")
        self.warning = warning
        self.close = pd.Series(dtype=float)
        self._on: dict = {}

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        spy = data[data["symbol"] == "SPY"] if "symbol" in data else data.iloc[:0]
        s = pd.Series(spy["close"].astype(float).to_numpy(), index=pd.DatetimeIndex(spy["date"]))
        self.close = s[~s.index.duplicated(keep="last")].sort_index().dropna()
        self._on = {}

    def warning_on(self, when) -> bool:
        """The warning as of the evening of `when`, from S&P closes up to then (the last one before if none that day)."""
        n = int(self.close.index.searchsorted(pd.Timestamp(when), side="right"))
        if n == 0:
            return False
        if n not in self._on:
            # Worked out on the closes known that evening only, so the answer cannot depend on later prices
            # whatever the warning's formula is. Cached because the backtest asks once per forecast.
            flags = jumpy_warning.warning_flags(self.close.iloc[:n])
            self._on[n] = bool(flags[self.warning].iloc[-1])
        return self._on[n]

    def adjust(self, i, day, fc):
        # fc.date is the forecast's evening; the trade would open the next morning (`day`), before that day's close
        return None if self.warning_on(fc.date) else fc


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _gain(r: dict) -> float:
    return sum(x["signal_return"] - x["plain_return"] for x in r["rows"]) / len(r["rows"])


def _rules() -> dict:
    back = "New trades start again on the first evening the warning is off; trades already open always run as usual."
    return {
        "fast_moves": [
            f"- **Measure:** how big the S&P's (SPY) daily moves were over the last {jumpy_warning.VOL_DAYS} trading "
            "days, worked out as a yearly figure.",
            f"- **Threshold:** above {qb.JUMPY_VOL:.0%} a year (the same line that labels a quarter jumpy).",
            "- **When it trips:** the champion skips all new trades the next morning, calls and puts alike.",
            f"- **When it switches back:** once the moves calm down to {qb.JUMPY_VOL:.0%} or less. {back}"],
        "slide": [
            f"- **Measure:** how far the S&P (SPY) closed below its highest close of the last "
            f"{jumpy_warning.SLIDE_DAYS} trading days.",
            f"- **Threshold:** more than {jumpy_warning.SLIDE_DROP:.0%} below that high.",
            "- **When it trips:** the champion skips all new trades the next morning, calls and puts alike.",
            f"- **When it switches back:** once the S&P is back within {jumpy_warning.SLIDE_DROP:.0%} of its "
            f"{jumpy_warning.SLIDE_DAYS}-day high. {back}"],
        "not_quiet": [
            f"- **Measure:** the agreed quiet-day test on the S&P (SPY): it closed above its {QUIET['sma_days']}-day "
            f"average, higher than {QUIET['up_days']} trading days ago, and its daily moves over the last "
            f"{QUIET['vol_days']} days work out below {QUIET['max_vol']:.0%} a year.",
            f"- **Threshold:** any one of those three fails (for example moves of {QUIET['max_vol']:.0%} a year "
            "or more).",
            "- **When it trips:** the champion skips all new trades the next morning, calls and puts alike.",
            f"- **When it switches back:** once all three pass again (a quiet day). {back}"],
    }


def build_report(results: dict) -> str:
    # a better verdict wins first; among equal verdicts, the bigger average gain over the plain champion
    best = min(results, key=lambda k: (RANK.get(results[k]["verdict"], 3), -_gain(results[k])))
    b = results[best]
    out = ["# Does pausing new trades when the market turns jumpy help?", "",
           f"Of the three warnings, pausing on \"{LABELS[best]}\" did best, and its verdict is {b['verdict']}. "
           f"It changed the champion's average return by {_gain(b) * 100:+.1f} percentage points compared with "
           "never pausing.", "",
           "## Switch rules", "",
           "Each switch looks only at S&P closes up to that evening, so it never uses prices from the future.", ""]
    rules = _rules()
    for name in results:
        out += [f"### {LABELS[name]}", ""] + rules[name] + [""]
    for name, r in results.items():
        out += [f"## {LABELS[name]}: verdict {r['verdict']}", "", r["reason"], "",
                "| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed "
                "| Real-priced with |", "|" + " --- |" * 7]
        for x in r["rows"]:
            out.append(f"| {x['start']} | {_pct(x['plain_return'])} | {_pct(x['signal_return'])} | "
                       f"{_pct(x.get('plain_dip'))} | {_pct(x.get('signal_dip'))} | {x.get('trades_changed')} | "
                       f"{_pct(x.get('signal_real_share'))} |")
        out.append("")
    out += ["A switch is kept only if it wins from at least 3 of the 5 start dates, its average return is higher, "
            "and every run priced at least 90% of its trades from real option prices. This is research only; "
            "live trading is not changed."]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test pausing new trades while a jumpy-market warning is on")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    results = {}
    for w in jumpy_warning.WARNINGS:
        name = f"jumpy_switch_{w}"
        # signal_test.compare is looked up at call time; each run gets a fresh overlay
        results[w] = signal_test.compare(lambda w=w: JumpyPause(w), name, a.source, a.years,
                                         out=OUT_DIR / f"{name}.json")
    (OUT_DIR / "jumpy_switch.md").write_text(build_report(results))
    for w, r in results.items():
        print(w, r["verdict"], "-", r["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
