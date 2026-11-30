"""Research: do sudden jumps in Wikipedia page views give the champion an edge? (aim A2)

Reads the page-views table saved by research/crowd_attention.py and only counts a day's views once they are public
(through `crowd_attention.known_by`, normally the next calendar day). When a ticker's spike number (views against
the average of the 28 days before) reaches the threshold, the champion skips NEW trades on that ticker for the
next 3 trading days: a sudden crowd rush often means a jumpy, news-driven stock. Judged at 2x and 3x the usual
views by the with-and-without test of research/signal_test.py:

    python -m research.attention_signal --source synthetic --years 1
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from agent.overlays import Overlay
from research import crowd_attention, signal_test

OUT_DIR = signal_test.OUT_DIR
INPUT = OUT_DIR / "crowd_attention.csv"
NAME = "attention_signal"
THRESHOLDS = (2.0, 3.0)
PAUSE_DAYS = 3                           # trading days after the spike day on which new trades are skipped
FIRST_DAY = pd.Timestamp("2024-01-01")   # real option prices start in January 2024


def _label(threshold: float) -> str:
    return f"{threshold:g}x"


def _clean(table: pd.DataFrame) -> pd.DataFrame:
    """A copy with real dates and numbers, whether the table came from the CSV (strings) or from the loader."""
    t = table.copy()
    t["ticker"] = t["ticker"].astype(str).str.upper()
    t["day"] = pd.to_datetime(t["day"], errors="coerce").dt.normalize()
    t["available"] = pd.to_datetime(t["available"], errors="coerce").dt.normalize()
    t["spike"] = pd.to_numeric(t["spike"], errors="coerce")
    return t.dropna(subset=["day", "available"])


class AttentionPause(Overlay):
    """Skip new trades on a ticker for 3 trading days after its page views spike."""
    only_extra = False

    def __init__(self, table: pd.DataFrame, threshold: float):
        self.threshold = float(threshold)
        t = _clean(table)
        t = t[t["spike"] >= self.threshold]    # a blank spike (NaN) never reaches it
        self.by_ticker = {k: g for k, g in t.groupby("ticker")}

    def adjust(self, i, day, fc):
        rows = self.by_ticker.get(str(fc.symbol).upper())
        if rows is None:
            return fc
        today = pd.Timestamp(day).normalize()
        public = crowd_attention.known_by(rows, today)   # the views of `today` are not published yet
        if public.empty:
            return fc
        # Weekdays from the day after the spike up to today: 1, 2 or 3 means we are still in the pause.
        after = np.busday_count((public["day"] + pd.Timedelta(days=1)).values.astype("datetime64[D]"),
                                np.datetime64((today + pd.Timedelta(days=1)).date(), "D"))
        if ((after >= 1) & (after <= PAUSE_DAYS)).any():
            return None
        return fc


def spike_days(table: pd.DataFrame, threshold: float) -> dict[str, int]:
    """Per ticker: distinct view days since 1 January 2024 with a spike at or above the threshold."""
    t = _clean(table)
    hit = t[(t["day"] >= FIRST_DAY) & (t["spike"] >= threshold)]
    counts = hit.drop_duplicates(["ticker", "day"]).groupby("ticker").size()
    return {k: int(counts.get(k, 0)) for k in _tickers(t)}


def _tickers(t: pd.DataFrame) -> list[str]:
    known = [k for k in crowd_attention.ARTICLES if k in set(t["ticker"])]
    return known + sorted(set(t["ticker"]) - set(known))


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


_PLAIN = {"keep": "keep (it helped)", "drop": "drop (it did not help)",
          "needs more data": "needs more data (not enough evidence either way)"}
TITLE = "# Do sudden jumps in Wikipedia page views help the champion?"
SPIKE_LINE = ("A page-view spike is a day when a company's Wikipedia article got many more views than usual: the "
              f"spike number is that day's views divided by the average of the previous {crowd_attention.WINDOW} "
              "days, so 2 means twice the usual views and 3 means three times.")


def build_report(results: dict[float, dict], counts: dict[float, dict[str, int]]) -> str:
    outcome = " and ".join(f"{_PLAIN[results[t]['verdict']]} at {_label(t)} the usual views" for t in results)
    out = [TITLE, "",
           "This study tests a simple rule: when a stock's Wikipedia page views suddenly jump, the champion skips new "
           f"trades on that stock for the next {PAUSE_DAYS} trading days, because a crowd rush often means a jumpy, "
           f"news-driven stock. Trading with and without the rule from the 5 start dates, the result is {outcome}.", "",
           SPIKE_LINE + " A day's views only count from the next day, when they are published.", "",
           "## Spike days since January 2024", "",
           "| Ticker | " + " | ".join(f"Spike days at {_label(t)}" for t in counts) + " |",
           "|" + " --- |" * (len(counts) + 1)]
    tickers = list(next(iter(counts.values()))) if counts else []
    for k in tickers:
        out.append(f"| {k} | " + " | ".join(str(counts[t].get(k, 0)) for t in counts) + " |")
    for t, res in results.items():
        rows = res["rows"]
        changed = sum(int(r.get("trades_changed") or 0) for r in rows)
        out += ["", f"## Threshold: {_label(t)} the usual views", "",
                f"**Verdict at {_label(t)}: {res['verdict']}.** {res['reason']}", "",
                f"The rule changed {changed} trades in total across the 5 start dates.", "",
                "| Start date | Return without | Return with | Trades without | Trades with | Trades changed | "
                "Real-priced with |", "|" + " --- |" * 7]
        for r in rows:
            out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | "
                       f"{r['plain_trades']} | {r['signal_trades']} | {r['trades_changed']} | "
                       f"{_pct(r.get('signal_real_share'))} |")
    out += ["", "## What this means", "",
            "Trades already open are never closed early; only new trades are skipped. A rule is kept only if it wins "
            "from at least 3 of the 5 start dates, its average return is higher, and every run priced at least 90% "
            "of its trades from real option prices."]
    return "\n".join(out) + "\n"


MISSING = (f"{TITLE}\n\n"
           "The page-views table (research/results/crowd_attention.csv) is not there yet. "
           "The loader must run first: `python -m research.crowd_attention`. Then run this study again.\n")
EMPTY = (f"{TITLE}\n\n"
         "The page-views table (research/results/crowd_attention.csv) has no rows, so there is nothing to test. "
         "Run the loader first: `python -m research.crowd_attention`. Then run this study again.\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test pausing new trades after a Wikipedia page-view spike")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUT_DIR / f"{NAME}.md"
    if not INPUT.exists():
        report.write_text(MISSING)
        print(MISSING.splitlines()[-1])
        return 0
    table = pd.read_csv(INPUT)
    if _clean(table).empty:
        report.write_text(EMPTY)
        print(EMPTY.splitlines()[-1])
        return 0
    counts = {t: spike_days(table, t) for t in THRESHOLDS}
    results = {}
    for t in THRESHOLDS:
        name = f"{NAME}_{_label(t)}"
        # signal_test.compare is looked up at call time; each run gets a fresh overlay built from the table
        results[t] = signal_test.compare(lambda t=t: AttentionPause(table, t), name, source=a.source,
                                         years=a.years, out=OUT_DIR / f"{name}.json")
        print(f"{_label(t)}:", results[t]["verdict"], "-", results[t]["reason"])
    report.write_text(build_report(results, counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
