"""Research: do tariff and chip export announcements give the champion an edge? (aim A2)

Reads the announcements table saved by research/policy_news.py (running that loader first if the file is missing).
Each announcement only counts from the day the Federal Register published it (`policy_news.known_by`), never from
the earlier signing day. Two rules are judged by the with-and-without test of research/signal_test.py:

    tariff: skip the champion's NEW trades on every stock for 2 trading days after a tariff announcement
    chips:  skip NEW trades on the chip makers in CHIP_TICKERS for 2 trading days after a chips announcement

    python -m research.policy_signal --source synthetic --years 1
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from agent.overlays import Overlay
from research import policy_news, signal_test
from research.multi_start import START_DATES

OUT_DIR = signal_test.OUT_DIR
INPUT = OUT_DIR / "policy_news.csv"
NAME = "policy_signal"
CHIP_TICKERS = ("NVDA", "AMD", "AVGO", "INTC", "MU", "QCOM", "TSM", "SMH")
PAUSE_DAYS = 2   # trading days skipped: the publication day itself and the next one
VARIANTS = ("tariff", "chips")
_AFTER = f"for {PAUSE_DAYS} trading days (the publication day and the day after)."
RULES = {
    "tariff": ("When a major tariff announcement is published, the champion skips new trades on every stock "
               + _AFTER + " An announcement is major if it is a presidential document, or its title mentions "
               "Section 232, Section 301, \"reciprocal\" or \"tariff\". Routine anti-dumping, countervailing "
               "duty and five-year (sunset) review notices, and notices that only mention \"duty\" in another "
               "sense (such as hours of duty), are not major."),
    "chips": ("When a chip export announcement is published, the champion skips new trades on the chip makers ("
              + ", ".join(CHIP_TICKERS) + ") " + _AFTER),
}


class PolicyPause(Overlay):
    """Skip new trades for 2 trading days from the publication day of a tariff or chips announcement."""
    only_extra = False

    def __init__(self, table: pd.DataFrame, topic: str):
        self.topic = topic
        t = table.copy()
        if t.empty or "topic" not in t:
            self.table = t.iloc[0:0]
        else:
            self.table = t[t["topic"].fillna("").astype(str).str.contains(topic, regex=False)]
        self.chips_only = topic == "chips"

    def adjust(self, i, day, fc):
        if self.chips_only and str(fc.symbol).upper() not in CHIP_TICKERS:
            return fc
        today = pd.Timestamp(day).normalize()
        public = policy_news.known_by(self.table, today)   # the signing date is never used
        if public.empty:
            return fc
        pub = pd.to_datetime(public["publication_date"]).dt.normalize().values.astype("datetime64[D]")
        # Weekdays from publication up to today: 0 = publication day, 1 = the next trading day.
        gone = np.busday_count(pub, np.datetime64(today.date(), "D"))
        if (gone < PAUSE_DAYS).any():
            return None
        return fc


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


TITLE = "# Do tariff and chip export announcements help the champion?"
NO_DATA = (TITLE + "\n\n"
           "There were no announcements to test, so the verdict is needs more data. "
           "The Federal Register table (research/results/policy_news.csv) has no rows: run "
           "`python -m research.policy_news` with internet access, then run this study again.\n")


def _mean_gain(res: dict) -> float:
    rows = res["rows"]
    return float(np.mean([(r["signal_return"] or 0) - (r["plain_return"] or 0) for r in rows])) if rows else 0.0


def build_report(results: dict[str, dict], counts: dict[str, int], all_tariff: int | None = None) -> str:
    order = {"keep": 0, "needs more data": 1, "drop": 2}
    best = min(results, key=lambda v: (order[results[v]["verdict"]], -_mean_gain(results[v])))
    out = [TITLE, "",
           f"The best rule was the {best} rule, with the verdict {results[best]['verdict']}. "
           "Each rule was tried with and without it from the 5 start dates, using only announcements already "
           "printed in the Federal Register.", ""]
    for v, res in results.items():
        changed = sum(int(r.get("trades_changed") or 0) for r in res["rows"])
        if v == "tariff" and all_tariff is not None:
            seen = (f"Announcements of this kind in the table: {counts[v]} major tariff announcements, out of "
                    f"{all_tariff} tariff announcements in all.")
        else:
            seen = f"Announcements of this kind in the table: {counts[v]}."
        out += [f"## The {v} rule", "", RULES[v], "",
                f"{seen} The rule changed {changed} trades in total.", "", f"**Verdict for the {v} rule: {res['verdict']}.** {res['reason']}", "",
                "| Start date | Return without | Return with | Trades without | Trades with | Trades changed | "
                "Real-priced with |", "|" + " --- |" * 7]
        for r in res["rows"]:
            out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | "
                       f"{r['plain_trades']} | {r['signal_trades']} | {r['trades_changed']} | "
                       f"{_pct(r.get('signal_real_share'))} |")
        # The first table shows the day trading really began; this one is keyed by the 5 planned start dates.
        out += ["", "| Planned start date | First trading day | Better with the rule? |", "| --- | --- | --- |"]
        for planned, r in zip(START_DATES, res["rows"]):
            better = (r["signal_return"] or 0) > (r["plain_return"] or 0)
            out.append(f"| {planned} | {r['start']} | {'yes' if better else 'no'} |")
        out.append("")
    out += ["## What this means", "",
            "An announcement counts from the day it was published, never from the earlier signing day. Trades "
            "already open are never closed early. A rule is kept only if it wins from at least 3 of the 5 start "
            "dates, its average return is higher, and every run priced at least 90% of its trades from real "
            "option prices."]
    return "\n".join(out) + "\n"


def _load_table() -> pd.DataFrame | None:
    if not INPUT.exists():
        try:
            policy_news.main()   # writes policy_news.csv into policy_news.RESULTS
        except Exception as e:   # offline or the service is down: report "no announcements" instead of crashing
            print("Could not load announcements:", type(e).__name__)
    if not INPUT.exists():
        return None
    try:
        return pd.read_csv(INPUT)
    except (pd.errors.EmptyDataError, OSError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test pausing new trades after tariff and chip announcements")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUT_DIR / f"{NAME}.md"
    table = _load_table()
    if table is None or table.empty:
        report.write_text(NO_DATA)
        print("No announcements were found, so the verdict is needs more data.")
        return 0
    is_tariff = table["topic"].fillna("").astype(str).str.contains("tariff", regex=False)
    # The tariff rule only sees major announcements (routine notices come almost daily); the chips rule sees all.
    # The filter sits here, not in the overlay, so the overlay keeps its simple "every row counts" meaning.
    tables = {"tariff": table[is_tariff & policy_news.is_major_tariff(table)], "chips": table}
    results, counts = {}, {}
    for v in VARIANTS:
        name = f"{NAME}_{v}"
        counts[v] = len(PolicyPause(tables[v], v).table)
        results[v] = signal_test.compare(lambda v=v: PolicyPause(tables[v], v), name, source=a.source,
                                         years=a.years, out=OUT_DIR / f"{name}.json")
        print(f"{v}:", results[v]["verdict"], "-", results[v]["reason"])
    report.write_text(build_report(results, counts, int(is_tariff.sum())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
