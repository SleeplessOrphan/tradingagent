"""Research: do Trump's posts about tariffs and chips give the champion an edge? (aim A2)

Reads the posts table saved by research/trump_posts.py (running that loader first if the file is missing). A post
only counts from its "usable day" (`trump_posts.known_by`), the first trading day we could have acted on it, so a
post made after 3:30 pm New York time never changes the same day. Three rules are judged by the with-and-without
test of research/signal_test.py:

    tariff: skip NEW trades on every stock on the usable day of a tariff post and the next trading day
    chips:  skip NEW trades on the chip makers in CHIP_TICKERS on the usable day of a chips post and the next day
    busy:   skip ALL new trades on a day with 3 or more posts on our topics

    python -m research.trump_signal --source synthetic --years 1
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from agent import events
from agent.overlays import Overlay
from research import signal_test, trump_posts
from research.multi_start import START_DATES

OUT_DIR = signal_test.OUT_DIR
INPUT = OUT_DIR / "trump_posts.csv"
NAME = "trump_signal"
CHIP_TICKERS = ("NVDA", "AMD", "AVGO", "INTC", "MU", "QCOM", "TSM", "SMH")
PAUSE_DAYS = 2    # trading days skipped: the usable day itself and the next one
BUSY_POSTS = 3
VARIANTS = ("tariff", "chips", "busy")
_AFTER = "on the usable day of the post and on the next trading day."
RULES = {
    "tariff": "When Trump posts about tariffs, the champion skips new trades on every stock " + _AFTER,
    "chips": ("When Trump posts about chips, the champion skips new trades on the chip makers ("
              + ", ".join(CHIP_TICKERS) + ") " + _AFTER),
    "busy": ("On a day with 3 or more posts on our topics (tariffs, chips or the market), the champion "
             "skips all new trades on every stock, that day only."),
}
LABELS = {"tariff": "tariff", "chips": "chips", "busy": "busy-day"}


class PostPause(Overlay):
    """Skip new trades around Trump posts; a post counts only from its usable day."""
    only_extra = False

    def __init__(self, table: pd.DataFrame, variant: str):
        self.variant = variant
        t = table.copy()
        if t.empty or "topic" not in t:
            self.table = t.iloc[0:0]
        elif variant == "busy":
            self.table = t
        else:
            self.table = t[t["topic"].fillna("").astype(str).str.contains(variant, regex=False)]

    def adjust(self, i, day, fc):
        if self.variant == "chips" and str(fc.symbol).upper() not in CHIP_TICKERS:
            return fc
        today = pd.Timestamp(day).normalize()
        if self.table.empty:
            return fc
        public = trump_posts.known_by(self.table, today)   # a post is never used before its usable day
        if public.empty:
            return fc
        usable = pd.to_datetime(public["usable_day"]).dt.normalize()
        if self.variant == "busy":
            return None if (usable == today).sum() >= BUSY_POSTS else fc
        gone = np.busday_count(usable.values.astype("datetime64[D]"), np.datetime64(today.date(), "D"),
                             holidays=events.holidays())
        return None if (gone < PAUSE_DAYS).any() else fc


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


TITLE = "# Do Trump's posts about tariffs and chips help the champion?"
NO_DATA = (TITLE + "\n\n"
           "There were no posts to test, so the verdict is needs more data. "
           "The posts table (research/results/trump_posts.csv) has no rows: run "
           "`python -m research.trump_posts` with internet access, then run this study again.\n")


def _mean_gain(res: dict) -> float:
    rows = res["rows"]
    return float(np.mean([(r["signal_return"] or 0) - (r["plain_return"] or 0) for r in rows])) if rows else 0.0


def period_counts(table: pd.DataFrame) -> list[tuple[str, int, int, int]]:
    """Posts per topic whose usable day falls on or after each start date (what a test period could use)."""
    day = pd.to_datetime(table["usable_day"]).dt.normalize()
    topic = table["topic"].fillna("").astype(str)
    busy_day = day.map(day.value_counts()) >= BUSY_POSTS
    rows = []
    for s in START_DATES:
        late = day >= pd.Timestamp(s)
        rows.append((str(s), int((late & topic.str.contains("tariff", regex=False)).sum()),
                     int((late & topic.str.contains("chips", regex=False)).sum()), int((late & busy_day).sum())))
    return rows


def _summary(results: dict[str, dict], failures: dict[str, str]) -> str:
    if not results:
        why = "every rule that ran failed" if failures else "no rule has finished yet"
        return (f"No rule has a result yet because {why}, so there is no best rule. "
                "The sections below say what happened to each rule.")
    order = {"keep": 0, "needs more data": 1, "drop": 2}
    best = min(results, key=lambda v: (order[results[v]["verdict"]], -_mean_gain(results[v])))
    return (f"The best rule so far was the {LABELS[best]} rule, with the verdict {results[best]['verdict']}. "
            "Each rule is tried with and without it from the 5 start dates, using only posts we could already "
            "have acted on.")


def build_report(results: dict[str, dict], counts: dict[str, int], failures: dict[str, str] | None = None,
                 periods: list[tuple[str, int, int, int]] | None = None) -> str:
    failures = failures or {}
    out = [TITLE, "", _summary(results, failures), ""]
    if periods:
        out += ["## Posts in each test period", "",
                "Posts whose usable day falls on or after each start date. The busy-day column counts posts "
                "made on days with 3 or more posts.", "",
                "| Start date | Tariff posts | Chips posts | Busy-day posts |", "| --- | --- | --- | --- |"]
        out += [f"| {s} | {t} | {c} | {b} |" for s, t, c, b in periods]
        out.append("")
    for v in VARIANTS:
        out += [f"## The {LABELS[v]} rule", "", RULES[v], ""]
        if v in failures:
            out += [f"The {LABELS[v]} rule did not finish: it stopped with a {failures[v]}, so it has no verdict. "
                    "The other rules carried on.", ""]
            continue
        if v not in results:
            out += ["Not run yet.", ""]
            continue
        res = results[v]
        changed = sum(int(r.get("trades_changed") or 0) for r in res["rows"])
        what = "Posts on busy days" if v == "busy" else "Posts of this kind"
        out += [f"{what} in the table: {counts[v]}. The rule changed {changed} trades in total.",
                "", f"**Verdict for the {LABELS[v]} rule: {res['verdict']}.** {res['reason']}", "",
                "| Start date | Return without | Return with | Trades without | Trades with | Trades changed | "
                "Real-priced with |", "|" + " --- |" * 7]
        for r in res["rows"]:
            out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | "
                       f"{r['plain_trades']} | {r['signal_trades']} | {r['trades_changed']} | "
                       f"{_pct(r.get('signal_real_share'))} |")
        out += ["", "| Planned start date | First trading day | Better with the rule? |", "| --- | --- | --- |"]
        for planned, r in zip(START_DATES, res["rows"]):
            better = (r["signal_return"] or 0) > (r["plain_return"] or 0)
            out.append(f"| {planned} | {r['start']} | {'yes' if better else 'no'} |")
        out.append("")
    out += ["## What this means", "",
            "A post counts from its usable day: a post made after 3:30 pm New York time, or on a weekend, counts "
            "from the next trading day, never the same day. Trades already open are never closed early. A rule "
            "is kept only if it wins from at least 3 of the 5 start dates, its average return is higher, and "
            "every run priced at least 90% of its trades from real option prices."]
    return "\n".join(out) + "\n"


def _load_table() -> pd.DataFrame | None:
    if not INPUT.exists():
        try:
            trump_posts.main()   # writes trump_posts.csv into trump_posts.RESULTS
        except Exception as e:   # offline or the service is down: report "no posts" instead of crashing
            print("Could not load posts:", type(e).__name__)
    if not INPUT.exists():
        return None
    try:
        return pd.read_csv(INPUT)
    except (pd.errors.EmptyDataError, OSError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test pausing new trades around Trump's posts on tariffs and chips")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUT_DIR / f"{NAME}.md"
    table = _load_table()
    if table is None or table.empty:
        report.write_text(NO_DATA)
        print("No posts were found, so the verdict is needs more data.")
        return 0
    per_day = pd.to_datetime(table["usable_day"]).value_counts()
    periods = period_counts(table)
    results, counts, failures = {}, {}, {}

    def save():   # rewritten after every rule so a cut-off run still leaves its findings
        report.write_text(build_report(results, counts, failures, periods))

    save()
    for v in VARIANTS:
        name = f"{NAME}_{v}"
        counts[v] = int(per_day[per_day >= BUSY_POSTS].sum()) if v == "busy" else len(PostPause(table, v).table)
        try:
            results[v] = signal_test.compare(lambda v=v: PostPause(table, v), name, source=a.source,
                                             years=a.years, out=OUT_DIR / f"{name}.json")
            print(f"{v}:", results[v]["verdict"], "-", results[v]["reason"])
        except Exception as e:   # one broken rule must not lose the others
            failures[v] = type(e).__name__
            print(f"The {v} rule failed with a {type(e).__name__}; carrying on with the others.")
        save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
