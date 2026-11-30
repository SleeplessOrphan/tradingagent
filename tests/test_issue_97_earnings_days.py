"""Task 97: does pausing a stock's new trades around its own earnings report help?

Expected module: research/earnings_days.py (run as `python -m research.earnings_days`) with
  OUT_DIR   Path of the results folder; main() writes OUT_DIR/"earnings_days.md" and
            OUT_DIR/"earnings_days_dates.csv". Tests point OUT_DIR (and research.signal_test.OUT_DIR) at a temp folder.
  earnings_dates, EARNINGS_VISIBLE_DAYS   imported by name from agent.events (`from agent.events import ...`), so the
            tests can replace them on the module. The overlay reads ed.EARNINGS_VISIBLE_DAYS when asked (not at import).
            main() gets the dates ONLY by calling the module-level `earnings_dates(symbol)` (looked up at call time),
            exactly once per non-fund symbol of agent.config.WATCHLIST, in the parent process, before any run.
            It must not call anything else that touches the network.
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Constructor (dates, variant):
            dates   dict ticker -> iterable of earnings dates (strings, pandas Timestamps or numpy datetime64).
            variant 1 or 2.
            adjust(i, day, fc): `day` is the morning the new trade would open. Counting is in TRADING days (weekdays
            that are not NYSE holidays, agent.events.holidays()), 0 = the report day itself.
              variant 1: skip when day is 1 trading day before the report or the report day.
              variant 2: skip from 3 trading days before up to 1 trading day after the report
                         (so 3,2,1 before, the day, and 1 after; 2 after is free again).
            A report date only counts once it is at most EARNINGS_VISIBLE_DAYS trading days ahead of `day` (inclusive,
            the same rule as agent.events.add_event_features). Reports already past are always known.
            Only fc.symbol's own dates matter. Funds SPY and QQQ are never skipped (even if given dates), nor are
            tickers without dates. adjust returns the forecast unchanged or None; only_extra is False; extra() is empty.
  main(argv=None)  --source (default "auto"), --years. Calls research.signal_test.compare (looked up as
            signal_test.compare at call time) once per variant with a zero-argument callable that builds a FRESH
            overlay, a different name per variant, source= and years= keywords, and out= inside OUT_DIR.
            Writes OUT_DIR/earnings_days_dates.csv: header `ticker,date`, one row per (ticker, ISO date) with
            date >= 2024-01-01, no duplicates, sorted by ticker then date.
            Writes OUT_DIR/earnings_days.md: title, then a first paragraph of exactly two sentences naming the best
            variant as "variant 1" or "variant 2" and its verdict (keep beats needs more data beats drop; ties go to the
            larger average gain); then a second paragraph of one or two sentences saying what an earnings report is
            (mentions "earnings", and "quarter" or "three months", and a "jump"/"move"); then one section per variant
            headed with "Variant 1"/"Variant 2", its rule in plain words (variant 1: "day before" and "day of";
            variant 2: "3 trading days before" and "1 trading day after"), a line containing "verdict" followed by
            keep / drop / needs more data, and its 5 start-date rows ("| <start date>").
            With no earnings dates (all empty, or earnings_dates raising) nothing crashes and the report says plainly
            "no earnings dates" with the verdict "needs more data" (still a two-sentence first paragraph).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent import events
from agent.config import WATCHLIST
from agent.model import Forecast
from agent.overlays import Overlay
from research import earnings_days as ed     # expected module: research/earnings_days.py
from research import signal_test as st
from research.multi_start import START_DATES

OUTCOMES = ("keep", "drop", "needs more data")
PUT, CALL = 0.2, 0.8
STOCKS = [s for s in WATCHLIST if s not in ("SPY", "QQQ")]


def _cls():
    found = [c for c in vars(ed).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == ed.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/earnings_days.py, found {found}"
    return found[0]


def _make(dates, variant):
    return _cls()(dates, variant)


def _ask(o, symbol, day, p_up):
    d = pd.Timestamp(day)
    i = len(pd.bdate_range("2023-01-02", d)) - 1
    fc = Forecast(symbol, d - pd.offsets.BDay(1), p_up)
    return fc, o.adjust(i, d, fc)


def _skipped(o, symbol, day):
    return all(_ask(o, symbol, day, p)[1] is None for p in (PUT, CALL))


def _passed(o, symbol, day):
    for p in (PUT, CALL):
        fc, out = _ask(o, symbol, day, p)
        if out is None or out.symbol != fc.symbol or out.p_up != fc.p_up or pd.Timestamp(out.date) != fc.date:
            return False
    return True


# ---- the overlay -------------------------------------------------------------------------------------------

def test_overlay_only_filters_new_trades():
    o = _make({"NVDA": ["2024-05-22"]}, 1)
    assert isinstance(o, Overlay)
    assert o.only_extra is False
    day = pd.Timestamp("2024-05-21")
    assert list(o.extra(0, day, [Forecast("NVDA", day, PUT)])) == []
    if hasattr(o, "should_exit"):
        assert not o.should_exit(object(), 0, day)


def test_visibility_constant_is_the_live_one():
    assert ed.EARNINGS_VISIBLE_DAYS == events.EARNINGS_VISIBLE_DAYS
    assert ed.earnings_dates is events.earnings_dates


def test_variant_1_skips_day_before_and_day_of_only():
    o = _make({"NVDA": ["2024-05-22"]}, 1)       # report on a Wednesday
    assert _passed(o, "NVDA", "2024-05-20")      # two days before
    assert _skipped(o, "NVDA", "2024-05-21")     # the day before
    assert _skipped(o, "NVDA", "2024-05-22")     # the day itself
    assert _passed(o, "NVDA", "2024-05-23")      # the day after
    assert _passed(o, "NVDA", "2024-05-24")
    assert _passed(o, "NVDA", "2024-03-01") and _passed(o, "NVDA", "2024-08-01")


def test_variant_1_day_before_a_monday_report_is_the_friday():
    o = _make({"AAPL": ["2024-05-20"]}, 1)       # Monday
    assert _passed(o, "AAPL", "2024-05-16")
    assert _skipped(o, "AAPL", "2024-05-17")     # Friday = the trading day before
    assert _skipped(o, "AAPL", "2024-05-20")
    assert _passed(o, "AAPL", "2024-05-21")


def test_variant_2_window_is_three_before_to_one_after():
    o = _make({"MSFT": ["2024-05-22"]}, 2)
    assert _passed(o, "MSFT", "2024-05-16")      # four trading days before
    for day in ("2024-05-17", "2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23"):
        assert _skipped(o, "MSFT", day), day     # 3,2,1 before, the day, 1 after
    assert _passed(o, "MSFT", "2024-05-24")      # two days after


def test_holidays_are_not_trading_days():
    o2 = _make({"NVDA": ["2024-09-03"]}, 2)      # Tuesday after Labor Day (Mon 09-02 is closed)
    assert _passed(o2, "NVDA", "2024-08-27")
    assert _skipped(o2, "NVDA", "2024-08-28")    # 3 trading days before only if Labor Day is skipped
    assert _skipped(o2, "NVDA", "2024-08-30")
    assert _skipped(o2, "NVDA", "2024-09-03") and _skipped(o2, "NVDA", "2024-09-04")
    assert _passed(o2, "NVDA", "2024-09-05")
    o1 = _make({"NVDA": ["2024-09-03"]}, 1)
    assert _skipped(o1, "NVDA", "2024-08-30")    # the trading day before is the Friday
    assert _passed(o1, "NVDA", "2024-08-29")


def test_funds_and_other_tickers_are_never_skipped():
    dates = {"NVDA": ["2024-05-22"], "SPY": ["2024-05-22"], "QQQ": ["2024-05-22"]}
    for variant in (1, 2):
        o = _make(dates, variant)
        for day in ("2024-05-17", "2024-05-21", "2024-05-22", "2024-05-23"):
            assert _passed(o, "SPY", day), (variant, day)
            assert _passed(o, "QQQ", day), (variant, day)
            assert _passed(o, "AAPL", day), (variant, day)     # no dates for AAPL
        assert _skipped(o, "NVDA", "2024-05-22")


def test_each_stock_only_uses_its_own_dates():
    o = _make({"NVDA": ["2024-05-22"], "AAPL": ["2024-08-01"]}, 1)
    assert _skipped(o, "NVDA", "2024-05-22") and _passed(o, "AAPL", "2024-05-22")
    assert _skipped(o, "AAPL", "2024-08-01") and _passed(o, "NVDA", "2024-08-01")


def test_a_date_further_ahead_than_the_window_is_not_used(monkeypatch):
    # window of 2 trading days: from 3 days out the report is "not announced yet"
    monkeypatch.setattr(ed, "EARNINGS_VISIBLE_DAYS", 2)
    o = _make({"NVDA": ["2024-05-22"]}, 2)
    assert _passed(o, "NVDA", "2024-05-17")       # 3 days ahead: not visible
    assert _skipped(o, "NVDA", "2024-05-20")      # 2 days ahead: visible (inclusive)
    assert _skipped(o, "NVDA", "2024-05-21")
    assert _skipped(o, "NVDA", "2024-05-22") and _skipped(o, "NVDA", "2024-05-23")   # after: always known
    monkeypatch.setattr(ed, "EARNINGS_VISIBLE_DAYS", 1)
    assert _passed(o, "NVDA", "2024-05-20")
    assert _skipped(o, "NVDA", "2024-05-21")
    o1 = _make({"NVDA": ["2024-05-22"]}, 1)
    monkeypatch.setattr(ed, "EARNINGS_VISIBLE_DAYS", 0)
    assert _passed(o1, "NVDA", "2024-05-21")      # nothing is visible ahead of the day
    assert _skipped(o1, "NVDA", "2024-05-22")


def test_far_future_dates_change_nothing_today():
    o = _make({"NVDA": ["2024-12-20"]}, 2)
    for day in ("2024-05-21", "2024-05-22", "2024-06-03"):
        assert _passed(o, "NVDA", day)


def test_input_types_duplicates_order_and_emptiness():
    forms = [["2024-05-22"], [pd.Timestamp("2024-05-22")], np.array(["2024-05-22"], dtype="datetime64[D]"),
             ["2024-08-01", "2024-05-22", "2024-05-22", "2024-08-01"]]
    for f in forms:
        o = _make({"NVDA": f}, 1)
        assert _skipped(o, "NVDA", "2024-05-21") and _passed(o, "NVDA", "2024-05-23")
    for empty in ({}, {"NVDA": []}, {"NVDA": np.array([], dtype="datetime64[D]")}):
        for variant in (1, 2):
            o = _make(empty, variant)
            assert _passed(o, "NVDA", "2024-05-21")


def test_two_reports_both_apply_and_answers_do_not_depend_on_question_order():
    dates = {"NVDA": ["2024-02-21", "2024-05-22"]}
    o = _make(dates, 1)
    assert _skipped(o, "NVDA", "2024-05-22")
    assert _skipped(o, "NVDA", "2024-02-20")
    assert _passed(o, "NVDA", "2024-05-23")
    assert _skipped(o, "NVDA", "2024-05-21")
    assert _passed(o, "NVDA", "2024-02-22")
    assert dates == {"NVDA": ["2024-02-21", "2024-05-22"]}


# ---- main() ------------------------------------------------------------------------------------------------

PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
SIG = {"keep": [0.123, 0.134, 0.145, 0.156, 0.167], "drop": [0.071, 0.072, 0.073, 0.074, 0.076],
       "needs more data": [0.111, 0.112, 0.113, 0.114, 0.115]}
FAKE = {"NVDA": ["2023-11-21", "2024-02-21", "2024-05-22", "2024-05-22", "2024-08-28"],
        "AAPL": ["2024-05-02", "2023-08-03"], "MSFT": ["2024-04-25"]}


def _rows(verdict):
    return [{"start": s, "plain_return": PLAIN[i], "signal_return": SIG[verdict][i], "spy_return": 0.05,
             "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 36,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": 4}
            for i, s in enumerate(START_DATES)]


def _variant_of(o):
    """Tell the two variants apart by behaviour, using NVDA's made-up 2024-05-22 report."""
    try:
        if _skipped(o, "NVDA", "2024-05-17"):
            return 2
        if _skipped(o, "NVDA", "2024-05-21"):
            return 1
    except Exception:
        pass
    return None


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(ed, "OUT_DIR", out)
    monkeypatch.setattr(st, "OUT_DIR", out)
    state = {"dates": FAKE, "asked": [], "error": None}

    def fake_dates(symbol, allow_download=True):
        state["asked"].append(symbol)
        if state["error"]:
            raise state["error"]
        return np.array(state["dates"].get(symbol, []), dtype="datetime64[D]")

    monkeypatch.setattr(ed, "earnings_dates", fake_dates)

    def no_network(*a, **kw):
        raise OSError("no network in tests")

    monkeypatch.setattr(events, "earnings_dates", no_network)
    monkeypatch.setattr(events, "prefetch_earnings", no_network)
    calls, plan = [], {}

    def fake(make_overlay, name, *a, **kw):
        o1, o2 = make_overlay(), make_overlay()
        v = _variant_of(o1)
        calls.append({"overlay": o1, "overlay2": o2, "name": name, "variant": v, "years": kw.get("years"),
                      "source": kw.get("source", a[0] if a else "auto"), "asked_at_call": len(state["asked"])})
        verdict = plan.get(v, "keep")
        res = {"name": name, "verdict": verdict, "reason": f"Made-up reason ({verdict}).", "rows": _rows(verdict)}
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text(f"# Signal test: {name}\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(ed, "compare"):
        monkeypatch.setattr(ed, "compare", fake)

    def run(verdicts=None, argv=("--source", "synthetic", "--years", "0.5")):
        plan.clear()
        plan.update(verdicts or {1: "drop", 2: "keep"})
        code = ed.main(list(argv))
        assert code in (0, None)
        report = out / "earnings_days.md"
        return (report.read_text() if report.exists() else ""), capsys.readouterr().out

    return run, calls, out, state


def _paragraphs(md):
    found = []
    for block in re.split(r"\n\s*\n", md.strip()):
        text = "\n".join(ln for ln in block.splitlines() if not re.match(r"^#{1,6}\s", ln)).strip()
        if text:
            found.append(text)
    return found


def _sentences(text):
    return len(re.findall(r"[.!?](?:\s|$)", text.strip()))


def _outcome_after_verdict(line):
    low = line.lower()
    if "verdict" not in low:
        return None
    after = low[low.index("verdict"):]
    hits = [(m.start(), o) for o in OUTCOMES for m in [re.search(rf"\b{o}\b", after)] if m]
    return min(hits)[1] if hits else None


def _row_line(lines, start, value):
    v = re.escape(f"{value * 100:.1f}")
    for k, ln in enumerate(lines):
        if re.match(rf"\|\s*{re.escape(str(start))}\b", ln) and re.search(rf"(?<![\d.]){v}(?![\d])", ln):
            return k
    return None


def test_fetches_dates_once_per_stock_before_the_runs(stage):
    run, calls, _, state = stage
    run()
    for s in STOCKS:
        assert state["asked"].count(s) == 1, (s, state["asked"])
    assert len(state["asked"]) == len(set(state["asked"]))
    assert all(c["asked_at_call"] >= len(STOCKS) for c in calls)


def test_runs_each_variant_with_fresh_overlays_from_those_dates(stage):
    run, calls, _, _ = stage
    run()
    assert sorted(c["variant"] or 0 for c in calls) == [1, 2]
    assert len({c["name"] for c in calls}) == 2
    for c in calls:
        assert c["source"] == "synthetic" and c["years"] == 0.5
        assert isinstance(c["overlay"], _cls()) and c["overlay"] is not c["overlay2"]
        o = c["overlay"]
        assert _skipped(o, "NVDA", "2024-05-22") and _passed(o, "SPY", "2024-05-22")
        assert _skipped(o, "AAPL", "2024-05-02") and _skipped(o, "MSFT", "2024-04-25")


def test_dates_file_lists_dates_since_2024_without_duplicates(stage):
    run, _, out, _ = stage
    run()
    lines = (out / "earnings_days_dates.csv").read_text().strip().splitlines()
    assert lines[0].replace(" ", "") == "ticker,date"
    assert lines[1:] == ["AAPL,2024-05-02", "MSFT,2024-04-25", "NVDA,2024-02-21", "NVDA,2024-05-22", "NVDA,2024-08-28"]


@pytest.mark.parametrize("verdicts,best", [({1: "keep", 2: "drop"}, 1), ({1: "drop", 2: "keep"}, 2),
                                           ({1: "needs more data", 2: "drop"}, 1),
                                           ({1: "drop", 2: "needs more data"}, 2)])
def test_report_opens_with_two_sentence_summary_naming_best_variant(stage, verdicts, best):
    run, _, _, _ = stage
    md, _ = run(verdicts)
    paras = _paragraphs(md)
    first = paras[0]
    assert _sentences(first) == 2, first
    assert not first.lstrip().startswith("|")
    low = first.lower()
    assert f"variant {best}" in low and f"variant {3 - best}" not in low, first
    assert verdicts[best] in low, first
    assert md.strip().splitlines()[0].startswith("#")
    before = md[:md.index(first.splitlines()[0])]
    assert all(re.match(r"^#{1,6}\s", ln) for ln in before.splitlines() if ln.strip())


def test_report_explains_earnings_in_everyday_words(stage):
    run, _, _, _ = stage
    md, _ = run()
    second = _paragraphs(md)[1].lower()
    assert 1 <= _sentences(second) <= 2, second
    assert "earnings" in second and ("quarter" in second or "three months" in second)
    assert re.search(r"jump|move|swing", second)


@pytest.mark.parametrize("verdicts", [{1: "drop", 2: "keep"}, {1: "keep", 2: "needs more data"}])
def test_each_variant_has_rule_verdict_and_five_start_date_rows(stage, verdicts):
    run, _, _, _ = stage
    md, _ = run(verdicts)
    lines = md.splitlines()
    low = md.lower()
    assert "day before" in low and "day of" in low
    assert "3 trading days before" in low and "1 trading day after" in low
    verdict_lines = [(k, _outcome_after_verdict(ln)) for k, ln in enumerate(lines) if _outcome_after_verdict(ln)]
    assert len(verdict_lines) >= 2
    for variant, v in verdicts.items():
        rows = [_row_line(lines, s, x) for s, x in zip(START_DATES, SIG[v])]
        assert None not in rows, f"the 5 start-date rows of variant {variant} ({v})"
        before = [(k, o) for k, o in verdict_lines if k < min(rows)]
        assert before
        k, outcome = before[-1]
        assert outcome == v
        heads = [h for h in range(k + 1) if re.match(r"^#{1,6}\s", lines[h])]
        context = "\n".join(lines[(heads[-1] if heads else k):k + 1]).lower()
        assert f"variant {variant}" in context


@pytest.mark.parametrize("how", ["all_empty", "raises"])
def test_no_earnings_dates_is_said_plainly_and_does_not_crash(stage, how):
    run, _, out, state = stage
    if how == "raises":
        state["error"] = OSError("offline")
    else:
        state["dates"] = {}
    md, printed = run()
    text = (md + "\n" + printed).lower()
    assert re.search(r"no earnings dates|could not (load|find) any earnings dates|not find any earnings dates", text), text
    assert "needs more data" in md.lower()
    assert "traceback" not in text and "errno" not in text
    assert _sentences(_paragraphs(md)[0]) == 2
    assert not re.search(r"\bkeep\b", md.lower().replace("needs more data", ""))   # nothing was kept


# ---- the real with-and-without test on synthetic prices ----------------------------------------------------

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("earnings_days")
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    mp.setattr(ed, "OUT_DIR", out)
    mp.setattr(st, "OUT_DIR", out)
    quarterly = [str(d.date()) for d in pd.bdate_range("2023-01-04", "2027-01-01", freq="63B")]
    mp.setattr(ed, "earnings_dates",
               lambda sym, allow_download=True: np.array(quarterly if sym not in ("SPY", "QQQ") else [],
                                                         dtype="datetime64[D]"))

    def no_network(*a, **kw):
        raise OSError("no network in tests")

    mp.setattr(events, "prefetch_earnings", no_network)
    results = []
    real = st.compare

    def spy(*a, **kw):
        r = real(*a, **kw)
        results.append(r)
        return r

    mp.setattr(st, "compare", spy)
    if hasattr(ed, "compare"):
        mp.setattr(ed, "compare", spy)
    try:
        code = ed.main(["--source", "synthetic", "--years", "0.25"])
    finally:
        mp.undo()
    assert code in (0, None)
    return out, results


def test_synthetic_run_writes_verdicts_backed_by_five_rows_each(real_run):
    out, results = real_run
    assert len(results) == 2
    md = (out / "earnings_days.md").read_text()
    lines = md.splitlines()
    outcomes = [_outcome_after_verdict(ln) for ln in lines if _outcome_after_verdict(ln)]
    assert len(outcomes) >= 2
    for r in results:
        assert len(r["rows"]) == 5 and r["verdict"] in OUTCOMES and r["verdict"] in outcomes
        for row in r["rows"]:
            assert any(re.match(rf"\|\s*{re.escape(str(row['start']))}\b", ln) for ln in lines), row["start"]
    for s in START_DATES:
        assert sum(1 for ln in lines if re.match(rf"\|\s*{re.escape(s)}\b", ln)) >= 2
    assert _sentences(_paragraphs(md)[0]) == 2
    assert (out / "earnings_days_dates.csv").exists()
