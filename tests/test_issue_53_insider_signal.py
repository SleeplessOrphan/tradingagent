"""Task 53: does skipping put trades after company insiders bought their own stock help the champion?

Expected module: research/insider_signal.py (run as `python -m research.insider_signal`) with
  OUT_DIR   Path of the results folder (research/results); main() writes OUT_DIR / "insider_signal.md".
  INPUT     Path of the purchase table it reads (research/results/insider_buys.csv, written by
            research/insider_buys.py). Tests point both at a temporary folder.
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Its constructor takes the purchase
            table (a DataFrame with the insider_buys columns ticker, trade_date, filing_date, role, shares, value;
            dates may be strings, as read from the CSV) as its first positional argument.
            adjust(i, day, fc) returns None (skip) for a bearish forecast (p_up < 0.5, a put trade) on a ticker
            with an insider purchase whose FILING date is on or before `day` and at most 29 days before it
            (calendar days; filing day itself counts, as research.insider_buys.known_by does). Day 30 is left
            open; from 31 days after the filing the put is allowed again. Bullish forecasts (calls) always pass.
            A purchase traded earlier but not yet filed is ignored. adjust must work without setup()/observe().
            It never adds trades (only_extra False, extra() empty).
  main(argv=None)  argv: --source (default "auto"), --years. Calls research.signal_test.compare (looked up as
            signal_test.compare at call time) with a zero-argument callable that builds the overlay.
            The report counts "qualifying purchases": rows for our 5 trading tickers (agent.config.WATCHLIST) with
            a filing date from 1 January 2024 on. Fewer than 5 -> the verdict is "needs more data", whatever the
            with-and-without test says. A missing INPUT file -> a plain message saying the loader
            (research.insider_buys) must run first, no crash.
The saved sample is tests/fixtures/issue_53/insider_buys.csv (made-up rows, 7 qualifying purchases).
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from agent.config import WATCHLIST
from agent.model import Forecast
from agent.overlays import Overlay
from research import insider_buys as ib
from research import insider_signal as isig
from research import signal_test as st
from research.multi_start import START_DATES

SAMPLE = Path(__file__).parent / "fixtures" / "issue_53" / "insider_buys.csv"
HEADER = "ticker,trade_date,filing_date,role,shares,value\n"
OUTCOMES = ("keep", "drop", "needs more data")


# ---- helpers ------------------------------------------------------------------------------------------------

def _cls():
    found = [c for c in vars(isig).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == isig.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/insider_signal.py, found {found}"
    return found[0]


def _table(rows: list[tuple]) -> pd.DataFrame:
    """A purchase table as read back from the CSV (dates are strings)."""
    text = HEADER + "".join(f"{t},{td},{fd},director,100.0,10000.0\n" for t, td, fd in rows)
    return pd.read_csv(io.StringIO(text))


def _ask(o, symbol, day, p_up):
    d = pd.Timestamp(day)
    fc = Forecast(symbol, d, p_up)
    return fc, o.adjust(0, d, fc)


def _skipped(o, symbol, day, p_up=0.2):
    return _ask(o, symbol, day, p_up)[1] is None


def _passed(o, symbol, day, p_up=0.2):
    fc, out = _ask(o, symbol, day, p_up)
    return out is not None and out.symbol == fc.symbol and out.p_up == fc.p_up and pd.Timestamp(out.date) == fc.date


# ---- the overlay --------------------------------------------------------------------------------------------

def test_is_one_overlay_that_only_filters():
    o = _cls()(_table([("NVDA", "2024-01-16", "2024-02-15")]))
    assert isinstance(o, Overlay)
    assert o.only_extra is False
    assert list(o.extra(0, pd.Timestamp("2024-02-20"), [Forecast("NVDA", pd.Timestamp("2024-02-20"), 0.2)])) == []


def test_purchase_ignored_until_its_filing_date_even_after_trade_date():
    # bought 16 Jan, but only filed (made public) on 15 Feb
    o = _cls()(_table([("NVDA", "2024-01-16", "2024-02-15")]))
    for day in ("2024-01-16", "2024-01-17", "2024-01-31", "2024-02-09", "2024-02-14"):
        assert _passed(o, "NVDA", day), f"{day}: the purchase was not public yet, the put must go through"
    assert _skipped(o, "NVDA", "2024-02-15"), "filing day: the purchase counts from this day"
    assert _skipped(o, "NVDA", "2024-02-16")


def test_late_filing_window_starts_at_filing_not_trade():
    # traded 3 Jun, filed 15 Jul (6 weeks late). 23 days after filing is 65 days after the trade: still skipped.
    o = _cls()(_table([("MSFT", "2024-06-03", "2024-07-15")]))
    assert _passed(o, "MSFT", "2024-07-10")            # 37 days after the trade, before the filing
    assert _skipped(o, "MSFT", "2024-08-07")            # 23 days after the filing
    assert _skipped(o, "MSFT", "2024-08-13")            # 29 days after the filing
    assert _passed(o, "MSFT", "2024-08-16")             # 32 days after the filing


def test_put_skipped_within_30_days_and_allowed_after():
    # filed Tuesday 1 Oct 2024
    o = _cls()(_table([("AAPL", "2024-09-27", "2024-10-01")]))
    assert _passed(o, "AAPL", "2024-09-30")             # the day before the filing
    for day in ("2024-10-01", "2024-10-02", "2024-10-15", "2024-10-30"):   # +0, +1, +14, +29 days
        assert _skipped(o, "AAPL", day), day
    for day in ("2024-11-01", "2024-11-04", "2024-12-02", "2025-06-02"):   # +31, +34, +62 days and much later
        assert _passed(o, "AAPL", day), day


def test_calls_always_pass():
    o = _cls()(_table([("AAPL", "2024-09-27", "2024-10-01")]))
    for day in ("2024-09-30", "2024-10-01", "2024-10-15", "2024-11-04"):
        for p in (0.51, 0.7, 0.95):
            fc, out = _ask(o, "AAPL", day, p)
            assert out is not None, (day, p)
            assert out.p_up == p and out.symbol == "AAPL"


def test_only_the_stock_insiders_bought_is_affected():
    o = _cls()(_table([("AAPL", "2024-09-27", "2024-10-01")]))
    assert _skipped(o, "AAPL", "2024-10-10")
    for sym in ("NVDA", "MSFT", "SPY", "QQQ"):
        assert _passed(o, sym, "2024-10-10"), sym


def test_several_purchases_and_tickers():
    o = _cls()(_table([
        ("NVDA", "2024-01-16", "2024-02-15"),
        ("NVDA", "2024-04-01", "2024-04-03"),
        ("MSFT", "2024-03-01", "2024-03-04"),
    ]))
    assert _skipped(o, "NVDA", "2024-03-01")            # 15 days after the first NVDA filing
    assert _passed(o, "NVDA", "2024-03-25")             # 39 days after it, before the second filing
    assert _skipped(o, "NVDA", "2024-04-03")            # second filing day
    assert _skipped(o, "NVDA", "2024-05-02")            # 29 days after the second filing
    assert _passed(o, "NVDA", "2024-05-06")             # 33 days after it
    assert _skipped(o, "MSFT", "2024-03-04")
    assert _passed(o, "MSFT", "2024-02-29")             # before the MSFT filing, although NVDA was within 30 days


def test_answer_does_not_depend_on_the_order_of_questions():
    """No memory of 'later' days: asking about a later day first must not leak into an earlier one."""
    o = _cls()(_table([("NVDA", "2024-01-16", "2024-02-15")]))
    assert _skipped(o, "NVDA", "2024-02-20")
    assert _passed(o, "NVDA", "2024-02-14")
    assert _passed(o, "NVDA", "2024-01-20")
    assert _skipped(o, "NVDA", "2024-02-15")
    assert _passed(o, "NVDA", "2024-04-01")
    assert _skipped(o, "NVDA", "2024-03-01")


def test_empty_table_skips_nothing():
    o = _cls()(pd.read_csv(io.StringIO(HEADER)))
    for sym in WATCHLIST:
        assert _passed(o, sym, "2024-06-03"), sym
        assert _passed(o, sym, "2024-06-03", p_up=0.8), sym


def test_duplicate_rows_and_datetime_columns():
    t = _table([("AAPL", "2024-09-27", "2024-10-01"), ("AAPL", "2024-09-27", "2024-10-01")])
    o = _cls()(t)
    assert _skipped(o, "AAPL", "2024-10-15")
    assert _passed(o, "AAPL", "2024-11-04")
    # the same table with real dates (as research.insider_buys.load returns it)
    t2 = t.copy()
    t2["trade_date"] = pd.to_datetime(t2["trade_date"])
    t2["filing_date"] = pd.to_datetime(t2["filing_date"])
    o2 = _cls()(t2)
    assert _passed(o2, "AAPL", "2024-09-30")
    assert _skipped(o2, "AAPL", "2024-10-01")
    assert _skipped(o2, "AAPL", "2024-10-30")
    assert _passed(o2, "AAPL", "2024-11-01")


def test_overlay_does_not_change_the_table():
    t = _table([("NVDA", "2024-01-16", "2024-02-15"), ("AAPL", "2024-09-27", "2024-10-01")])
    before = t.copy()
    o = _cls()(t)
    for day in ("2024-02-01", "2024-02-20", "2024-10-10"):
        _ask(o, "NVDA", day, 0.2)
        _ask(o, "AAPL", day, 0.2)
    pd.testing.assert_frame_equal(t, before)


def test_saved_sample_through_the_overlay():
    o = _cls()(pd.read_csv(SAMPLE))
    assert _passed(o, "NVDA", "2024-02-01")             # traded 16 Jan, filed 15 Feb
    assert _skipped(o, "NVDA", "2024-02-20")
    assert _skipped(o, "AAPL", "2024-03-20")
    assert _passed(o, "AAPL", "2024-05-01")
    assert _passed(o, "SPY", "2024-03-20")


# ---- main() with a stand-in for the with-and-without test (fast, fixed numbers) -----------------------------

FAKE_PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
FAKE_SIGNAL = [0.123, 0.134, 0.145, 0.156, 0.167]
FAKE_CHANGED = [3, 4, 5, 6, 7]                          # 25 in total


def _fake_rows():
    return [{"start": s, "plain_return": FAKE_PLAIN[i], "signal_return": FAKE_SIGNAL[i], "spy_return": 0.05,
             "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 38,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": FAKE_CHANGED[i]}
            for i, s in enumerate(START_DATES)]


@pytest.fixture()
def stage(tmp_path, monkeypatch):
    """Point every path at a temporary folder and replace signal_test.compare with a fixed stand-in saying 'keep'."""
    assert hasattr(isig, "INPUT"), "research/insider_signal.py must name its input file INPUT"
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(isig, "OUT_DIR", out)
    monkeypatch.setattr(isig, "INPUT", out / "insider_buys.csv")
    monkeypatch.setattr(st, "OUT_DIR", out)
    monkeypatch.setattr(ib, "RESULTS", out)
    calls = []

    def fake(make_overlay, name, *a, **kw):
        source = kw.get("source", a[0] if a else "auto")
        calls.append({"overlay": make_overlay(), "overlay2": make_overlay(), "name": name, "source": source})
        res = {"name": name, "verdict": "keep", "reason": "Made-up result for this test.", "rows": _fake_rows()}
        dest = kw.get("out") or (a[2] if len(a) > 2 else None) or out / f"{name}.json"
        Path(dest).write_text(json.dumps(res))
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(isig, "compare"):
        monkeypatch.setattr(isig, "compare", fake)

    def run(csv_text=None):
        if csv_text is not None:
            (out / "insider_buys.csv").write_text(csv_text)
        code = isig.main(["--source", "synthetic", "--years", "0.5"])
        assert code in (0, None)
        return (out / "insider_signal.md").read_text()

    return run, calls, out


def _paragraphs(md):
    return [p.strip() for p in re.split(r"\n\s*\n", md.strip()) if p.strip()]


def _first_paragraph(md):
    return next(p for p in _paragraphs(md) if not p.startswith("#"))


_OTHER_NUMBERS = re.compile(
    r"\b\d+\s+(?:[a-z-]+\s+){0,2}(?:tickers?|stocks?|symbols?|compan(?:y|ies)|names?|funds?|start|dates?|days?|"
    r"weeks?|months?|years?)\b|\b(?:january|jan)\.?\s+\d+(?:st|nd|rd|th)?,?\s+\d{4}|\b(?:january|jan)\.?\s+\d{4}|"
    r"\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b", re.I)


def _count_line(md, n):
    """Index of the first line that mentions purchases together with the number n (ignoring numbers that count
    tickers, start dates or days, and dates or years such as "our 5 tickers" or "since January 2024")."""
    for k, ln in enumerate(md.splitlines()):
        rest = _OTHER_NUMBERS.sub(" ", ln)
        if re.search(r"purchase", ln, re.I) and re.search(rf"(?<![\d.,]){n}(?![\d.,]?\d)", rest):
            return k
    return None


def _verdict_line(md):
    """(line index, outcome) of the first line stating the verdict."""
    for k, ln in enumerate(md.splitlines()):
        low = ln.lower()
        if "verdict" in low:
            after = low[low.index("verdict"):]
            hits = [(after.find(o), o) for o in OUTCOMES if re.search(rf"\b{o}\b", after)]
            if hits:
                return k, min(hits)[1]
    return None, None


def _csv(rows):
    return HEADER + "".join(f"{t},{td},{fd},director,100.0,10000.0\n" for t, td, fd in rows)


QUALIFYING_4 = [("NVDA", "2024-01-16", "2024-02-15"), ("AAPL", "2024-03-04", "2024-03-06"),
                ("MSFT", "2024-05-01", "2024-05-03"), ("NVDA", "2025-08-12", "2025-08-14")]
NOT_QUALIFYING = [("JPM", "2024-04-01", "2024-04-03"),     # not one of our 5 trading tickers
                  ("TSLA", "2025-01-06", "2025-01-08"),    # not one of our 5 trading tickers
                  ("MSFT", "2023-11-01", "2023-11-03"),    # before 2024
                  ("AAPL", "2023-10-02", "2023-10-04")]    # before 2024


def test_sample_report_has_count_verdict_rows_and_changed_trades(stage):
    run, calls, out = stage
    shutil.copy(SAMPLE, out / "insider_buys.csv")
    md = run()
    # ran the with-and-without test once on synthetic prices, with a fresh overlay of the study's own kind
    assert len(calls) == 1
    c = calls[0]
    assert c["source"] == "synthetic"
    assert isinstance(c["overlay"], _cls()) and c["overlay"] is not c["overlay2"]
    # the overlay handed to the test was built from the saved sample
    assert _skipped(c["overlay"], "NVDA", "2024-02-20") and _passed(c["overlay"], "NVDA", "2024-02-01")
    # 7 qualifying purchases (9 rows are for our tickers, 9 are from 2024 on, 11 in all)
    k = _count_line(md, 7)
    assert k is not None, "the report must say there were 7 qualifying purchases"
    v, outcome = _verdict_line(md)
    assert v is not None and outcome == "keep"
    assert k <= v, "the purchase count comes before the verdict"
    # the 5 start-date rows with their numbers
    lines = md.splitlines()
    for s in START_DATES:
        assert any(re.match(rf"\|\s*{s}\b", ln) for ln in lines), s
    for x in FAKE_SIGNAL + FAKE_PLAIN:
        assert f"{x * 100:.1f}" in md
    # how many trades the signal changed (3+4+5+6+7)
    assert any("changed" in ln.lower() and re.search(r"(?<![\d.])25(?![\d.]\d)", ln) for ln in lines)


def test_report_opens_with_two_sentence_beginner_summary(stage):
    run, _, out = stage
    shutil.copy(SAMPLE, out / "insider_buys.csv")
    md = run()
    first = _first_paragraph(md)
    assert len(re.findall(r"[.!?](?:\s|$)", first)) == 2, first
    assert "insider" in first.lower()
    assert md.lstrip().startswith("#") or _paragraphs(md)[0] == first


def test_fewer_than_five_purchases_needs_more_data(stage):
    run, calls, _ = stage
    md = run(_csv(QUALIFYING_4 + NOT_QUALIFYING))
    k = _count_line(md, 4)
    assert k is not None, "the report must say there were 4 qualifying purchases"
    v, outcome = _verdict_line(md)
    assert v is not None and outcome == "needs more data"
    assert k <= v
    assert "needs more data" in md.lower()


def test_exactly_five_purchases_is_enough(stage):
    run, calls, _ = stage
    five = QUALIFYING_4 + [("AAPL", "2026-02-02", "2026-02-04")]
    md = run(_csv(five + NOT_QUALIFYING))
    assert _count_line(md, 5) is not None
    v, outcome = _verdict_line(md)
    assert outcome == "keep"
    assert len(calls) == 1


def test_purchases_filed_in_2024_count_even_if_listed_out_of_order(stage):
    run, _, _ = stage
    rows = list(reversed(QUALIFYING_4 + [("MSFT", "2024-12-30", "2024-12-31")])) + NOT_QUALIFYING
    md = run(_csv(rows))
    assert _count_line(md, 5) is not None
    assert _verdict_line(md)[1] == "keep"


def test_empty_purchase_table_does_not_crash(stage):
    run, _, _ = stage
    md = run(HEADER)
    assert _count_line(md, 0) is not None or re.search(r"\bno (qualifying )?(insider )?purchases\b", md, re.I)
    assert _verdict_line(md)[1] == "needs more data"
    assert "Traceback" not in md


def test_missing_input_gives_plain_message(stage):
    run, calls, out = stage
    assert not (out / "insider_buys.csv").exists()
    md = run()          # must not raise
    low = md.lower()
    assert "first" in low
    assert "insider_buys" in low or "loader" in low
    assert "traceback" not in low and "error:" not in low
    assert calls == []  # nothing to test without the table


# ---- the real with-and-without test on synthetic prices, with the saved sample -------------------------------

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("insider_signal")
    shutil.copy(SAMPLE, out / "insider_buys.csv")
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    mp.setattr(isig, "OUT_DIR", out)
    mp.setattr(isig, "INPUT", out / "insider_buys.csv")
    mp.setattr(st, "OUT_DIR", out)
    mp.setattr(ib, "RESULTS", out)
    results = []
    real = st.compare

    def spy(*a, **kw):
        r = real(*a, **kw)
        results.append(r)
        return r

    mp.setattr(st, "compare", spy)
    if hasattr(isig, "compare"):
        mp.setattr(isig, "compare", spy)
    try:
        code = isig.main(["--source", "synthetic", "--years", "0.5"])
    finally:
        mp.undo()
    assert code in (0, None)
    return out, results


def test_synthetic_run_writes_report_backed_by_five_rows(real_run):
    out, results = real_run
    assert len(results) == 1
    res = results[0]
    assert len(res["rows"]) == 5
    assert res["verdict"] in OUTCOMES
    md = (out / "insider_signal.md").read_text()
    lines = md.splitlines()
    for r in res["rows"]:
        assert any(re.match(rf"\|\s*{re.escape(str(r['start']))}\b", ln) for ln in lines), r["start"]
    # 7 qualifying purchases in the sample: enough, so the verdict is the with-and-without test's own
    assert _count_line(md, 7) is not None
    v, outcome = _verdict_line(md)
    assert outcome == res["verdict"]
    total = sum(int(r["trades_changed"]) for r in res["rows"])
    assert any("changed" in ln.lower() and re.search(rf"(?<![\d.]){total}(?![\d.]\d)", ln) for ln in lines)
    assert len(re.findall(r"[.!?](?:\s|$)", _first_paragraph(md))) == 2
