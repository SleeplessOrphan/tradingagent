"""Task 68: do Congress members' published trades give the champion an edge?

Expected module: research/politician_signal.py (run as `python -m research.politician_signal`) with
  OUT_DIR   Path of the results folder (research/results); main() writes OUT_DIR / "politician_signal.md".
  INPUT     Path of the trades table it reads (research/results/politician_trades.csv, written by
            research/politician_trades.py). Tests point both at a temporary folder.
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Its constructor takes the trades
            table (a DataFrame with the politician_trades columns person, chamber, ticker, trade_date,
            published_date, side ("buy"/"sell"), amount_low, amount_high; dates may be strings, as read from the
            CSV) as its first positional argument.
            adjust(i, day, fc): count, for fc.symbol, the rows whose PUBLISHED date is on or before `day` and at
            most 29 calendar days before it (publication day itself counts, as research.politician_trades.known_by
            does; day +30 is left open, from day +31 the row no longer counts). Rows are counted, not dollars.
              more buys than sells  -> a bearish forecast (p_up < 0.5, a put) returns None; a bullish one passes
              more sells than buys  -> a bullish forecast (p_up > 0.5, a call) returns None; a bearish one passes
              equal (or none)       -> the forecast passes unchanged
            A trade made earlier but not yet published is ignored. adjust must work without setup()/observe().
            It never adds trades (only_extra False, extra() empty).
  main(argv=None)  argv: --source (default "auto"), --years. Calls research.signal_test.compare (looked up as
            signal_test.compare at call time) with a zero-argument callable that builds the overlay.
            Before the verdict the report states (a) the number of published trades for our 5 trading tickers
            (agent.config.WATCHLIST) with a PUBLISHED date from 1 January 2024 on, and (b) the typical delay
            between trade and publication: the median of (published_date - trade_date) in days. Fewer than 5
            such trades -> the verdict is "needs more data", whatever the with-and-without test says. A missing
            INPUT file -> a plain message saying the loader (research.politician_trades) must run first, no crash.
The saved sample is tests/fixtures/issue_68/politician_trades.csv (made-up people and trades): 7 qualifying trades,
median delay 25 days (both over the 7 qualifying rows and over all 9 rows; the mean is 27 days).
"""
from __future__ import annotations

import io
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from agent.config import WATCHLIST
from agent.model import Forecast
from agent.overlays import Overlay
from research import politician_signal as psig
from research import politician_trades as pt
from research import signal_test as st
from research.multi_start import START_DATES

SAMPLE = Path(__file__).parent / "fixtures" / "issue_68" / "politician_trades.csv"
HEADER = "person,chamber,ticker,trade_date,published_date,side,amount_low,amount_high\n"
OUTCOMES = ("keep", "drop", "needs more data")


# ---- helpers ------------------------------------------------------------------------------------------------

def _cls():
    found = [c for c in vars(psig).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == psig.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/politician_signal.py, found {found}"
    return found[0]


def _csv(rows) -> str:
    """rows: (ticker, side, trade_date, published_date[, person[, amount_low, amount_high]])."""
    lines = []
    for k, r in enumerate(rows):
        t, side, td, pd_ = r[:4]
        person = r[4] if len(r) > 4 else f"Member {k}"
        lo, hi = (r[5], r[6]) if len(r) > 6 else (1001, 15000)
        lines.append(f"{person},House,{t},{td},{pd_},{side},{lo},{hi}\n")
    return HEADER + "".join(lines)


def _table(rows) -> pd.DataFrame:
    """A trades table as read back from the CSV (dates are strings)."""
    return pd.read_csv(io.StringIO(_csv(rows)))


def _ask(o, symbol, day, p_up):
    d = pd.Timestamp(day)
    fc = Forecast(symbol, d, p_up)
    return fc, o.adjust(0, d, fc)


def _skipped(o, symbol, day, p_up):
    return _ask(o, symbol, day, p_up)[1] is None


def _passed(o, symbol, day, p_up):
    fc, out = _ask(o, symbol, day, p_up)
    return out is not None and out.symbol == fc.symbol and out.p_up == fc.p_up and pd.Timestamp(out.date) == fc.date


PUT, CALL = 0.2, 0.8


# ---- the overlay --------------------------------------------------------------------------------------------

def test_is_one_overlay_that_only_filters():
    o = _cls()(_table([("NVDA", "buy", "2024-01-03", "2024-02-12")]))
    assert isinstance(o, Overlay)
    assert o.only_extra is False
    day = pd.Timestamp("2024-02-20")
    assert list(o.extra(0, day, [Forecast("NVDA", day, PUT), Forecast("NVDA", day, CALL)])) == []


def test_trade_ignored_until_published_even_when_traded_40_days_earlier():
    # bought 3 Jan 2024, only published (made public) 12 Feb 2024: 40 days later
    o = _cls()(_table([("NVDA", "buy", "2024-01-03", "2024-02-12")]))
    for day in ("2024-01-03", "2024-01-04", "2024-01-10", "2024-01-31", "2024-02-02", "2024-02-09", "2024-02-11"):
        assert _passed(o, "NVDA", day, PUT), f"{day}: the buy was not public yet, the put must go through"
    assert _skipped(o, "NVDA", "2024-02-12", PUT), "publication day: the buy counts from this day"
    assert _skipped(o, "NVDA", "2024-02-13", PUT)


def test_window_runs_from_publication_not_trade_date():
    # 23 and 29 days after publication are 63 and 69 days after the trade: still inside the window
    o = _cls()(_table([("NVDA", "buy", "2024-01-03", "2024-02-12")]))
    assert _skipped(o, "NVDA", "2024-03-06", PUT)      # +23 days after publication
    assert _skipped(o, "NVDA", "2024-03-12", PUT)      # +29
    assert _passed(o, "NVDA", "2024-03-14", PUT)       # +31
    assert _passed(o, "NVDA", "2024-04-15", PUT)       # much later


def test_more_buys_skips_puts_allows_calls_and_stops_30_days_after_last_publication():
    o = _cls()(_table([("AAPL", "buy", "2024-02-20", "2024-03-01", "Member A"),
                       ("AAPL", "buy", "2024-02-28", "2024-03-11", "Member B")]))
    assert _passed(o, "AAPL", "2024-02-29", PUT)        # nothing published yet
    for day in ("2024-03-01", "2024-03-05", "2024-03-11", "2024-03-25",
                "2024-04-05",                           # 35 days after the first buy, 25 after the last
                "2024-04-09"):                          # 29 days after the last publication
        assert _skipped(o, "AAPL", day, PUT), day
        for p in (0.51, CALL, 0.95):
            assert _passed(o, "AAPL", day, p), (day, p)
    for day in ("2024-04-11", "2024-04-15", "2024-06-03"):   # 31, 35, 84 days after the last publication
        assert _passed(o, "AAPL", day, PUT), day
        assert _passed(o, "AAPL", day, CALL), day


def test_more_sells_skips_calls_allows_puts_and_stops_after_30_days():
    o = _cls()(_table([("MSFT", "sell", "2024-07-25", "2024-09-03")]))
    assert _passed(o, "MSFT", "2024-09-02", CALL)       # the day before publication
    assert _passed(o, "MSFT", "2024-08-01", CALL)       # after the trade, before publication
    for day in ("2024-09-03", "2024-09-04", "2024-09-17", "2024-10-02"):   # +0, +1, +14, +29
        assert _skipped(o, "MSFT", day, CALL), day
        assert _skipped(o, "MSFT", day, 0.51), day
        for p in (0.05, PUT, 0.49):
            assert _passed(o, "MSFT", day, p), (day, p)
    for day in ("2024-10-04", "2024-10-07", "2025-01-06"):   # +31, +34 and much later
        assert _passed(o, "MSFT", day, CALL), day


def test_equal_buys_and_sells_change_nothing():
    o = _cls()(_table([("NVDA", "buy", "2024-05-01", "2024-05-06", "Member A"),
                       ("NVDA", "sell", "2024-05-02", "2024-05-08", "Member B")]))
    assert _skipped(o, "NVDA", "2024-05-07", PUT)       # only the buy is public yet
    assert _passed(o, "NVDA", "2024-05-07", CALL)
    for day in ("2024-05-08", "2024-05-20", "2024-06-04"):   # one buy, one sell in the window
        assert _passed(o, "NVDA", day, PUT), day
        assert _passed(o, "NVDA", day, CALL), day


def test_counts_trades_not_dollars_and_only_the_last_30_days():
    # two small buys against one huge sell: buys outnumber sells
    o = _cls()(_table([("AAPL", "buy", "2024-02-20", "2024-03-01", "Member A", 1001, 15000),
                       ("AAPL", "buy", "2024-02-28", "2024-03-11", "Member B", 1001, 15000),
                       ("AAPL", "sell", "2024-03-15", "2024-03-20", "Member C", 1000001, 5000000)]))
    # 25 Mar: 2 buys, 1 sell in the window -> buys win
    assert _skipped(o, "AAPL", "2024-03-25", PUT)
    assert _passed(o, "AAPL", "2024-03-25", CALL)
    # 5 Apr: the first buy (+35 days) has dropped out -> 1 buy, 1 sell -> nothing changes
    assert _passed(o, "AAPL", "2024-04-05", PUT)
    assert _passed(o, "AAPL", "2024-04-05", CALL)
    # 15 Apr: the second buy (+35) has dropped out too, the sell (+26) is still in -> sells win
    assert _skipped(o, "AAPL", "2024-04-15", CALL)
    assert _passed(o, "AAPL", "2024-04-15", PUT)
    # 21 Apr: the sell (+32) has dropped out -> nothing in the window
    assert _passed(o, "AAPL", "2024-04-21", PUT)
    assert _passed(o, "AAPL", "2024-04-21", CALL)


def test_sell_traded_earlier_but_published_later_is_not_seen_early():
    o = _cls()(_table([("AAPL", "buy", "2024-05-01", "2024-05-06", "Member A"),
                       ("AAPL", "sell", "2024-04-25", "2024-05-20", "Member B")]))
    assert _skipped(o, "AAPL", "2024-05-10", PUT), "only the buy is public on 10 May"
    assert _skipped(o, "AAPL", "2024-05-17", PUT)
    assert _passed(o, "AAPL", "2024-05-20", PUT), "the sell is public from 20 May: 1 buy, 1 sell"
    assert _passed(o, "AAPL", "2024-05-20", CALL)


def test_only_the_traded_ticker_is_affected():
    o = _cls()(_table([("AAPL", "buy", "2024-09-27", "2024-10-01"), ("NVDA", "sell", "2024-09-27", "2024-10-01")]))
    assert _skipped(o, "AAPL", "2024-10-10", PUT)
    assert _skipped(o, "NVDA", "2024-10-10", CALL)
    for sym in ("MSFT", "SPY", "QQQ"):
        assert _passed(o, sym, "2024-10-10", PUT), sym
        assert _passed(o, sym, "2024-10-10", CALL), sym


def test_answer_does_not_depend_on_the_order_of_questions():
    """No memory of 'later' days: asking about a later day first must not leak into an earlier one."""
    o = _cls()(_table([("NVDA", "buy", "2024-01-03", "2024-02-12")]))
    assert _skipped(o, "NVDA", "2024-02-20", PUT)
    assert _passed(o, "NVDA", "2024-02-11", PUT)
    assert _passed(o, "NVDA", "2024-01-20", PUT)
    assert _skipped(o, "NVDA", "2024-02-12", PUT)
    assert _passed(o, "NVDA", "2024-04-01", PUT)
    assert _skipped(o, "NVDA", "2024-03-01", PUT)


def test_empty_table_changes_nothing():
    o = _cls()(pd.read_csv(io.StringIO(HEADER)))
    for sym in WATCHLIST:
        assert _passed(o, sym, "2024-06-03", PUT), sym
        assert _passed(o, sym, "2024-06-03", CALL), sym


def test_duplicate_rows_and_datetime_columns():
    t = _table([("AAPL", "buy", "2024-09-27", "2024-10-01", "Member A"),
                ("AAPL", "buy", "2024-09-27", "2024-10-01", "Member A")])
    o = _cls()(t)
    assert _skipped(o, "AAPL", "2024-10-15", PUT)
    assert _passed(o, "AAPL", "2024-10-15", CALL)
    assert _passed(o, "AAPL", "2024-11-04", PUT)
    # the same table with real dates (as research.politician_trades.load returns it)
    t2 = t.copy()
    t2["trade_date"] = pd.to_datetime(t2["trade_date"])
    t2["published_date"] = pd.to_datetime(t2["published_date"])
    o2 = _cls()(t2)
    assert _passed(o2, "AAPL", "2024-09-30", PUT)
    assert _skipped(o2, "AAPL", "2024-10-01", PUT)
    assert _skipped(o2, "AAPL", "2024-10-30", PUT)
    assert _passed(o2, "AAPL", "2024-11-01", PUT)


def test_overlay_does_not_change_the_table():
    t = _table([("NVDA", "buy", "2024-01-03", "2024-02-12"), ("AAPL", "sell", "2024-09-27", "2024-10-01")])
    before = t.copy()
    o = _cls()(t)
    for day in ("2024-02-01", "2024-02-20", "2024-10-10"):
        for p in (PUT, CALL):
            _ask(o, "NVDA", day, p)
            _ask(o, "AAPL", day, p)
    pd.testing.assert_frame_equal(t, before)


def test_saved_sample_through_the_overlay():
    o = _cls()(pd.read_csv(SAMPLE))
    assert _passed(o, "NVDA", "2024-02-01", PUT)        # traded 3 Jan, published 12 Feb
    assert _skipped(o, "NVDA", "2024-02-20", PUT)
    assert _skipped(o, "AAPL", "2024-03-10", CALL)      # a sell published 7 Mar
    assert _passed(o, "AAPL", "2024-03-10", PUT)
    assert _skipped(o, "SPY", "2024-01-20", PUT)        # traded in Dec 2023, published 14 Jan 2024
    assert _passed(o, "SPY", "2023-12-15", PUT)
    assert _passed(o, "QQQ", "2024-03-10", PUT)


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
    assert hasattr(psig, "INPUT"), "research/politician_signal.py must name its input file INPUT"
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(psig, "OUT_DIR", out)
    monkeypatch.setattr(psig, "INPUT", out / "politician_trades.csv")
    monkeypatch.setattr(st, "OUT_DIR", out)
    monkeypatch.setattr(pt, "RESULTS", out)
    calls = []

    def fake(make_overlay, name, *a, **kw):
        source = kw.get("source", a[0] if a else "auto")
        calls.append({"overlay": make_overlay(), "overlay2": make_overlay(), "name": name, "source": source})
        res = {"name": name, "verdict": "keep", "reason": "Made-up result for this test.", "rows": _fake_rows()}
        dest = kw.get("out") or (a[2] if len(a) > 2 else None) or out / f"{name}.json"
        Path(dest).write_text(json.dumps(res))
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(psig, "compare"):
        monkeypatch.setattr(psig, "compare", fake)

    def run(csv_text=None):
        if csv_text is not None:
            (out / "politician_trades.csv").write_text(csv_text)
        code = psig.main(["--source", "synthetic", "--years", "0.5"])
        assert code in (0, None)
        return (out / "politician_signal.md").read_text()

    return run, calls, out


def _paragraphs(md):
    return [p.strip() for p in re.split(r"\n\s*\n", md.strip()) if p.strip()]


def _first_paragraph(md):
    return next(p for p in _paragraphs(md) if not p.startswith("#"))


_OTHER_NUMBERS = re.compile(
    r"\b\d+(?:\.\d+)?\s+(?:[a-z-]+\s+){0,2}(?:tickers?|stocks?|symbols?|compan(?:y|ies)|names?|funds?|start|dates?|"
    r"days?|weeks?|months?|years?)\b|\b(?:january|jan)\.?\s+\d+(?:st|nd|rd|th)?,?\s+\d{4}|\b(?:january|jan)\.?\s+\d{4}|"
    r"\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b|\d+(?:\.\d+)?\s*%", re.I)


def _count_line(md, n):
    """Index of the first line that mentions trades together with the number n (ignoring numbers that count
    tickers, start dates or days, percentages, and dates or years such as "our 5 tickers" or "since January 2024")."""
    for k, ln in enumerate(md.splitlines()):
        if ln.lstrip().startswith("|"):
            continue                                    # table rows are not the count
        rest = _OTHER_NUMBERS.sub(" ", ln)
        if re.search(r"trade|disclos", ln, re.I) and re.search(rf"(?<![\d.,]){n}(?![\d.,]?\d)", rest):
            return k
    return None


def _delay_line(md, days):
    """Index of the first line giving a delay of `days` days between trade and publication."""
    for k, ln in enumerate(md.splitlines()):
        if (re.search(r"delay|publish|disclos|late|wait|after", ln, re.I)
                and re.search(rf"(?<![\d.,]){days}(?:\.0+)?\s+(?:calendar\s+)?days?\b", ln, re.I)):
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


QUALIFYING_4 = [("NVDA", "buy", "2024-01-03", "2024-02-12"), ("AAPL", "sell", "2024-03-04", "2024-03-14"),
                ("MSFT", "buy", "2024-05-01", "2024-05-21"), ("NVDA", "sell", "2025-08-01", "2025-08-31")]
NOT_QUALIFYING = [("JPM", "buy", "2024-04-01", "2024-04-03"),      # not one of our 5 trading tickers
                  ("TSLA", "sell", "2025-01-06", "2025-01-08"),    # not one of our 5 trading tickers
                  ("MSFT", "buy", "2023-10-02", "2023-11-03"),     # published before 2024
                  ("AAPL", "sell", "2023-09-01", "2023-12-29")]    # published before 2024


def test_sample_report_has_count_delay_verdict_rows_and_changed_trades(stage):
    run, calls, out = stage
    shutil.copy(SAMPLE, out / "politician_trades.csv")
    md = run()
    # ran the with-and-without test once on synthetic prices, with a fresh overlay of the study's own kind
    assert len(calls) == 1
    c = calls[0]
    assert c["source"] == "synthetic"
    assert isinstance(c["overlay"], _cls()) and c["overlay"] is not c["overlay2"]
    # the overlay handed to the test was built from the saved sample
    assert _skipped(c["overlay"], "NVDA", "2024-02-20", PUT) and _passed(c["overlay"], "NVDA", "2024-02-01", PUT)
    # 7 published trades for our tickers since Jan 2024 (8 rows are for our tickers, 8 published from 2024 on)
    k = _count_line(md, 7)
    assert k is not None, "the report must say there were 7 published trades for our tickers since January 2024"
    # the typical (median) delay between trade and publication is 25 days
    d = _delay_line(md, 25)
    assert d is not None, "the report must give the typical delay between trade and publication (25 days)"
    v, outcome = _verdict_line(md)
    assert v is not None and outcome == "keep"
    assert k <= v, "the trade count comes before the verdict"
    assert d <= v, "the typical delay comes before the verdict"
    # the 5 start-date rows with their numbers
    lines = md.splitlines()
    for s in START_DATES:
        assert any(re.match(rf"\|\s*{s}\b", ln) for ln in lines), s
    for x in FAKE_SIGNAL + FAKE_PLAIN:
        assert f"{x * 100:.1f}" in md
    # how many trades the signal changed (3+4+5+6+7)
    assert any("changed" in ln.lower() and re.search(r"(?<![\d.])25(?![\d.]\d)", ln) for ln in lines
               if not ln.lstrip().startswith("|"))


def test_report_opens_with_two_sentence_beginner_summary(stage):
    run, _, out = stage
    shutil.copy(SAMPLE, out / "politician_trades.csv")
    md = run()
    first = _first_paragraph(md)
    assert len(re.findall(r"[.!?](?:\s|$)", first)) == 2, first
    assert re.search(r"congress|politician", first, re.I)
    assert md.lstrip().startswith("#") or _paragraphs(md)[0] == first


def test_fewer_than_five_trades_needs_more_data(stage):
    run, calls, _ = stage
    md = run(_csv(QUALIFYING_4 + NOT_QUALIFYING))
    k = _count_line(md, 4)
    assert k is not None, "the report must say there were 4 published trades"
    v, outcome = _verdict_line(md)
    assert v is not None and outcome == "needs more data"
    assert k <= v
    assert "needs more data" in md.lower()


def test_exactly_five_trades_is_enough(stage):
    run, calls, _ = stage
    five = QUALIFYING_4 + [("AAPL", "buy", "2026-02-02", "2026-02-04")]
    md = run(_csv(five + NOT_QUALIFYING))
    k = _count_line(md, 5)
    v, outcome = _verdict_line(md)
    assert k is not None and v is not None and k <= v
    assert outcome == "keep"
    assert len(calls) == 1


def test_count_uses_published_date_not_trade_date(stage):
    run, _, _ = stage
    # traded in December 2023 but published in January 2024: these count; published late 2023: they don't
    rows = QUALIFYING_4 + [("SPY", "buy", "2023-12-01", "2024-01-14"),
                           ("QQQ", "sell", "2023-12-20", "2024-01-02")] + NOT_QUALIFYING
    md = run(_csv(list(reversed(rows))))
    k = _count_line(md, 6)
    v, outcome = _verdict_line(md)
    assert k is not None and v is not None and k <= v
    assert outcome == "keep"


def test_empty_trades_table_does_not_crash(stage):
    run, _, _ = stage
    md = run(HEADER)
    assert _count_line(md, 0) is not None or re.search(r"\bno (published )?(qualifying )?trades\b", md, re.I)
    assert _verdict_line(md)[1] == "needs more data"
    assert "Traceback" not in md


def test_missing_input_gives_plain_message(stage):
    run, calls, out = stage
    assert not (out / "politician_trades.csv").exists()
    md = run()          # must not raise
    low = md.lower()
    assert "first" in low
    assert "politician_trades" in low or "loader" in low
    assert "traceback" not in low and "error:" not in low and "errno" not in low
    assert calls == []  # nothing to test without the table


# ---- the real with-and-without test on synthetic prices, with the saved sample -------------------------------

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("politician_signal")
    shutil.copy(SAMPLE, out / "politician_trades.csv")
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    mp.setattr(psig, "OUT_DIR", out)
    mp.setattr(psig, "INPUT", out / "politician_trades.csv")
    mp.setattr(st, "OUT_DIR", out)
    mp.setattr(pt, "RESULTS", out)
    results = []
    real = st.compare

    def spy(*a, **kw):
        r = real(*a, **kw)
        results.append(r)
        return r

    mp.setattr(st, "compare", spy)
    if hasattr(psig, "compare"):
        mp.setattr(psig, "compare", spy)
    try:
        code = psig.main(["--source", "synthetic", "--years", "0.5"])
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
    md = (out / "politician_signal.md").read_text()
    lines = md.splitlines()
    for r in res["rows"]:
        assert any(re.match(rf"\|\s*{re.escape(str(r['start']))}\b", ln) for ln in lines), r["start"]
    # 7 published trades in the sample: enough, so the verdict is the with-and-without test's own
    assert _count_line(md, 7) is not None
    assert _delay_line(md, 25) is not None
    v, outcome = _verdict_line(md)
    assert outcome == res["verdict"]
    total = sum(int(r["trades_changed"]) for r in res["rows"])
    assert any("changed" in ln.lower() and re.search(rf"(?<![\d.]){total}(?![\d.]\d)", ln) for ln in lines
               if not ln.lstrip().startswith("|"))
    assert len(re.findall(r"[.!?](?:\s|$)", _first_paragraph(md))) == 2
