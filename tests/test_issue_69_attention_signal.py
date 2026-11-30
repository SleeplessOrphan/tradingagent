"""Task 69: do sudden jumps in Wikipedia page views give the champion an edge?

Expected module: research/attention_signal.py (run as `python -m research.attention_signal`) with
  OUT_DIR   Path of the results folder (research/results); main() writes OUT_DIR / "attention_signal.md".
  INPUT     Path of the page-views table it reads (research/results/crowd_attention.csv, written by
            research/crowd_attention.py). Tests point both at a temporary folder.
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Its constructor takes
            (table, threshold) as its first two positional arguments: the page-views table (a DataFrame with the
            research.crowd_attention columns ticker, day, views, spike, available; dates may be strings, as read
            from the CSV, or real dates, as crowd_attention.parse/load return them; spike may be blank) and the
            spike threshold (2.0 or 3.0 in the study).
            The table's own `spike` column is the spike number (it is not worked out again from the views).
            A row "reaches" the threshold when spike >= threshold (a blank spike never does).
            adjust(i, day, fc): `day` is the morning the new trade would open (fc.date is the evening before).
              A row only counts once it is public, i.e. through crowd_attention.known_by(table, day)
              (available <= day; normally available is the calendar day after the views happened), so a spike
              is never used on the day of the views themselves.
              After a spike on view day D, new trades on that ticker (calls and puts alike) are skipped (None) on
              the first 3 trading days after D; from the 4th trading day after D they pass unchanged. Trading
              days are Monday to Friday (market holidays may be left out too; the tests avoid them).
              Other tickers are not affected. adjust must work without setup()/observe() and must not depend
              on which days were asked about before.
            It never adds trades or closes open ones (only_extra False, extra() empty, no early exit).
  main(argv=None)  argv: --source (default "auto"), --years. Calls research.signal_test.compare (looked up as
            signal_test.compare at call time) once per threshold (2 and 3 times the usual views), each with a
            zero-argument callable that builds a fresh overlay from the INPUT table, and a different name per
            threshold. Then writes OUT_DIR/attention_signal.md: a two-sentence plain-English summary first
            (only a title may come before it), a sentence explaining what a page-view spike is, the number of
            spike days since 1 January 2024 (view day on or after 2024-01-01, spike >= threshold, each day
            counted once) for every ticker in the table, and for each threshold its verdict followed by its
            5 start-date rows (table rows starting "| <start date>").
            The counts: one line per ticker (a table row or a sentence) naming the ticker and giving its count at
            2x and then its count at 3x, as digits (0 when there were none).
            The verdict: a line containing "verdict" followed by the outcome (keep / drop / needs more data);
            the threshold (e.g. "2x", "2 times", "twice") is named on that line or in the heading above it.
            A missing INPUT file -> a plain message saying the loader (research.crowd_attention) must run first
            (in the report or printed), no crash, no with-and-without test.
The saved sample is tests/fixtures/issue_69/crowd_attention.csv (made-up numbers). Spike days since January 2024:
  NVDA 5 at 2x, 4 at 3x (one day sits exactly on 2.0, one exactly on 3.0, one day is listed twice, and spikes on
  2023-06-15 and 2023-12-31 are before 2024); AAPL 1 and 0; MSFT 6 and 1; SPY 0 and 0; QQQ 1 and 1.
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
from research import attention_signal as asig     # expected module: research/attention_signal.py
from research import crowd_attention as ca
from research import signal_test as st
from research.multi_start import START_DATES

SAMPLE = Path(__file__).parent / "fixtures" / "issue_69" / "crowd_attention.csv"
HEADER = "ticker,day,views,spike,available\n"
OUTCOMES = ("keep", "drop", "needs more data")
PUT, CALL = 0.2, 0.8
EXPECTED_COUNTS = {"NVDA": (5, 4), "AAPL": (1, 0), "MSFT": (6, 1), "SPY": (0, 0), "QQQ": (1, 1)}


# ---- helpers ------------------------------------------------------------------------------------------------

def _cls():
    found = [c for c in vars(asig).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == asig.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/attention_signal.py, found {found}"
    return found[0]


def _csv(rows) -> str:
    """rows: (ticker, day, spike[, available]); spike None is a blank cell; available defaults to the next day."""
    lines = []
    for r in rows:
        t, d, s = r[:3]
        avail = r[3] if len(r) > 3 else (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        views = 1000 if s is None else int(round(1000 * s))
        lines.append(f"{t},{d},{views},{'' if s is None else s},{avail}\n")
    return HEADER + "".join(lines)


def _table(rows) -> pd.DataFrame:
    """A page-views table as read back from the CSV (dates are strings)."""
    return pd.read_csv(io.StringIO(_csv(rows)))


def _make(rows_or_table, threshold=2.0):
    t = rows_or_table if isinstance(rows_or_table, pd.DataFrame) else _table(rows_or_table)
    return _cls()(t, threshold)


def _ask(o, symbol, day, p_up, fc_date=None):
    d = pd.Timestamp(day)
    fd = pd.Timestamp(fc_date) if fc_date is not None else d - pd.offsets.BDay(1)   # the evening before
    i = len(pd.bdate_range("2023-01-02", d)) - 1
    fc = Forecast(symbol, fd, p_up)
    return fc, o.adjust(i, d, fc)


def _skipped(o, symbol, day, p_up=CALL, **kw):
    return _ask(o, symbol, day, p_up, **kw)[1] is None


def _passed(o, symbol, day, p_up=CALL, **kw):
    fc, out = _ask(o, symbol, day, p_up, **kw)
    return out is not None and out.symbol == fc.symbol and out.p_up == fc.p_up and pd.Timestamp(out.date) == fc.date


def _skipped_both(o, symbol, day):
    return _skipped(o, symbol, day, PUT) and _skipped(o, symbol, day, CALL)


def _passed_both(o, symbol, day):
    return _passed(o, symbol, day, PUT) and _passed(o, symbol, day, CALL)


# ---- the overlay --------------------------------------------------------------------------------------------

def test_is_one_overlay_that_only_filters_new_trades():
    o = _make([("NVDA", "2024-04-15", 4.0)])
    assert isinstance(o, Overlay)
    assert o.only_extra is False
    day = pd.Timestamp("2024-04-16")
    assert list(o.extra(0, day, [Forecast("NVDA", day, PUT), Forecast("NVDA", day, CALL)])) == []
    if hasattr(o, "should_exit"):   # trades already open are never closed early
        assert not o.should_exit(object(), 0, day)


def test_spike_is_not_used_until_the_day_after_the_views():
    # page views on Tuesday 9 April 2024 were 3.5 times the usual; published (known) from Wednesday 10 April
    o = _make([("NVDA", "2024-04-09", 3.5)])
    assert _passed_both(o, "NVDA", "2024-04-08"), "the day before the spike"
    assert _passed_both(o, "NVDA", "2024-04-09"), "the views of 9 April are not known on the morning of 9 April"
    # even if the forecast is dated the spike day itself, a trade opening that day must not see it
    assert _passed(o, "NVDA", "2024-04-09", PUT, fc_date="2024-04-09")
    assert _passed(o, "NVDA", "2024-04-09", CALL, fc_date="2024-04-09")
    assert _skipped_both(o, "NVDA", "2024-04-10"), "known from the next day: the new trade is skipped"


def test_row_is_ignored_until_its_available_date_even_when_published_late():
    # views of Monday 15 April, but (in this made-up table) only published on Thursday 18 April
    o = _make([("NVDA", "2024-04-15", 5.0, "2024-04-18")])
    for day in ("2024-04-15", "2024-04-16", "2024-04-17"):
        assert _passed_both(o, "NVDA", day), f"{day}: not public yet (known_by must be used)"
    assert _skipped_both(o, "NVDA", "2024-04-18"), "public and still the 3rd trading day after the spike"


def test_skips_for_three_trading_days_after_a_spike_then_allows():
    o = _make([("AAPL", "2024-04-15", 2.5)])          # Monday
    assert _passed_both(o, "AAPL", "2024-04-12")      # Friday before
    assert _passed_both(o, "AAPL", "2024-04-15")      # the spike day itself
    for day in ("2024-04-16", "2024-04-17", "2024-04-18"):   # 1st, 2nd, 3rd trading day after
        assert _skipped_both(o, "AAPL", day), day
    for day in ("2024-04-19", "2024-04-22", "2024-04-30", "2024-08-01"):   # 4th trading day on: allowed again
        assert _passed_both(o, "AAPL", day), day


def test_three_trading_days_run_over_the_weekend():
    o = _make([("MSFT", "2024-08-08", 4.0)])          # Thursday
    for day in ("2024-08-09", "2024-08-12", "2024-08-13"):   # Fri, Mon, Tue
        assert _skipped_both(o, "MSFT", day), day
    assert _passed_both(o, "MSFT", "2024-08-14")      # Wednesday: the 4th trading day after
    o = _make([("MSFT", "2024-08-16", 4.0)])          # Friday
    assert _passed_both(o, "MSFT", "2024-08-16")
    for day in ("2024-08-19", "2024-08-20", "2024-08-21"):
        assert _skipped_both(o, "MSFT", day), day
    assert _passed_both(o, "MSFT", "2024-08-22")


def test_weekend_page_view_spikes():
    o = _make([("SPY", "2024-08-03", 3.0)])           # Saturday; known from Sunday
    assert _passed_both(o, "SPY", "2024-08-02")
    for day in ("2024-08-05", "2024-08-06", "2024-08-07"):
        assert _skipped_both(o, "SPY", day), day
    assert _passed_both(o, "SPY", "2024-08-08")
    o = _make([("QQQ", "2025-03-09", 2.2)])           # Sunday; known from Monday
    assert _passed_both(o, "QQQ", "2025-03-07")
    for day in ("2025-03-10", "2025-03-11", "2025-03-12"):
        assert _skipped_both(o, "QQQ", day), day
    assert _passed_both(o, "QQQ", "2025-03-13")


@pytest.mark.parametrize("threshold,skip,keep", [
    (2.0, [2.0, 2.01, 2.5, 2.99, 3.0, 40.0], [1.0, 1.5, 1.99]),
    (3.0, [3.0, 3.01, 7.5], [1.0, 2.0, 2.5, 2.99]),
])
def test_threshold_is_reached_at_exactly_the_number(threshold, skip, keep):
    for s in skip:
        o = _make([("NVDA", "2024-04-15", s)], threshold)
        assert _skipped_both(o, "NVDA", "2024-04-16"), (threshold, s)
    for s in keep:
        o = _make([("NVDA", "2024-04-15", s)], threshold)
        assert _passed_both(o, "NVDA", "2024-04-16"), (threshold, s)


def test_a_new_spike_inside_the_window_extends_it():
    o = _make([("NVDA", "2024-04-15", 2.5), ("NVDA", "2024-04-16", 1.2), ("NVDA", "2024-04-17", 2.5)])
    for day in ("2024-04-16", "2024-04-17", "2024-04-18", "2024-04-19", "2024-04-22"):
        assert _skipped_both(o, "NVDA", day), day
    assert _passed_both(o, "NVDA", "2024-04-23")


def test_low_spike_after_a_big_one_does_not_end_the_window_early():
    o = _make([("NVDA", "2024-04-15", 9.0), ("NVDA", "2024-04-16", 0.8), ("NVDA", "2024-04-17", 1.0)])
    for day in ("2024-04-16", "2024-04-17", "2024-04-18"):
        assert _skipped_both(o, "NVDA", day), day
    assert _passed_both(o, "NVDA", "2024-04-19")


def test_only_the_spiking_ticker_is_affected():
    o = _make([("NVDA", "2024-04-15", 6.0), ("AAPL", "2024-04-15", 1.1)])
    assert _skipped_both(o, "NVDA", "2024-04-16")
    for sym in ("AAPL", "MSFT", "SPY", "QQQ"):
        assert _passed_both(o, sym, "2024-04-16"), sym


def test_blank_spikes_low_spikes_and_empty_table_change_nothing():
    # the first 28 days of a ticker have no spike number yet (blank in the CSV)
    o = _make([("NVDA", "2024-04-11", None), ("NVDA", "2024-04-12", None), ("NVDA", "2024-04-15", 1.9)])
    for day in ("2024-04-12", "2024-04-15", "2024-04-16", "2024-04-17"):
        assert _passed_both(o, "NVDA", day), day
    o = _cls()(pd.read_csv(io.StringIO(HEADER)), 2.0)
    for sym in WATCHLIST:
        assert _passed_both(o, sym, "2024-06-04"), sym


def test_single_row_table():
    o = _make([("QQQ", "2025-03-12", 2.0)])
    assert _passed_both(o, "QQQ", "2025-03-12")
    assert _skipped_both(o, "QQQ", "2025-03-13")
    assert _passed_both(o, "QQQ", "2025-03-18")


def test_answer_does_not_depend_on_the_order_of_questions():
    o = _make([("NVDA", "2024-04-09", 3.5)])
    assert _skipped_both(o, "NVDA", "2024-04-11")
    assert _passed_both(o, "NVDA", "2024-04-09")
    assert _passed_both(o, "NVDA", "2024-04-15")
    assert _skipped_both(o, "NVDA", "2024-04-10")
    assert _passed_both(o, "NVDA", "2024-04-08")
    assert _skipped_both(o, "NVDA", "2024-04-12")
    assert _passed_both(o, "NVDA", "2024-04-09")


def _api_answer(days, views):
    return {"items": [{"timestamp": d.strftime("%Y%m%d") + "00", "views": v} for d, v in zip(days, views)]}


def test_works_on_the_loader_s_own_table_with_dates_and_duplicates():
    # 41 ordinary days of 1000 views, then 3000 on Wednesday 10 April 2024 (spike exactly 3.0), then ordinary again
    days = pd.date_range("2024-03-01", "2024-04-30", freq="D")
    views = [3000 if d == pd.Timestamp("2024-04-10") else 1000 for d in days]
    table = ca.parse(_api_answer(days, views), "AAPL")
    assert table.loc[table["day"] == pd.Timestamp("2024-04-10"), "spike"].iloc[0] == pytest.approx(3.0)
    doubled = pd.concat([table, table], ignore_index=True)
    for t in (table, doubled):
        for threshold in (2.0, 3.0):
            o = _cls()(t, threshold)
            assert _passed_both(o, "AAPL", "2024-04-10"), threshold
            for day in ("2024-04-11", "2024-04-12", "2024-04-15"):
                assert _skipped_both(o, "AAPL", day), (threshold, day)
            assert _passed_both(o, "AAPL", "2024-04-16"), threshold
            assert _passed_both(o, "NVDA", "2024-04-11"), threshold


def test_overlay_does_not_change_the_table():
    t = _table([("NVDA", "2024-04-09", 3.5), ("AAPL", "2024-04-15", None), ("AAPL", "2024-04-16", 2.0)])
    before = t.copy()
    o = _cls()(t, 2.0)
    for day in ("2024-04-09", "2024-04-10", "2024-04-17", "2024-05-01"):
        for sym in ("NVDA", "AAPL"):
            _ask(o, sym, day, PUT)
            _ask(o, sym, day, CALL)
    pd.testing.assert_frame_equal(t, before)


def test_saved_sample_through_the_overlay():
    table = pd.read_csv(SAMPLE)
    two, three = _cls()(table, 2.0), _cls()(table, 3.0)
    # spike exactly 2.0 on Monday 4 March 2024
    assert _passed_both(two, "NVDA", "2024-03-04")
    assert _skipped_both(two, "NVDA", "2024-03-05")
    assert _passed_both(three, "NVDA", "2024-03-05")
    assert _passed_both(two, "NVDA", "2024-03-08")
    # 6.5 on Friday 10 May 2024: both thresholds skip Mon, Tue, Wed; Thursday is free
    for o in (two, three):
        assert _passed_both(o, "NVDA", "2024-05-10")
        for day in ("2024-05-13", "2024-05-14", "2024-05-15"):
            assert _skipped_both(o, "NVDA", day), day
        assert _passed_both(o, "NVDA", "2024-05-16")
    # 2.4 on Tuesday 11 June 2024 (AAPL) only reaches 2x
    assert _skipped_both(two, "AAPL", "2024-06-12")
    assert _passed_both(three, "AAPL", "2024-06-12")
    assert _passed_both(two, "MSFT", "2024-06-12")


# ---- main() with a stand-in for the with-and-without test (fast, fixed numbers) -----------------------------

PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
SIG = {"keep": [0.123, 0.134, 0.145, 0.156, 0.167], "drop": [0.071, 0.072, 0.073, 0.074, 0.076]}


def _rows(verdict):
    return [{"start": s, "plain_return": PLAIN[i], "signal_return": SIG[verdict][i], "spy_return": 0.05,
             "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 36,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": 4}
            for i, s in enumerate(START_DATES)]


def test_made_up_results_match_the_signal_test_rules():
    for v in SIG:
        assert st.decide(_rows(v))["verdict"] == v


def _threshold_of(o):
    """2 or 3, worked out from what the overlay does with the saved sample (None if it cannot be told)."""
    try:
        at_two = _skipped(o, "NVDA", "2024-03-05")          # after the 2.0 spike
        both = _skipped(o, "NVDA", "2024-05-13")            # after the 6.5 spike
    except Exception:
        return None
    if not both:
        return None
    return 2 if at_two else 3


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    """Point every path at a temporary folder and replace signal_test.compare with a fixed stand-in."""
    assert hasattr(asig, "INPUT"), "research/attention_signal.py must name its input file INPUT"
    assert hasattr(asig, "OUT_DIR"), "research/attention_signal.py must name its results folder OUT_DIR"
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(asig, "OUT_DIR", out)
    monkeypatch.setattr(asig, "INPUT", out / "crowd_attention.csv")
    monkeypatch.setattr(st, "OUT_DIR", out)
    monkeypatch.setattr(ca, "RESULTS", out)
    calls = []
    plan = {}

    def fake(make_overlay, name, *a, **kw):
        source = kw.get("source", a[0] if a else "auto")
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        o1, o2 = make_overlay(), make_overlay()
        t = _threshold_of(o1)
        calls.append({"overlay": o1, "overlay2": o2, "name": name, "source": source, "threshold": t})
        verdict = plan.get(t, "keep")
        res = {"name": name, "verdict": verdict, "reason": f"Made-up reason ({verdict}).", "rows": _rows(verdict)}
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text(f"# Signal test: {name}\n\nA generic report.\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(asig, "compare"):
        monkeypatch.setattr(asig, "compare", fake)

    def run(csv_text=None, sample=False, verdicts=None):
        plan.clear()
        plan.update(verdicts or {2: "drop", 3: "keep"})
        if sample:
            shutil.copy(SAMPLE, out / "crowd_attention.csv")
        elif csv_text is not None:
            (out / "crowd_attention.csv").write_text(csv_text)
        code = asig.main(["--source", "synthetic", "--years", "0.5"])
        assert code in (0, None)
        report = out / "attention_signal.md"
        md = report.read_text() if report.exists() else ""
        return md, capsys.readouterr().out

    return run, calls, out


def _paragraphs(md):
    """Blank-line separated blocks of text, with heading lines left out."""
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


MENTION = {2: re.compile(r"(?<![\d.])2(?:\.0+)?\s*(?:x\b|×|times\b)|\btwice\b|\bdoubl", re.I),
           3: re.compile(r"(?<![\d.])3(?:\.0+)?\s*(?:x\b|×|times\b)|\bthree times\b|\btripl", re.I)}
_NOT_COUNTS = re.compile(
    r"(?<![\d.])[23](?:\.0+)?\s*(?:x\b|×|times\b)|\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b|\d+(?:\.\d+)?\s*%|"
    r"\b\d+\s+(?:previous\s+|earlier\s+)?days?\s+(?:before|average|window)", re.I)


def _numbers(line):
    rest = _NOT_COUNTS.sub(" ", line)
    return [int(n) for n in re.findall(r"(?<![\d.])\d+(?![\d]|\.\d)", rest)]


def _has_subsequence(nums, want):
    it = iter(nums)
    return all(any(n == w for n in it) for w in want)


def _count_line(md, ticker, c2, c3):
    for k, ln in enumerate(md.splitlines()):
        if re.match(r"\s*\|\s*\d{4}-\d{2}-\d{2}", ln):
            continue                                    # the start-date rows are not the counts
        if re.search(rf"\b{ticker}\b", ln) and _has_subsequence(_numbers(ln), [c2, c3]):
            return k
    return None


def test_runs_both_thresholds_with_fresh_overlays_from_the_input(stage):
    run, calls, _ = stage
    run(sample=True)
    assert len(calls) == 2, "one with-and-without test per threshold"
    assert sorted(c["threshold"] for c in calls) == [2, 3], "thresholds 2 and 3, built from the input table"
    assert len({c["name"] for c in calls}) == 2, "each threshold needs its own name"
    for c in calls:
        assert c["source"] == "synthetic"
        assert isinstance(c["overlay"], _cls()) and c["overlay"] is not c["overlay2"]


def test_report_opens_with_two_sentence_summary_and_explains_a_spike(stage):
    run, _, _ = stage
    md, _ = run(sample=True)
    paras = _paragraphs(md)
    assert paras, "the report is empty"
    first = paras[0]
    assert _sentences(first) == 2, first
    assert re.search(r"wikipedia|page[- ]views?", first, re.I), first
    assert not first.lstrip().startswith("|")
    assert any(re.search(r"spike", ln, re.I) and re.search(r"usual|average|normal|typical", ln, re.I)
               and re.search(r"view", ln, re.I) for ln in md.splitlines() if not ln.lstrip().startswith("|")), \
        "a sentence must explain what a page-view spike is"


def test_report_gives_spike_days_since_2024_per_ticker_for_each_threshold(stage):
    run, _, _ = stage
    md, _ = run(sample=True)
    for ticker, (c2, c3) in EXPECTED_COUNTS.items():
        assert _count_line(md, ticker, c2, c3) is not None, \
            f"the report must give {ticker}'s spike days since January 2024: {c2} at 2x, then {c3} at 3x"


@pytest.mark.parametrize("verdicts", [{2: "drop", 3: "keep"}, {2: "keep", 3: "drop"}])
def test_each_threshold_has_its_verdict_and_its_five_start_date_rows(stage, verdicts):
    run, calls, _ = stage
    md, _ = run(sample=True, verdicts=verdicts)
    lines = md.splitlines()
    verdict_lines = [(k, _outcome_after_verdict(ln)) for k, ln in enumerate(lines) if _outcome_after_verdict(ln)]
    assert len(verdict_lines) >= 2, "a verdict for each threshold"
    for t, v in verdicts.items():
        rows = [_row_line(lines, s, x) for s, x in zip(START_DATES, SIG[v])]
        assert None not in rows, f"the 5 start-date rows of the {t}x run ({v}) must be in the report"
        first_row = min(rows)
        before = [(k, o) for k, o in verdict_lines if k < first_row]
        assert before, f"the {t}x verdict must come before its rows"
        k, outcome = before[-1]
        assert outcome == v, f"the verdict just above the {t}x rows must be {v}, got {outcome}"
        heads = [h for h in range(k + 1) if re.match(r"^#{1,6}\s", lines[h])]
        context = "\n".join(lines[(heads[-1] if heads else k):k + 1])
        assert MENTION[t].search(context), f"the {t}x verdict line or its heading must name the threshold"
        assert any(f"{x * 100:.1f}" in md for x in PLAIN)


def test_missing_input_gives_plain_message(stage):
    run, calls, out = stage
    assert not (out / "crowd_attention.csv").exists()
    md, printed = run()          # must not raise
    text = (md + "\n" + printed).lower()
    assert "first" in text
    assert "crowd_attention" in text or "loader" in text
    assert "traceback" not in text and "error:" not in text and "errno" not in text
    assert calls == [], "nothing to test without the page-views table"


def test_header_only_input_does_not_crash(stage):
    run, _, _ = stage
    md, printed = run(HEADER, verdicts={})
    assert "traceback" not in (md + printed).lower()


# ---- the real with-and-without test on synthetic prices, with the saved sample -------------------------------

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("attention_signal")
    shutil.copy(SAMPLE, out / "crowd_attention.csv")
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    mp.setattr(asig, "OUT_DIR", out)
    mp.setattr(asig, "INPUT", out / "crowd_attention.csv")
    mp.setattr(st, "OUT_DIR", out)
    mp.setattr(ca, "RESULTS", out)
    results = []
    real = st.compare

    def spy(*a, **kw):
        r = real(*a, **kw)
        results.append(r)
        return r

    mp.setattr(st, "compare", spy)
    if hasattr(asig, "compare"):
        mp.setattr(asig, "compare", spy)
    try:
        code = asig.main(["--source", "synthetic", "--years", "0.25"])
    finally:
        mp.undo()
    assert code in (0, None)
    return out, results


def test_synthetic_run_writes_a_verdict_per_threshold_backed_by_five_rows(real_run):
    out, results = real_run
    assert len(results) == 2, "one with-and-without test per threshold"
    md = (out / "attention_signal.md").read_text()
    lines = md.splitlines()
    outcomes = [_outcome_after_verdict(ln) for ln in lines if _outcome_after_verdict(ln)]
    assert len(outcomes) >= 2
    for r in results:
        assert len(r["rows"]) == 5
        assert r["verdict"] in OUTCOMES
        assert r["verdict"] in outcomes
        for row in r["rows"]:
            assert any(re.match(rf"\|\s*{re.escape(str(row['start']))}\b", ln) for ln in lines), row["start"]
    for s in {str(row["start"]) for r in results for row in r["rows"]}:
        n = sum(1 for ln in lines if re.match(rf"\|\s*{re.escape(s)}\b", ln))
        assert n >= 2, f"start date {s} needs a row under each threshold"
    assert _sentences(_paragraphs(md)[0]) == 2
    for ticker, (c2, c3) in EXPECTED_COUNTS.items():
        assert _count_line(md, ticker, c2, c3) is not None, ticker
