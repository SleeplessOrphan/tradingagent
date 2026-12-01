"""Task 127: do spikes in put buying give the champion an edge?

Expected module: research/put_call_signal.py (run as `python -m research.put_call_signal`) with
  OUT_DIR   Path of the results folder; main() writes OUT_DIR / "put_call_signal.md". Tests point it at a temp folder.
  INPUT     Path of the put/call table it reads (research/results/put_call.csv, written by research/put_call.py).
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Its constructor takes
            (table, skip): the put/call table (columns as research.put_call.COLUMNS; dates may be strings as read
            from the csv, or real dates as the loader returns them) and `skip`, the kind of NEW trade to skip:
            "call" (variant 1, "follow the fear") or "put" (variant 2, "bet against the fear").
            A day is a spike day if its `spike` is >= 1.5 (1.5 itself counts, 1.49 does not, blank never).
            adjust(i, day, fc): `day` is the morning the new trade would open. A row only counts once it is public,
            i.e. through put_call.known_by(table, day) (public_date <= day); the trade_date is never used.
            READING ASSUMED: "2 trading days from the public date" = the public date itself and the next trading
            day are skipped (Mon-Fri, weekends do not count); the 2nd trading day after that passes again.
            A call is a forecast with p_up >= 0.5 (Forecast.direction == "up"), a put has p_up < 0.5.
            Skipped means adjust returns None; otherwise it returns the forecast unchanged. only_extra is False,
            extra() is empty, nothing is closed early. adjust must not depend on which days were asked before.
  main(argv=None)  argv: --source (default "auto"), --years. It never runs the loader. It calls
            research.signal_test.compare (looked up as signal_test.compare at call time) once per variant, with a
            zero-argument callable building a fresh overlay, with a different name per variant. Then writes
            OUT_DIR/put_call_signal.md: only a title, then a two-sentence beginner summary naming the best variant
            ("follow the fear" / "bet against the fear") and its verdict; one everyday sentence each for the
            put/call ratio and a spike; how many spike days since January 2024 (a number in a line that says so);
            then per variant a heading naming it, its rule, a line with "verdict" followed by keep / drop /
            needs more data, and its 5 start-date rows ("| <start date>").
            Missing or empty input: the report says the loader has no data yet, verdict "needs more data",
            two-sentence summary first, no crash, compare is not called.
The tests build their put/call tables themselves (made-up numbers) in temporary folders; no saved sample is used.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from agent.model import Forecast
from agent.overlays import Overlay
from research import put_call as pc
from research import put_call_signal as ps     # expected module: research/put_call_signal.py
from research import signal_test as st
from research.multi_start import START_DATES

OUTCOMES = ("keep", "drop", "needs more data")
PUT, CALL = 0.2, 0.8


def _cls():
    found = [c for c in vars(ps).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == ps.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/put_call_signal.py, found {found}"
    return found[0]


def _table(spikes: dict, extra_days: int = 0) -> pd.DataFrame:
    """One row per weekday (Dec 2023 - Mar 2024, no holiday handling beyond the loader's own public dates)
    with the given trade_date -> spike values; everything else is a calm 1.0. public_date from the loader's rule."""
    days = pd.bdate_range("2023-12-18", "2024-03-28")
    t = pd.DataFrame({"trade_date": days, "total_pc": 0.9, "equity_pc": 0.6,
                      "put_volume": 1000.0, "call_volume": 1200.0})
    t["spike"] = [spikes.get(f"{d:%Y-%m-%d}", 1.0) for d in days]
    t["public_date"] = pc._next_trading_day(t["trade_date"])
    return t[pc.COLUMNS]


def _ask(o, day, p_up, symbol="SPY"):
    d = pd.Timestamp(day)
    i = len(pd.bdate_range("2023-01-02", d)) - 1
    fc = Forecast(symbol, d - pd.offsets.BDay(1), p_up)
    return fc, o.adjust(i, d, fc)


def _skipped(o, day, p_up, symbol="SPY"):
    return _ask(o, day, p_up, symbol)[1] is None


def _passed(o, day, p_up, symbol="SPY"):
    fc, out = _ask(o, day, p_up, symbol)
    return out is not None and out.symbol == fc.symbol and out.p_up == fc.p_up and pd.Timestamp(out.date) == fc.date


def _make(spikes, skip):
    return _cls()(_table(spikes), skip)


# ---- the overlay --------------------------------------------------------------------------------------------

def test_one_overlay_that_only_filters_new_trades():
    o = _make({"2024-02-02": 2.0}, "call")
    assert isinstance(o, Overlay)
    assert o.only_extra is False
    day = pd.Timestamp("2024-02-05")
    assert list(o.extra(0, day, [Forecast("SPY", day, PUT)])) == []
    if hasattr(o, "should_exit"):
        assert not o.should_exit(object(), 0, day)


def test_spike_is_not_used_before_its_public_date():
    # Spike on Wed 2024-02-07 (trade date); public Thu 2024-02-08.
    for skip, p in (("call", CALL), ("put", PUT)):
        o = _make({"2024-02-07": 2.0}, skip)
        assert _passed(o, "2024-02-06", p)
        assert _passed(o, "2024-02-07", p), "the spike's own trade date: its figures are not public yet"
        assert _skipped(o, "2024-02-08", p), "public date"


def test_friday_spike_is_public_on_monday_and_not_before():
    o = _make({"2024-02-02": 2.0}, "call")            # Friday -> public Monday 2024-02-05
    assert _passed(o, "2024-02-02", CALL)
    assert _passed(o, "2024-02-01", CALL)
    assert _skipped(o, "2024-02-05", CALL)
    assert _skipped(o, "2024-02-06", CALL)
    assert _passed(o, "2024-02-07", CALL)


def test_public_date_comes_from_the_table_through_known_by():
    # A made-up row whose public date is later than the usual next trading day: only the table's own date counts.
    t = _table({"2024-02-07": 2.0})
    t.loc[t["trade_date"] == pd.Timestamp("2024-02-07"), "public_date"] = pd.Timestamp("2024-02-12")
    o = _cls()(t, "call")
    for day in ("2024-02-08", "2024-02-09"):
        assert _passed(o, day, CALL), day
    assert _skipped(o, "2024-02-12", CALL)
    assert _skipped(o, "2024-02-13", CALL)
    assert _passed(o, "2024-02-14", CALL)


def test_variant_1_skips_calls_not_puts_for_two_trading_days_then_lets_calls_through():
    o = _make({"2024-02-07": 2.0}, "call")             # public Thu 2024-02-08
    for sym in ("SPY", "NVDA", "AAPL"):
        assert _skipped(o, "2024-02-08", CALL, sym)    # public date
        assert _skipped(o, "2024-02-09", CALL, sym)    # next trading day
        assert _passed(o, "2024-02-08", PUT, sym)      # a put goes through
        assert _passed(o, "2024-02-09", PUT, sym)
        assert _passed(o, "2024-02-12", CALL, sym)     # 2 days later: free again
    assert _passed(o, "2024-03-01", CALL)


def test_variant_2_skips_puts_not_calls_for_two_trading_days():
    o = _make({"2024-02-07": 2.0}, "put")
    for day in ("2024-02-08", "2024-02-09"):
        assert _skipped(o, day, PUT), day
        assert _passed(o, day, CALL), day
    assert _passed(o, "2024-02-12", PUT)
    assert _passed(o, "2024-02-07", PUT)


def test_two_trading_days_run_over_the_weekend_and_a_holiday():
    o = _make({"2024-02-08": 2.0}, "call")             # public Friday 2024-02-09
    assert _skipped(o, "2024-02-09", CALL)
    assert _skipped(o, "2024-02-12", CALL)             # Monday
    assert _passed(o, "2024-02-13", CALL)
    # Friday 2024-01-12 spike -> public Tue 2024-01-16 (Monday 15th is a market holiday); skip Tue and Wed
    o = _make({"2024-01-12": 2.0}, "call")
    assert _passed(o, "2024-01-15", CALL)
    assert _skipped(o, "2024-01-16", CALL)
    assert _skipped(o, "2024-01-17", CALL)
    assert _passed(o, "2024-01-18", CALL)


def test_threshold_is_1_5_inclusive_and_blank_never_trips():
    o = _make({"2024-02-02": 1.5}, "call")
    assert _skipped(o, "2024-02-05", CALL)
    o = _make({"2024-02-02": 1.49}, "call")
    assert _passed(o, "2024-02-05", CALL)
    t = _table({"2024-02-02": 2.0})
    t.loc[t["trade_date"] == pd.Timestamp("2024-02-02"), "spike"] = float("nan")
    assert _passed(_cls()(t, "call"), "2024-02-05", CALL)


def test_a_new_spike_extends_the_pause_and_duplicate_rows_change_nothing():
    t = _table({"2024-02-07": 2.0, "2024-02-08": 2.5})  # public Thu 8th and Fri 9th
    t = pd.concat([t, t[t["trade_date"] == pd.Timestamp("2024-02-08")]], ignore_index=True)
    o = _cls()(t, "call")
    for day in ("2024-02-08", "2024-02-09", "2024-02-12"):
        assert _skipped(o, day, CALL), day
    assert _passed(o, "2024-02-13", CALL)


def test_empty_table_and_no_spikes_change_nothing():
    for t in (pd.DataFrame(columns=pc.COLUMNS), _table({})):
        for skip, p in (("call", CALL), ("put", PUT)):
            o = _cls()(t, skip)
            assert _passed(o, "2024-02-08", p)


def test_answer_does_not_depend_on_order_of_questions_and_table_is_untouched():
    t = _table({"2024-02-07": 2.0})
    before = t.copy()
    o = _cls()(t, "call")
    assert _skipped(o, "2024-02-09", CALL)
    assert _passed(o, "2024-02-07", CALL)
    assert _skipped(o, "2024-02-08", CALL)
    assert _passed(o, "2024-02-12", CALL)
    assert _passed(o, "2024-02-06", CALL)
    pd.testing.assert_frame_equal(t, before)


def test_works_on_a_table_read_back_from_csv(tmp_path):
    f = tmp_path / "put_call.csv"
    _table({"2024-02-07": 2.0}).to_csv(f, index=False, date_format="%Y-%m-%d")
    o = _cls()(pd.read_csv(f), "call")
    assert _passed(o, "2024-02-07", CALL)
    assert _skipped(o, "2024-02-08", CALL)
    assert _passed(o, "2024-02-12", CALL)


def test_uses_the_loaders_known_by_and_not_a_copy():
    src = Path(ps.__file__).read_text()
    assert "known_by" in src and "put_call" in src
    assert "def known_by" not in src and "def _next_trading_day" not in src


# ---- main() with a stand-in for the with-and-without test ---------------------------------------------------

PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
SIG = {"keep": [0.123, 0.134, 0.145, 0.156, 0.167], "drop": [0.071, 0.072, 0.073, 0.074, 0.076]}

# Spikes since January 2024 (trade dates): 8 of them. 2023-12-28 is before 2024; 1.49 is under the threshold.
SPIKES = {"2023-12-28": 2.4, "2024-01-05": 1.5, "2024-01-12": 1.49, "2024-01-18": 1.8, "2024-02-02": 2.0,
          "2024-02-16": 3.1, "2024-03-01": 1.6, "2024-03-12": 1.7, "2024-03-21": 2.2, "2024-03-26": 1.5}
N_SPIKES = 8   # 01-05, 01-18, 02-02, 02-16, 03-01, 03-12, 03-21, 03-26


def _rows(verdict):
    return [{"start": s, "plain_return": PLAIN[i], "signal_return": SIG[verdict][i], "spy_return": 0.05,
             "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 36,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": 4}
            for i, s in enumerate(START_DATES)]


def _variant_of(o):
    try:
        if _skipped(o, "2024-02-05", CALL) and _passed(o, "2024-02-05", PUT):
            return "follow"
        if _skipped(o, "2024-02-05", PUT) and _passed(o, "2024-02-05", CALL):
            return "against"
    except Exception:
        pass
    return None


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(ps, "OUT_DIR", out)
    monkeypatch.setattr(ps, "INPUT", out / "put_call.csv")
    monkeypatch.setattr(st, "OUT_DIR", out)
    calls, plan = [], {}

    def fake(make_overlay, name, *a, **kw):
        o1, o2 = make_overlay(), make_overlay()
        v = _variant_of(o1)
        calls.append({"overlay": o1, "overlay2": o2, "name": name, "variant": v,
                      "source": kw.get("source", a[0] if a else "auto")})
        verdict = plan.get(v, "keep")
        res = {"name": name, "verdict": verdict, "reason": f"Made-up reason ({verdict}).", "rows": _rows(verdict)}
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text(f"# Signal test: {name}\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(ps, "compare"):
        monkeypatch.setattr(ps, "compare", fake)

    def run(table=None, raw=None, verdicts=None):
        plan.clear()
        plan.update(verdicts or {"follow": "drop", "against": "keep"})
        if table is not None:
            table.to_csv(out / "put_call.csv", index=False, date_format="%Y-%m-%d")
        elif raw is not None:
            (out / "put_call.csv").write_text(raw)
        code = ps.main(["--source", "synthetic", "--years", "0.5"])
        assert code in (0, None)
        report = out / "put_call_signal.md"
        md = report.read_text() if report.exists() else ""
        return md, capsys.readouterr().out

    return run, calls, out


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


NAMES = {"follow": re.compile(r"follow the fear", re.I), "against": re.compile(r"against the fear", re.I)}


def test_runs_each_variant_with_fresh_overlays_from_the_input(stage):
    run, calls, _ = stage
    run(_table(SPIKES))
    assert sorted(c["variant"] or "?" for c in calls) == ["against", "follow"]
    assert len({c["name"] for c in calls}) == 2
    for c in calls:
        assert c["source"] == "synthetic"
        assert isinstance(c["overlay"], _cls()) and c["overlay"] is not c["overlay2"]


@pytest.mark.parametrize("verdicts,best", [({"follow": "keep", "against": "drop"}, "follow"),
                                           ({"follow": "drop", "against": "keep"}, "against")])
def test_report_opens_with_two_sentence_summary_naming_best_variant(stage, verdicts, best):
    run, _, _ = stage
    md, _ = run(_table(SPIKES), verdicts=verdicts)
    paras = _paragraphs(md)
    first = paras[0]
    assert _sentences(first) == 2, first
    assert not first.lstrip().startswith("|")
    assert NAMES[best].search(first), first
    assert re.search(r"\bkeep\b", first, re.I), first
    assert md.strip().splitlines()[0].startswith("#")
    before = md[:md.index(first.splitlines()[0])]
    assert all(re.match(r"^#{1,6}\s", ln) for ln in before.splitlines() if ln.strip())


def test_report_explains_ratio_and_spike_and_counts_spike_days(stage):
    run, _, _ = stage
    md, _ = run(_table(SPIKES))
    low = md.lower()
    assert "put/call ratio" in low and "spike" in low
    assert "put" in low and "call" in low
    count_lines = [ln for ln in md.splitlines() if re.search(r"january 2024", ln, re.I) and re.search(r"spike", ln, re.I)]
    assert count_lines, "a line saying how many spike days were found since January 2024"
    assert any(re.search(rf"(?<![\d.]){N_SPIKES}(?![\d.])", ln) for ln in count_lines), count_lines


def test_spike_count_ignores_2023_and_below_threshold(stage):
    run, _, _ = stage
    md, _ = run(_table({"2023-12-28": 5.0, "2024-01-12": 1.49}))
    count_lines = [ln for ln in md.splitlines() if re.search(r"january 2024", ln, re.I) and re.search(r"spike", ln, re.I)]
    assert count_lines
    assert any(re.search(r"\b(0|no|zero)\b", ln, re.I) for ln in count_lines), count_lines


@pytest.mark.parametrize("verdicts", [{"follow": "drop", "against": "keep"}, {"follow": "keep", "against": "drop"}])
def test_each_variant_has_rule_verdict_and_five_start_date_rows(stage, verdicts):
    run, _, _ = stage
    md, _ = run(_table(SPIKES), verdicts=verdicts)
    lines = md.splitlines()
    verdict_lines = [(k, _outcome_after_verdict(ln)) for k, ln in enumerate(lines) if _outcome_after_verdict(ln)]
    assert len(verdict_lines) >= 2
    assert re.search(r"\b(2|two) trading days\b", md, re.I), "the rule must say 2 trading days"
    assert re.search(r"1\.5", md), "the threshold 1.5 must be stated"
    for variant, v in verdicts.items():
        rows = [_row_line(lines, s, x) for s, x in zip(START_DATES, SIG[v])]
        assert None not in rows, f"the 5 start-date rows of the {variant} variant ({v})"
        before = [(k, o) for k, o in verdict_lines if k < min(rows)]
        assert before
        k, outcome = before[-1]
        assert outcome == v
        heads = [h for h in range(k + 1) if re.match(r"^#{1,6}\s", lines[h])]
        context = "\n".join(lines[(heads[-1] if heads else k):k + 1])
        assert NAMES[variant].search(context), f"the {variant} verdict or its heading must name the variant"


def test_main_never_runs_the_loader(stage, monkeypatch):
    run, _, _ = stage
    monkeypatch.setattr(pc, "main", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loader must not run")))
    run(_table(SPIKES))


@pytest.mark.parametrize("how", ["missing", "empty_file", "header_only", "no_rows_after_clean"])
def test_no_data_is_said_plainly_and_does_not_crash(stage, how):
    run, calls, out = stage
    if how == "missing":
        md, printed = run()
    elif how == "empty_file":
        md, printed = run(raw="")
    elif how == "header_only":
        md, printed = run(raw=",".join(pc.COLUMNS) + "\n")
    else:
        md, printed = run(table=pd.DataFrame(columns=pc.COLUMNS))
    text = (md + "\n" + printed).lower()
    assert "loader" in text and re.search(r"no data|nothing|not .*yet|empty|missing", text), text
    assert "needs more data" in md.lower()
    assert "traceback" not in text and "errno" not in text
    assert not calls, "with no data there is nothing to test"
    first = _paragraphs(md)[0]
    assert _sentences(first) == 2, first


# ---- the real with-and-without test on synthetic prices ----------------------------------------------------

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("put_call_signal")
    _table(SPIKES).to_csv(out / "put_call.csv", index=False, date_format="%Y-%m-%d")
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    mp.setattr(ps, "OUT_DIR", out)
    mp.setattr(ps, "INPUT", out / "put_call.csv")
    mp.setattr(st, "OUT_DIR", out)
    results = []
    real = st.compare

    def spy(*a, **kw):
        r = real(*a, **kw)
        results.append(r)
        return r

    mp.setattr(st, "compare", spy)
    if hasattr(ps, "compare"):
        mp.setattr(ps, "compare", spy)
    try:
        code = ps.main(["--source", "synthetic", "--years", "0.25"])
    finally:
        mp.undo()
    assert code in (0, None)
    return out, results


def test_synthetic_run_writes_verdicts_backed_by_five_rows_each(real_run):
    out, results = real_run
    assert len(results) == 2
    md = (out / "put_call_signal.md").read_text()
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
