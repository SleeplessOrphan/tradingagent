"""Task 95: does the Wikipedia page-view rule still help at the spike levels next to 2x?

Expected module: research/attention_neighbours.py (run as `python -m research.attention_neighbours`) with
  OUT_DIR   Path of the results folder (research/results). main() writes OUT_DIR / "attention_neighbours.md" and
            reads the earlier results OUT_DIR / "attention_signal_2x.json" and OUT_DIR / "attention_signal_3x.json".
  INPUT     Path of the page-views table (research/results/crowd_attention.csv). Tests point both at a temp folder.
  AttentionPause and spike_days are IMPORTED from research.attention_signal (the same objects, not copies).
  main(argv=None)  argv: --source (default "auto"), --years. Calls research.signal_test.compare (looked up as
            signal_test.compare at call time) once for 1.5x and once for 2.5x, each with a zero-argument callable that
            builds a FRESH AttentionPause(table, threshold) and a different name per level (never the earlier
            attention_signal_2x / attention_signal_3x names, so the earlier files are not overwritten).
            Report (tests read it with the stand-in compare):
              * first block of text after the title: a two-sentence beginner summary that says "steady" or "fragile"
                (exactly one of the two words): "steady" if at least 2 of the 3 levels 1.5x, 2x, 2.5x have the
                verdict "keep", otherwise "fragile". 3x does not count. A missing 2x file does not count as keep.
              * a side-by-side table with exactly one row per level, rows starting "| 1.5x", "| 2x", "| 2.5x",
                "| 3x" (in that order), each giving: the verdict (keep / drop / needs more data), the start dates won
                as "N of 5", the average change in return in percentage points (signal minus plain, over the 5 start
                dates, one decimal, minus sign when negative), the trades changed (sum of trades_changed over the
                5 rows) and the spike days since January 2024 (all tickers, each ticker-day once, spike >= level,
                counted from the page-views table for all four levels).
                The 2x and 3x rows say "from the earlier run" (and the 1.5x / 2.5x rows do not); if the earlier
                file is missing the row says "not saved yet" and has no verdict, and nothing crashes.
              * for 1.5x and 2.5x, the 5 start-date rows (table rows starting "| <start date>") with the returns
                without and with the rule as percentages with one decimal.
            A missing INPUT file -> plain message saying the loader (research.crowd_attention) must run first (in the
            report or printed), exit code 0, no with-and-without test.
The saved sample is tests/fixtures/issue_95/crowd_attention.csv (made-up numbers). Spike days since January 2024,
all tickers: 15 at 1.5x, 13 at 2x, 8 at 2.5x, 6 at 3x.
"""
from __future__ import annotations

import itertools
import json
import re
import shutil
from pathlib import Path

import pytest

from research import attention_signal as asig
from research import attention_neighbours as an     # expected module: research/attention_neighbours.py
from research import crowd_attention as ca
from research import signal_test as st
from research.multi_start import START_DATES

SAMPLE = Path(__file__).parent / "fixtures" / "issue_95" / "crowd_attention.csv"
OUTCOMES = ("keep", "drop", "needs more data")
LEVELS = ("1.5x", "2x", "2.5x", "3x")
BASE = 0.10

# per level: signal minus plain for each of the 5 start dates, trades changed, spike days in the sample
DIFFS = {1.5: [0.02, 0.03, -0.01, 0.04, 0.02],        # average +2.0 points, wins 4
         2.0: [0.01, 0.02, 0.015, 0.015, 0.02],       # average +1.6, wins 5
         2.5: [-0.01, -0.02, 0.01, -0.03, 0.0],       # average -1.0, wins 1 (a tie is not a win)
         3.0: [-0.04, -0.03, -0.05, 0.01, -0.02]}     # average -2.6, wins 1
CHANGED = {1.5: [4, 5, 6, 7, 8], 2.0: [3, 5, 3, 6, 3], 2.5: [1, 2, 3, 2, 2], 3.0: [2, 2, 2, 2, 1]}
SPIKES = {1.5: 15, 2.0: 13, 2.5: 8, 3.0: 6}
PP = {1.5: 2.0, 2.0: 1.6, 2.5: -1.0, 3.0: -2.6}
WINS = {1.5: 4, 2.0: 5, 2.5: 1, 3.0: 1}
TOTAL_CHANGED = {k: sum(v) for k, v in CHANGED.items()}
LABEL = {1.5: "1.5x", 2.0: "2x", 2.5: "2.5x", 3.0: "3x"}


def _rows(level):
    return [{"start": s, "plain_return": BASE, "signal_return": BASE + DIFFS[level][i], "spy_return": 0.05,
             "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 36,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": CHANGED[level][i]}
            for i, s in enumerate(START_DATES)]


def _result(level, verdict):
    return {"name": f"made_up_{LABEL[level]}", "verdict": verdict, "reason": f"Made-up reason ({verdict}).",
            "rows": _rows(level)}


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    """Point every path at a temp folder and replace signal_test.compare with a stand-in with fixed numbers."""
    assert hasattr(an, "INPUT"), "research/attention_neighbours.py must name its input file INPUT"
    assert hasattr(an, "OUT_DIR"), "research/attention_neighbours.py must name its results folder OUT_DIR"
    out = tmp_path / "results"
    out.mkdir()
    for mod in (an, asig, st):
        monkeypatch.setattr(mod, "OUT_DIR", out)
    for mod in (an, asig):
        monkeypatch.setattr(mod, "INPUT", out / "crowd_attention.csv")
    monkeypatch.setattr(ca, "RESULTS", out)
    calls = []
    plan = {}

    def fake(make_overlay, name, *a, **kw):
        source = kw.get("source", a[0] if a else "auto")
        years = kw.get("years", a[1] if len(a) > 1 else None)
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        o1, o2 = make_overlay(), make_overlay()
        level = getattr(o1, "threshold", None)
        calls.append({"o1": o1, "o2": o2, "name": name, "source": source, "years": years, "level": level})
        verdict = plan.get(level, "keep")
        res = _result(level, verdict)
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text(f"# Signal test: {name}\n\nA generic report.\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(an, "compare"):
        monkeypatch.setattr(an, "compare", fake)
    if hasattr(an, "signal_test"):
        monkeypatch.setattr(an.signal_test, "compare", fake)

    def run(verdicts=None, earlier=None, sample=True, argv=("--source", "synthetic", "--years", "0.5")):
        """verdicts: {1.5: .., 2.5: ..} from this run; earlier: {2.0: verdict, 3.0: verdict} saved files (or absent)."""
        plan.clear()
        plan.update(verdicts or {})
        for level, verdict in (earlier or {}).items():
            (out / f"attention_signal_{LABEL[level]}.json").write_text(json.dumps(_result(level, verdict)))
        if sample:
            shutil.copy(SAMPLE, out / "crowd_attention.csv")
        code = an.main(list(argv))
        assert code in (0, None)
        report = out / "attention_neighbours.md"
        md = report.read_text() if report.exists() else ""
        return md, capsys.readouterr().out

    return run, calls, out


# ---- helpers to read the report ---------------------------------------------------------------------------

def _paragraphs(md):
    found = []
    for block in re.split(r"\n\s*\n", md.strip()):
        text = "\n".join(ln for ln in block.splitlines() if not re.match(r"^#{1,6}\s", ln)).strip()
        if text:
            found.append(text)
    return found


def _sentences(text):
    return len(re.findall(r"[.!?](?:\s|$)", text.strip()))


def _summary(md):
    return _paragraphs(md)[0]


def _level_row(md, label):
    rows = [ln for ln in md.splitlines() if re.match(rf"\|\s*{re.escape(label)}\s*\|", ln)]
    assert len(rows) == 1, f"expected exactly one table row for {label}, found {rows}"
    return rows[0]


def _outcome(row):
    low = row.lower()
    hits = [o for o in OUTCOMES if re.search(rf"\b{o}\b", low)]
    return hits


def _has_number(row, text):
    return re.search(rf"(?<![\d.]){re.escape(text)}(?![\d]|\.\d)", row) is not None


def _has_pp(row, value):
    body = row.split("|", 2)[2]            # leave the level label out
    txt = f"{abs(value):.1f}"
    if value < 0:
        return re.search(rf"[-−–]\s?{re.escape(txt)}(?![\d])", body) is not None
    return re.search(rf"(?<![\d.\-−–]){re.escape(txt)}(?![\d])", body) is not None


def _start_row(md, start, value):
    v = re.escape(f"{value * 100:.1f}")
    return [ln for ln in md.splitlines()
            if re.match(rf"\|\s*{re.escape(str(start))}\b", ln) and re.search(rf"(?<![\d.]){v}(?![\d])", ln)]


FULL = {1.5: "keep", 2.0: "keep", 2.5: "drop", 3.0: "drop"}


# ---- the module is built from the earlier study, not copied -------------------------------------------------

def test_reuses_the_overlay_and_helper_from_attention_signal():
    assert getattr(an, "AttentionPause", None) is asig.AttentionPause
    assert getattr(an, "spike_days", None) is asig.spike_days


def test_module_defines_no_overlay_of_its_own():
    from agent.overlays import Overlay
    own = [c for c in vars(an).values()
           if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == an.__name__]
    assert own == []


# ---- the with-and-without test is run for 1.5x and 2.5x only -----------------------------------------------

def test_compare_called_for_the_two_new_levels_only(stage):
    run, calls, _ = stage
    run(verdicts={1.5: "keep", 2.5: "drop"}, earlier=FULL)
    assert sorted(c["level"] for c in calls) == [1.5, 2.5]


def test_overlays_are_attention_pause_with_three_day_pause(stage):
    run, calls, _ = stage
    run(earlier=FULL)
    for c in calls:
        assert isinstance(c["o1"], asig.AttentionPause)
        assert c["o1"] is not c["o2"], "each call of the factory must build a fresh overlay"
        assert asig.PAUSE_DAYS == 3


def test_threshold_really_applies_to_the_sample(stage):
    """AAPL (2.4 spike) and SPY (1.9 spike) reach 1.5x but not 2.5x."""
    run, calls, _ = stage
    run(earlier=FULL)
    by_level = {c["level"]: c["o1"] for c in calls}
    low = by_level[1.5]
    high = by_level[2.5]
    assert "AAPL" in low.by_ticker and "AAPL" not in high.by_ticker
    assert "SPY" in low.by_ticker and "SPY" not in high.by_ticker


def test_names_differ_and_do_not_clobber_earlier_files(stage):
    run, calls, out = stage
    run(earlier=FULL)
    names = [c["name"] for c in calls]
    assert len(set(names)) == 2
    assert not set(names) & {"attention_signal_2x", "attention_signal_3x", "attention_signal"}


def test_earlier_files_are_left_untouched(stage):
    run, calls, out = stage
    run(earlier=FULL)
    for level in (2.0, 3.0):
        saved = json.loads((out / f"attention_signal_{LABEL[level]}.json").read_text())
        assert saved == _result(level, FULL[level])


def test_source_and_years_are_passed_on(stage):
    run, calls, _ = stage
    run(earlier=FULL, argv=("--source", "synthetic", "--years", "0.5"))
    assert calls and all(c["source"] == "synthetic" and c["years"] == 0.5 for c in calls)


def test_source_defaults_to_auto(stage):
    run, calls, _ = stage
    run(earlier=FULL, argv=())
    assert calls and all(c["source"] == "auto" and c["years"] is None for c in calls)


# ---- the side-by-side table ---------------------------------------------------------------------------------

def test_one_row_per_level_in_order(stage):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "drop"}, earlier=FULL)
    lines = md.splitlines()
    idx = [lines.index(_level_row(md, lb)) for lb in LEVELS]
    assert idx == sorted(idx)


@pytest.mark.parametrize("v15,v25", list(itertools.product(OUTCOMES, OUTCOMES)))
def test_new_rows_carry_the_verdict_of_this_run(stage, v15, v25):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: v15, 2.5: v25}, earlier=FULL)
    assert _outcome(_level_row(md, "1.5x")) == [v15]
    assert _outcome(_level_row(md, "2.5x")) == [v25]


def test_earlier_rows_carry_the_saved_verdict_and_are_marked(stage):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "keep"}, earlier={2.0: "needs more data", 3.0: "drop"})
    two, three = _level_row(md, "2x"), _level_row(md, "3x")
    assert _outcome(two) == ["needs more data"] and _outcome(three) == ["drop"]
    assert "from the earlier run" in two and "from the earlier run" in three
    assert "from the earlier run" not in _level_row(md, "1.5x")
    assert "from the earlier run" not in _level_row(md, "2.5x")
    assert "not saved yet" not in two and "not saved yet" not in three


@pytest.mark.parametrize("level", [1.5, 2.0, 2.5, 3.0])
def test_row_numbers(stage, level):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "keep"}, earlier=FULL)
    row = _level_row(md, LABEL[level])
    assert re.search(rf"\b{WINS[level]}\s*(?:of|/)\s*5\b", row), row
    assert _has_pp(row, PP[level]), row
    body = row.split("|", 2)[2]
    assert _has_number(body, str(TOTAL_CHANGED[level])), row
    assert _has_number(body, str(SPIKES[level])), row


def test_missing_earlier_files_say_not_saved_yet(stage):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "drop"}, earlier={})
    for lb in ("2x", "3x"):
        row = _level_row(md, lb)
        assert "not saved yet" in row
        assert _outcome(row) == []
    assert "not saved yet" not in _level_row(md, "1.5x")
    assert "not saved yet" not in _level_row(md, "2.5x")


def test_only_one_earlier_file_missing(stage):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "keep"}, earlier={2.0: "keep"})
    assert "not saved yet" in _level_row(md, "3x")
    assert "not saved yet" not in _level_row(md, "2x")
    assert _outcome(_level_row(md, "2x")) == ["keep"]


def test_spike_days_still_listed_for_a_missing_level(stage):
    run, _, _ = stage
    md, _out = run(earlier={})
    assert _has_number(_level_row(md, "2x").split("|", 2)[2], "13")


def test_unreadable_earlier_file_does_not_crash(stage):
    run, _, out = stage
    (out / "attention_signal_2x.json").write_text("{ not json")
    md, _out = run(earlier={3.0: "drop"})
    assert "not saved yet" in _level_row(md, "2x")
    assert _outcome(_level_row(md, "3x")) == ["drop"]


# ---- the 5 start-date rows for each new level -----------------------------------------------------------------

@pytest.mark.parametrize("level", [1.5, 2.5])
def test_five_start_date_rows_for_new_levels(stage, level):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "keep"}, earlier=FULL)
    for i, s in enumerate(START_DATES):
        with_rule = BASE + DIFFS[level][i]
        found = _start_row(md, s, with_rule)
        assert found, f"no start-date row for {s} showing the with-rule return {with_rule * 100:.1f}% at {level}"
        assert all(re.search(rf"(?<![\d.]){BASE * 100:.1f}(?![\d])", ln) for ln in found)


def test_start_rows_count_is_five_per_new_level(stage):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "keep"}, earlier=FULL)
    rows = [ln for ln in md.splitlines() if re.match(r"\|\s*20\d\d-\d\d-\d\d\b", ln)]
    assert len(rows) == 10


# ---- the beginner summary: steady or fragile -----------------------------------------------------------------

def _expected(v15, v2, v25):
    return "steady" if sum(v == "keep" for v in (v15, v2, v25)) >= 2 else "fragile"


@pytest.mark.parametrize("v15,v2,v25", list(itertools.product(OUTCOMES, OUTCOMES, OUTCOMES)))
def test_steady_or_fragile_follows_two_of_three(stage, v15, v2, v25):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: v15, 2.5: v25}, earlier={2.0: v2, 3.0: "drop"})
    text = _summary(md).lower()
    want = _expected(v15, v2, v25)
    other = "fragile" if want == "steady" else "steady"
    assert re.search(rf"\b{want}\b", text), (want, text)
    assert not re.search(rf"\b{other}\b", text), (want, text)


@pytest.mark.parametrize("v3", OUTCOMES)
def test_three_times_does_not_count(stage, v3):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "drop"}, earlier={2.0: "drop", 3.0: v3})
    assert re.search(r"\bfragile\b", _summary(md).lower())
    md2, _ = run(verdicts={1.5: "keep", 2.5: "drop"}, earlier={2.0: "keep", 3.0: v3})
    assert re.search(r"\bsteady\b", _summary(md2).lower())


def test_missing_two_x_file_is_not_a_keep(stage):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "drop"}, earlier={})
    assert re.search(r"\bfragile\b", _summary(md).lower())


def test_missing_two_x_file_but_both_new_levels_keep_is_steady(stage):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "keep"}, earlier={})
    assert re.search(r"\bsteady\b", _summary(md).lower())


def test_summary_is_two_sentences_and_first(stage):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "drop"}, earlier=FULL)
    paras = _paragraphs(md)
    assert _sentences(paras[0]) == 2, paras[0]
    # nothing but headings before it, and it is not the table
    first = md.strip().splitlines()
    body_before = md[:md.index(paras[0].splitlines()[0])]
    assert all(re.match(r"^\s*(#{1,6}\s.*)?$", ln) for ln in body_before.splitlines())
    assert not paras[0].lstrip().startswith("|")
    assert first


def test_summary_is_plain_english(stage):
    run, _, _ = stage
    md, _out = run(verdicts={1.5: "keep", 2.5: "drop"}, earlier=FULL)
    text = _summary(md)
    for jargon in ("overlay", "walk-forward", "p-value", "Sharpe"):
        assert jargon.lower() not in text.lower()


def test_report_is_rewritten_not_appended(stage):
    run, _, out = stage
    run(verdicts={1.5: "keep", 2.5: "keep"}, earlier=FULL)
    md, _o = run(verdicts={1.5: "drop", 2.5: "drop"}, earlier=FULL)
    assert md.count("| 1.5x") == 1


# ---- missing or empty page-views file ----------------------------------------------------------------------------

def test_missing_page_views_gives_plain_message(stage):
    run, calls, out = stage
    md, printed = run(sample=False)
    text = (md + printed).lower()
    assert "loader" in text and "crowd_attention" in text
    assert "traceback" not in text
    assert calls == []


def test_empty_page_views_table_does_not_crash(stage):
    run, calls, out = stage
    (out / "crowd_attention.csv").write_text("ticker,day,views,spike,available\n")
    md, printed = run(sample=False)
    assert calls == []
    assert "traceback" not in (md + printed).lower()


def test_missing_page_views_even_with_earlier_files(stage):
    run, calls, out = stage
    md, printed = run(sample=False, earlier=FULL)
    assert calls == []
    assert "loader" in (md + printed).lower()
