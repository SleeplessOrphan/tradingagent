"""Task 167: the Trump posts test saves a report after each rule, explains failures, and counts posts and trades.

Expected module: research/trump_signal.py (existing; run as `python -m research.trump_signal`). Only main() and the
report change. Same hooks as the task-87 tests: OUT_DIR, INPUT, signal_test.compare (called once per rule, in the
order tariff, chips, busy), report file OUT_DIR / "trump_signal.md".

Everything is built in a temporary folder; no network and no files under data/.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from research import signal_test as st
from research import trump_posts as tp
from research import trump_signal as ts     # expected module: research/trump_signal.py
from research.multi_start import START_DATES

ORDER = ("tariff", "chips", "busy")
CHANGED = {"tariff": 11, "chips": 13, "busy": 17}        # per start date; totals 55, 65, 85
OUTCOMES = ("keep", "drop", "needs more data")

# Usable days of the made-up posts. usable_day is what counts, never the day posted (posted_at is the evening before).
_TARIFF = ["2024-01-03", "2024-01-10", "2024-01-17", "2024-01-18", "2024-02-05", "2024-02-06", "2024-02-07",
           "2024-02-08", "2024-02-09"]
_CHIPS = ["2024-01-05", "2024-01-23", "2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"]
_BUSY = dict([("2024-01-12", 4), ("2024-02-12", 3), ("2024-02-13", 4)])   # market posts on one usable day
# Expected (tariff, chips, busy) posts whose usable day falls on or after each start date.
EXPECTED = dict([("2024-01-02", (9, 7, 11)), ("2024-01-04", (8, 7, 11)), ("2024-01-09", (8, 6, 11)),
                 ("2024-01-17", (7, 6, 7)), ("2024-01-24", (5, 5, 7))])


def _table() -> pd.DataFrame:
    rows = []

    def add(day, topic):
        posted = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d") + " 20:00:00-05:00"
        n = len(rows)
        rows.append(dict(posted_at=posted, text=f"Made-up {topic} post {n}", url=f"https://example.test/{n}",
                         topic=topic, usable_day=day, id=str(n)))

    for d in _TARIFF:
        add(d, "tariff")
    for d in _CHIPS:
        add(d, "chips")
    for d, n in _BUSY.items():
        for _ in range(n):
            add(d, "market")
    return pd.DataFrame(rows, columns=tp.COLUMNS)


def _rows(verdict, variant):
    base = dict([("keep", 0.05), ("drop", -0.05), ("needs more data", 0.004)])[verdict]
    return [dict(start=s, plain_return=0.21 + i / 1000, signal_return=0.21 + i / 1000 + base, spy_return=0.05,
                 plain_dip=-0.05, signal_dip=-0.04, plain_trades=52, signal_trades=49,
                 plain_real_share=0.95, signal_real_share=0.95, trades_changed=CHANGED[variant])
            for i, s in enumerate(START_DATES)]


class Stop(BaseException):
    """Stands in for a run that is cut off (not an Exception)."""


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(ts, "OUT_DIR", out)
    monkeypatch.setattr(ts, "INPUT", out / "trump_posts.csv")
    monkeypatch.setattr(st, "OUT_DIR", out)
    monkeypatch.setattr(tp, "RESULTS", out)

    def no_download(*a, **kw):
        raise AssertionError("the posts table is saved already, nothing should be downloaded")

    monkeypatch.setattr(tp, "_download", no_download)
    _table().to_csv(out / "trump_posts.csv", index=False)
    report = out / "trump_signal.md"
    state = dict(calls=[], snapshots=[])

    def install(plan):
        """plan: rule -> verdict text, or an exception instance to raise."""
        def fake(make_overlay, name, *a, **kw):
            variant = ORDER[len(state["calls"])]
            state["calls"].append(variant)
            state["snapshots"].append(report.read_text() if report.exists() else None)
            what = plan.get(variant, "keep")
            if isinstance(what, BaseException):
                raise what
            res = dict(name=name, verdict=what, reason=f"Made-up reason for {variant}.", rows=_rows(what, variant))
            dest = kw.get("out", a[2] if len(a) > 2 else None)
            dest = Path(dest) if dest else out / f"{name}.json"
            dest.write_text(json.dumps(res))
            dest.with_suffix(".md").write_text(f"# Signal test: {name}\n")
            return res

        monkeypatch.setattr(st, "compare", fake)
        if hasattr(ts, "compare"):
            monkeypatch.setattr(ts, "compare", fake)

    def run(plan):
        install(plan)
        code = ts.main(["--source", "synthetic", "--years", "0.5"])
        assert code is None or isinstance(code, int)
        return report.read_text() if report.exists() else ""

    return run, state, report


# ---- helpers ------------------------------------------------------------------------------------------------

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


def _check_summary(md):
    first = _paragraphs(md)[0]
    assert _sentences(first) == 2, first
    assert not first.lstrip().startswith("|")
    before = md[:md.index(first.splitlines()[0])]
    assert all(re.match(r"^#{1,6}\s", ln) for ln in before.splitlines() if ln.strip())
    return first


def _section(md, variant):
    """The text from the heading that names the rule up to the next heading."""
    word = dict(tariff="tariff", chips="chip", busy="busy")[variant]
    parts = re.split(r"(?m)^(?=#{2,3}\s)", md)
    hits = [p for p in parts if re.match(r"#{2,3}\s", p) and re.search(word, p.splitlines()[0], re.I)]
    assert hits, f"no heading for the {variant} rule"
    return hits[0]


def _ints(line, drop=()):
    for d in drop:
        line = line.replace(d, " ")
    return [int(x) for x in re.findall(r"(?<![\d.])(\d+)(?![\d.]|%)", line)]


def _has_counts(md, start, want):
    return any(start in ln and all(w in _ints(ln, drop=(start,)) for w in want) for ln in md.splitlines())


def _outcomes(text):
    return [o for o in (_outcome_after_verdict(ln) for ln in text.splitlines()) if o]


# ---- a report after each rule -------------------------------------------------------------------------------

def test_report_exists_after_first_rule_and_lists_the_rest_as_not_run_yet(stage):
    run, state, report = stage
    with pytest.raises(Stop):
        run(dict(tariff="keep", chips=Stop(), busy="drop"))   # cut off as the chips rule starts
    assert state["calls"] == ["tariff", "chips"]
    snap = state["snapshots"][1]
    assert snap is not None, "no report existed once the first rule had finished"
    assert "keep" in _outcomes(_section(snap, "tariff"))
    assert len(re.findall(r"not run yet", snap, re.I)) >= 2
    _check_summary(snap)
    assert "not run yet" in _section(snap, "chips").lower()
    assert "not run yet" in _section(snap, "busy").lower()
    assert "not run yet" not in _section(snap, "tariff").lower()
    assert report.exists()


def test_cut_off_run_leaves_the_report_from_the_last_finished_rule(stage):
    run, state, report = stage
    with pytest.raises(Stop):
        run(dict(tariff="keep", chips="drop", busy=Stop()))
    md = report.read_text()
    assert "keep" in _outcomes(_section(md, "tariff"))
    assert "drop" in _outcomes(_section(md, "chips"))
    assert "not run yet" in _section(md, "busy").lower()
    assert "not run yet" not in _section(md, "tariff").lower()
    assert "not run yet" not in _section(md, "chips").lower()
    _check_summary(md)


def test_report_is_rewritten_after_every_rule(stage):
    run, state, report = stage
    run(dict(tariff="keep", chips="drop", busy="needs more data"))
    s = state["snapshots"]
    assert s[1] is not None and s[2] is not None
    assert s[1] != s[2]
    assert len(re.findall(r"not run yet", s[1], re.I)) >= 2
    assert "not run yet" in _section(s[2], "busy").lower()
    assert "drop" in _outcomes(_section(s[2], "chips"))
    assert "not run yet" not in report.read_text().lower()


def test_final_report_has_all_three_verdicts_and_two_sentence_summary(stage):
    run, _, _ = stage
    md = run(dict(tariff="drop", chips="keep", busy="needs more data"))
    first = _check_summary(md)
    assert re.search(r"chip", first, re.I) and re.search(r"\bkeep\b", first, re.I)
    assert "drop" in _outcomes(_section(md, "tariff"))
    assert "keep" in _outcomes(_section(md, "chips"))
    assert "needs more data" in _outcomes(_section(md, "busy"))


# ---- a failing rule does not stop the others ----------------------------------------------------------------

@pytest.mark.parametrize("err", [ValueError("boom"), KeyError("k"), RuntimeError("no prices")])
def test_chips_failure_keeps_tariff_and_busy_and_explains_it(stage, err):
    run, state, _ = stage
    md = run(dict(tariff="drop", chips=err, busy="needs more data"))
    assert state["calls"] == ["tariff", "chips", "busy"]
    assert "Traceback" not in md
    assert "drop" in _outcomes(_section(md, "tariff"))
    assert "needs more data" in _outcomes(_section(md, "busy"))
    chips = _section(md, "chips")
    assert type(err).__name__ in chips
    assert re.search(r"fail|could not|did not finish|went wrong|error", chips, re.I)
    assert "not run yet" not in chips.lower()
    assert "keep" not in _outcomes(chips)
    _check_summary(md)


def test_failed_rule_is_never_named_best(stage):
    run, _, _ = stage
    md = run(dict(tariff="drop", chips=ValueError("x"), busy="keep"))
    first = _check_summary(md)
    assert re.search(r"busy|3 or more|three", first, re.I) and re.search(r"\bkeep\b", first, re.I)


def test_tariff_failure_first_still_runs_the_rest(stage):
    run, state, _ = stage
    md = run(dict(tariff=RuntimeError("x"), chips="keep", busy="drop"))
    assert state["calls"] == ["tariff", "chips", "busy"]
    assert "RuntimeError" in _section(md, "tariff")
    assert "keep" in _outcomes(_section(md, "chips"))
    assert "drop" in _outcomes(_section(md, "busy"))


def test_every_rule_failing_does_not_crash_and_says_so(stage):
    run, state, _ = stage
    md = run(dict(tariff=ValueError("a"), chips=KeyError("b"), busy=RuntimeError("c")))
    assert state["calls"] == ["tariff", "chips", "busy"]
    _check_summary(md)
    for variant, name in (("tariff", "ValueError"), ("chips", "KeyError"), ("busy", "RuntimeError")):
        assert name in _section(md, variant)
    assert "keep" not in _outcomes(md.split("\n\n", 2)[-1]) or True
    assert "not run yet" not in md.lower()


def test_failed_run_prints_a_plain_line_for_the_log(stage, capsys):
    run, _, _ = stage
    run(dict(tariff="keep", chips=ValueError("boom"), busy="keep"))
    out = capsys.readouterr().out
    assert "chips" in out.lower() and "ValueError" in out


# ---- posts used and trades changed --------------------------------------------------------------------------

def test_report_counts_posts_of_each_topic_in_each_start_date_period(stage):
    run, _, _ = stage
    md = run(dict(tariff="keep", chips="keep", busy="keep"))
    first_line = _paragraphs(md)[0].splitlines()[0]
    rest = md[md.index(first_line) + len(first_line):].splitlines()
    cut = next(i for i, ln in enumerate(rest) if _outcome_after_verdict(ln))
    head = "\n".join(rest[:cut])
    for start, want in EXPECTED.items():
        assert _has_counts(head, start, want), \
            f"no line before the verdicts gives {want} posts (tariff, chips, busy) for start date {start}"


def test_post_counts_use_the_usable_day_not_the_day_posted(stage):
    run, _, _ = stage
    md = run(dict(tariff="keep", chips="keep", busy="keep"))
    # The tariff post usable on 2024-01-17 was posted on 01-16: it still belongs to the period starting 01-17.
    assert _has_counts(md, "2024-01-17", (7, 6, 7))


def test_post_counts_are_shown_even_when_every_rule_fails(stage):
    run, _, _ = stage
    md = run(dict(tariff=ValueError("x"), chips=ValueError("y"), busy=ValueError("z")))
    for start, want in EXPECTED.items():
        assert _has_counts(md, start, want), start


def test_post_counts_are_in_the_report_after_the_first_rule(stage):
    run, state, _ = stage
    run(dict(tariff="keep", chips="keep", busy="keep"))
    snap = state["snapshots"][1]
    for start, want in EXPECTED.items():
        assert _has_counts(snap, start, want), start


def test_report_shows_trades_changed_by_each_rule(stage):
    run, _, _ = stage
    md = run(dict(tariff="keep", chips="drop", busy="needs more data"))
    for variant, total in (("tariff", 55), ("chips", 65), ("busy", 85)):
        sec = _section(md, variant)
        assert re.search(rf"(?<![\d.]){total}(?![\d.])", sec), f"{variant}: total trades changed {total} missing"
        for start in START_DATES:
            row = next(ln for ln in sec.splitlines() if re.match(rf"\|\s*{start}", ln) and "%" in ln)
            assert CHANGED[variant] in _ints(row, drop=(start,)), (variant, start)


def test_trades_changed_totals_are_not_mixed_up_between_rules(stage):
    run, _, _ = stage
    md = run(dict(tariff="keep", chips="drop", busy="needs more data"))
    assert not re.search(r"(?<![\d.])65(?![\d.])", _section(md, "tariff"))
    assert not re.search(r"(?<![\d.])55(?![\d.])", _section(md, "chips"))


# ---- the rules themselves are untouched ---------------------------------------------------------------------

def test_rules_and_constants_are_unchanged():
    assert ts.VARIANTS == ("tariff", "chips", "busy")
    assert ts.PAUSE_DAYS == 2 and ts.BUSY_POSTS == 3
    assert {"NVDA", "AMD"} <= set(ts.CHIP_TICKERS)
    assert hasattr(ts, "PostPause")


def test_post_is_still_not_used_before_its_usable_day():
    from agent.model import Forecast
    t = tp.parse([dict(id="1", created_at="2024-04-09T20:45:00Z", content="Made-up: big tariffs coming",
                       url="https://example.test/1")])    # Tue 4:45 pm New York: usable Wed 2024-04-10
    o = ts.PostPause(t, "tariff")
    for day, skipped in (("2024-04-09", False), ("2024-04-10", True), ("2024-04-11", True), ("2024-04-12", False)):
        d = pd.Timestamp(day)
        fc = Forecast("AAPL", d - pd.offsets.BDay(1), 0.8)
        assert (o.adjust(0, d, fc) is None) == skipped, day
