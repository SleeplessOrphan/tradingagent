"""Task 155: the Wikipedia page-view rule at 1.5 times, from all 21 start days and over the last 6 months.

Expected module: research/attention_wide_15.py (run as `python -m research.attention_wide_15`) with
  OUT   Path research/results/attention_wide_1.5x.json (default for --out; the report is the .md beside it)
  main(argv=None)  --source (default "auto"), --years, --first, --last, --out; returns 0 or None.
It reuses research/attention_wide.py (decide_wide, _is_estimated, start_days, AttentionPause ...).
Assumptions (see .pipeline/questions.md):
  * the results file records the level in the key "threshold" (as attention_wide.json already does): 1.5.
  * the saved 2x result is read from research.attention_wide.OUT (tests point that at a temp copy that sits
    in the same folder as --out, so "beside the 1.5x file" also works).
  * the comparison is the last non-empty line of the report; it contains "2x", "<wins> of <counted>" and the
    last-6-months signal return for each level.
Page-views samples live in tests/fixtures/issue_155/ (not issue_96).
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from research import attention_signal as asig
from research import attention_wide as aw
from research import attention_wide_15 as aw15      # expected module: research/attention_wide_15.py
from research import multi_start_wide as mw
from research import signal_test as st

FIX = Path(__file__).parent / "fixtures" / "issue_155"
SAMPLE = FIX / "crowd_attention.csv"
TWO_X = FIX / "attention_wide_2x.json"
OUTCOMES = ("still keep", "drop", "needs more data")


# ---- built from the earlier studies, not copied ----------------------------------------------------------

def test_reuses_earlier_code():
    assert aw15.AttentionPause is asig.AttentionPause
    assert aw15.start_days is mw.start_days
    assert aw15.decide_wide is aw.decide_wide
    assert aw15._is_estimated is aw._is_estimated


def test_module_defines_no_overlay_or_backtest_of_its_own():
    from agent.overlays import Overlay
    own = [c for c in vars(aw15).values()
           if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == aw15.__name__]
    assert own == []
    assert not hasattr(aw15, "run_backtest")


def test_default_output_file_and_level():
    assert aw15.OUT.name == "attention_wide_1.5x.json" and aw15.OUT.parent.name == "results"
    assert aw15.OUT != aw.OUT
    assert aw.OUT.name == "attention_wide.json"


def test_same_verdict_rules_as_the_two_x_check():
    def r(i, gain):
        return {"start": f"2024-01-{i + 1:02d}", "plain_return": 0.1, "signal_return": 0.1 + gain, "spy_return": 0.05,
                "trades_changed": 1, "plain_real_share": 0.95, "signal_real_share": 0.95, "estimated": False}
    good = {"plain_return": 0.1, "signal_return": 0.12}
    assert aw15.decide_wide([r(i, g) for i, g in enumerate([0.02] * 3 + [-0.01] * 2)], good)["verdict"] == "still keep"
    assert aw15.decide_wide([r(i, -0.01) for i in range(4)], good)["verdict"] == "drop"
    assert aw15.decide_wide([], good)["verdict"] == "needs more data"


# ---- the run, with a stand-in for the single backtest ----------------------------------------------------------

YEARS = 3.5
FIRST_ARG, LAST_ARG = "2024-01-02", "2024-01-04"


def _expected_days():
    from agent.data import synthetic_prices
    prices = synthetic_prices(["SPY"], 5)
    return [(d, round(YEARS - off / 252, 4)) for d, off in mw.start_days(prices, FIRST_ARG, LAST_ARG)]


DAYS = _expected_days()


class Boom(Exception):
    pass


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    page_views = out / "crowd_attention.csv"
    for mod in (aw, aw15, asig):
        if hasattr(mod, "INPUT"):
            monkeypatch.setattr(mod, "INPUT", page_views)
    shutil.copy(SAMPLE, page_views)
    for mod in (aw, aw15, asig, st):
        if hasattr(mod, "OUT_DIR"):
            monkeypatch.setattr(mod, "OUT_DIR", out)
    two_x = out / "attention_wide.json"
    monkeypatch.setattr(aw, "OUT", two_x)
    monkeypatch.setattr(st, "champion_file", lambda: ("v11", "stem"))
    calls = []
    cfg = {"gain": 0.02, "last6_gain": 0.04, "low_first_day": False, "boom_day": None}
    first_y = DAYS[0][1]

    def fake_one(*a, **kw):
        names = ("cls", "prices", "years", "overlay", "strategy")
        args = dict(zip(names, a))
        args.update(kw)
        y, overlay = args["years"], args.get("overlay")
        calls.append({"years": y, "overlay": overlay})
        if cfg["boom_day"] is not None and abs(y - cfg["boom_day"]) < 1e-3:
            raise Boom("stopped part way")
        last6 = y < 1
        base = 0.08 if last6 else 0.10 + 0.01 * y
        gain = cfg["last6_gain"] if last6 else cfg["gain"]
        ret = base if overlay is None else base + gain
        low = cfg["low_first_day"] and abs(y - first_y) < 1e-3 and overlay is None
        day = "2024-01-02"
        plain_keys = [(day, "AAPL", "call"), (day, "MSFT", "put"), (day, "NVDA", "call")]
        keys = plain_keys if overlay is None else plain_keys[:2] + [(day, "SPY", "call")]
        trades = pd.DataFrame([{"entry_date": d, "symbol": s, "kind": k} for d, s, k in keys])
        return {"period": [None, "2026-11-27"],
                "full": {"total_return": ret, "max_drawdown": -0.1, "trades": 20},
                "spy_return": 0.03 if last6 else 0.05 + 0.005 * y, "_trades": trades,
                "pricing": {"option_prices": "real", "trades_in_real_period": 20,
                            "trades_real_priced": 16 if low else 19}}

    monkeypatch.setattr(st, "_one", fake_one)

    def run(argv=None, module=aw15, name="attention_wide_1.5x.json", **over):
        cfg.update(over)
        calls.clear()
        dest = out / name
        argv = list(argv) if argv is not None else [
            "--source", "synthetic", "--years", str(YEARS), "--first", FIRST_ARG, "--last", LAST_ARG,
            "--out", str(dest)]
        code = module.main(argv)
        assert code in (0, None)
        data = json.loads(dest.read_text())
        return data, dest.with_suffix(".md").read_text(), capsys.readouterr().out

    return run, calls, out, cfg


def _paragraphs(md):
    found = []
    for block in re.split(r"\n\s*\n", md.strip()):
        text = "\n".join(ln for ln in block.splitlines() if not re.match(r"^#{1,6}\s", ln)).strip()
        if text:
            found.append(text)
    return found


def _sentences(text):
    return len(re.findall(r"[.!?](?:\s|$)", text.strip()))


def _pct(x):
    return f"{x * 100:.1f}%"


def _has_pct(text, x):
    return re.search(rf"(?<![\d.]){re.escape(_pct(x))}", text) is not None


def _day_row(md, day):
    lines = [ln for ln in md.splitlines() if re.match(rf"\|\s*{re.escape(day)}\b", ln)]
    assert len(lines) == 1, (day, lines)
    return lines[0]


def _last_line(md):
    return [ln for ln in md.splitlines() if ln.strip()][-1]


# ---- acceptance: rows, level ----------------------------------------------------------------------------------

def test_one_row_per_start_day_and_level_recorded_as_1_5(stage):
    run, _, _, _ = stage
    data, md, _p = run()
    assert data["threshold"] == 1.5
    rows = data["rows"]
    assert [r["start"] for r in rows] == [d for d, _ in DAYS]
    assert len(rows) == 3
    for r, (_, y) in zip(rows, DAYS):
        assert r["plain_return"] == pytest.approx(0.10 + 0.01 * y, abs=1e-4)
        assert r["signal_return"] == pytest.approx(r["plain_return"] + 0.02, abs=1e-9)
        assert r["spy_return"] == pytest.approx(0.05 + 0.005 * y, abs=1e-4)
        assert r["trades_changed"] == 2
        assert r["plain_real_share"] == pytest.approx(0.95) and r["signal_real_share"] == pytest.approx(0.95)
        assert r["estimated"] is False
    assert data["last6"]["plain_return"] == pytest.approx(0.08)
    assert data["last6"]["signal_return"] == pytest.approx(0.12)
    assert data["verdict"] in OUTCOMES and data["reason"].strip()


def test_runs_use_fresh_overlays_at_1_5_not_2(stage):
    run, calls, _, _ = stage
    run()
    assert len(calls) == 8                      # 3 start days x 2, plus the last-6-months pair
    overlays = [c["overlay"] for c in calls if c["overlay"] is not None]
    assert len(overlays) == 4 and len({id(o) for o in overlays}) == 4
    for o in overlays:
        assert isinstance(o, asig.AttentionPause) and o.threshold == 1.5
    assert sum(c["overlay"] is None for c in calls) == 4
    by = overlays[0].by_ticker
    assert "SPY" in by                          # 1.9 reaches 1.5 (it would not reach 2)
    assert "TSLA" in by                         # exactly 1.5 counts
    assert "AMZN" not in by and "QQQ" not in by and "AAPL" in by
    assert "NVDA" in by                         # NVDA's 1.4 does not count but its 3.0 and 4.0 do


def test_each_start_day_runs_with_its_own_length(stage):
    run, calls, _, _ = stage
    run()
    day_years = sorted(round(c["years"], 4) for c in calls if c["years"] > 1)
    assert day_years == sorted(y for _, y in DAYS for _ in (0, 1))
    short = [c for c in calls if c["years"] < 1]
    assert len(short) == 2 and all(abs(c["years"] - 0.5) < 0.05 for c in short)
    assert sorted(c["overlay"] is None for c in short) == [False, True]


def test_first_and_last_limit_the_start_days(stage):
    run, _, out, _ = stage
    data, _md, _p = run(["--source", "synthetic", "--years", str(YEARS), "--first", "2024-01-03", "--last",
                         "2024-01-03", "--out", str(out / "attention_wide_1.5x.json")])
    assert [r["start"] for r in data["rows"]] == ["2024-01-03"]


def test_report_written_beside_results_file_with_that_name(stage):
    run, _, out, _ = stage
    run()
    assert (out / "attention_wide_1.5x.md").exists()
    assert not (out / "attention_wide.md").exists()


# ---- acceptance: title, summary, verdict ----------------------------------------------------------------------

def test_title_names_the_1_5_times_level(stage):
    run, _, _, _ = stage
    _d, md, _p = run()
    title = md.strip().splitlines()[0]
    assert title.startswith("#") and "1.5 times" in title


def test_summary_is_first_two_sentences_and_names_the_level(stage):
    run, _, _, _ = stage
    _d, md, _p = run()
    paras = _paragraphs(md)
    assert _sentences(paras[0]) == 2, paras[0]
    assert "1.5 times" in paras[0]
    assert re.search(r"\b3\s*of\s*3\b", paras[0]) and "6 months" in paras[0].lower()
    before = md[:md.index(paras[0].splitlines()[0])]
    assert all(re.match(r"^\s*(#{1,6}\s.*)?$", ln) for ln in before.splitlines())
    for jargon in ("overlay", "walk-forward", "p-value", "sharpe", "threshold"):
        assert jargon not in paras[0].lower()


def test_summary_counts_only_counted_days(stage):
    run, _, _, _ = stage
    _d, md, _p = run(low_first_day=True)
    assert re.search(r"\b2\s*of\s*2\b", _paragraphs(md)[0])
    assert re.search(r"\b1\b[^.\n]*left out|left out[^.\n]*\b1\b", md)
    data = json.loads((stage[2] / "attention_wide_1.5x.json").read_text())
    assert [r["estimated"] for r in data["rows"]] == [True, False, False]
    assert "estimated" in _day_row(md, DAYS[0][0]).lower()


def test_verdict_by_same_rules(stage):
    run, _, _, _ = stage
    data, md, _p = run()
    assert data["verdict"] == "still keep" and "still keep" in md.lower()
    data, md, _p = run(gain=-0.02)
    assert data["verdict"] == "drop" and re.search(r"\bdrop\b", md.lower()) and "still keep" not in md.lower()
    data, md, _p = run(gain=0.02, last6_gain=-0.02)
    assert data["verdict"] == "needs more data" and "needs more data" in md.lower()


def test_summary_says_whether_it_held_over_the_last_six_months(stage):
    run, _, _, _ = stage
    _d, good, _p = run()
    _d, bad, _p = run(last6_gain=-0.02)
    g, b = _paragraphs(good)[0].lower(), _paragraphs(bad)[0].lower()
    assert g != b
    assert re.search(r"\bnot\b|\bworse\b|\bbehind\b|\bdidn.t\b|\blost\b", b)


def test_report_table_has_a_row_per_start_day(stage):
    run, _, _, _ = stage
    data, md, _p = run()
    for r in data["rows"]:
        ln = _day_row(md, r["start"])
        assert _has_pct(ln, r["plain_return"]) and _has_pct(ln, r["signal_return"])
        assert "estimated" not in ln.lower()
    assert _has_pct(md, 0.08) and _has_pct(md, 0.12)


# ---- acceptance: comparison with the saved 2x result -----------------------------------------------------------

def test_report_ends_with_comparison_to_saved_two_x(stage):
    run, _, out, _ = stage
    shutil.copy(TWO_X, out / "attention_wide.json")
    _d, md, _p = run()
    last = _last_line(md)
    assert not last.startswith("|") and not last.startswith("#")
    assert "2x" in last
    assert re.search(r"\b2\s*of\s*4\b", last), last          # 2x: 2 of 4 counted days (the estimated day is left out)
    assert re.search(r"\b3\s*of\s*3\b", last), last          # 1.5x: 3 of 3
    assert _has_pct(last, 0.115) and _has_pct(last, 0.12)    # last 6 months, 2x and 1.5x
    assert "1.5" in last
    assert md.count("2 of 4") == 1                           # one line only, not repeated elsewhere


def test_comparison_leaves_the_two_x_file_alone(stage):
    run, _, out, _ = stage
    shutil.copy(TWO_X, out / "attention_wide.json")
    before = (out / "attention_wide.json").read_text()
    run()
    assert (out / "attention_wide.json").read_text() == before


def test_without_saved_two_x_the_report_says_so(stage):
    run, _, out, _ = stage
    assert not (out / "attention_wide.json").exists()
    _d, md, _p = run()
    last = _last_line(md)
    assert "2x" in last
    assert re.search(r"\bno\b|\bnot\b|n't|\bmissing\b|\byet\b", last.lower()), last
    assert not re.search(r"\b2\s*of\s*4\b", last)
    assert not (out / "attention_wide.json").exists()        # and it did not invent one


def test_unreadable_saved_two_x_does_not_crash(stage):
    run, _, out, _ = stage
    (out / "attention_wide.json").write_text("{not json")
    _d, md, _p = run()
    assert "2x" in _last_line(md)


# ---- acceptance: the 2x check is unchanged ----------------------------------------------------------------------

def test_two_x_check_still_writes_level_2(stage):
    run, calls, out, _ = stage
    data, md, _p = run(module=aw, name="attention_wide.json")
    assert data["threshold"] == 2.0
    overlays = [c["overlay"] for c in calls if c["overlay"] is not None]
    assert len(overlays) == 4 and all(o.threshold == 2.0 for o in overlays)
    assert "SPY" not in overlays[0].by_ticker and "TSLA" not in overlays[0].by_ticker
    assert "AAPL" in overlays[0].by_ticker
    assert "1.5 times" not in md
    assert md.strip().splitlines()[0] == aw.TITLE


def test_one_level_after_the_other_do_not_leak(stage):
    run, calls, out, _ = stage
    run()
    run(module=aw, name="attention_wide.json")
    assert {c["overlay"].threshold for c in calls if c["overlay"] is not None} == {2.0}
    data, _md, _p = run()
    assert data["threshold"] == 1.5
    assert {c["overlay"].threshold for c in calls if c["overlay"] is not None} == {1.5}


# ---- saved after every start day ---------------------------------------------------------------------------------

def test_a_run_cut_short_keeps_the_start_days_it_finished(stage):
    run, _, out, cfg = stage
    cfg["boom_day"] = DAYS[2][1]
    dest = out / "attention_wide_1.5x.json"
    try:
        run()
    except Boom:
        pass
    assert dest.exists(), "the results file must exist after the first start day"
    saved = json.loads(dest.read_text())
    assert saved["threshold"] == 1.5
    done = [r for r in saved["rows"] if r.get("plain_return") is not None]
    assert [r["start"] for r in done] == [DAYS[0][0], DAYS[1][0]]
    assert all(r["signal_return"] is not None for r in done)


def test_report_is_rewritten_not_appended(stage):
    run, _, _, _ = stage
    run()
    _d, md, _p = run()
    assert md.count(f"| {DAYS[0][0]}") == 1


# ---- missing page-views file ---------------------------------------------------------------------------------------

def test_missing_page_views_file_gives_a_plain_message(stage, monkeypatch):
    run, calls, out, _ = stage
    gone = out / "nothing_here.csv"
    for mod in (aw, aw15, asig):
        if hasattr(mod, "INPUT"):
            monkeypatch.setattr(mod, "INPUT", gone)
    dest = out / "attention_wide_1.5x.json"
    code = aw15.main(["--source", "synthetic", "--years", str(YEARS), "--first", FIRST_ARG, "--last", LAST_ARG,
                      "--out", str(dest)])
    assert code in (0, None)
    assert calls == []                                  # nothing was backtested
    text = dest.with_suffix(".md").read_text()
    assert "1.5 times" in text
    assert "crowd_attention" in text and "page-view" in text.lower()
    assert "Traceback" not in text and "Error" not in text
