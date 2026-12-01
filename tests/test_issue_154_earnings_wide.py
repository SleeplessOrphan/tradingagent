"""Task 154: the earnings rule (variant 1: skip a stock's new trades the day before and the day of its own earnings
report) from all 21 start days and over the last 6 months.

Expected module: research/earnings_wide.py (run as `python -m research.earnings_wide`) with
  OUT        Path research/results/earnings_wide.json (default for --out; the report is the .md beside it)
  FIRST, LAST, start_days   the SAME objects as research.multi_start_wide's (imported, not copied)
  EarningsPause, load_dates the SAME objects as research.earnings_days's (imported, not copied). load_dates is
        looked up on the earnings_wide module at call time (tests replace `earnings_wide.load_dates`).
  decide_wide(rows, last6) -> {"verdict": "still keep" | "drop" | "needs more data", "reason": str}
        same rules as research.attention_wide.decide_wide.
  main(argv=None)  --source (default "auto"), --years, --first, --last, --out. Runs signal_test._one (looked up at
        call time) twice per start day (overlay None, then a FRESH EarningsPause(dates, 1)) with
        years = round(years - offset/252, 4), and one more pair with years about 0.5 for the last 6 months.
        The JSON is written after EVERY start day: {"rows": [...], "last6": {...}, "verdict", "reason"}.
        The report: two-sentence beginner summary first, then a paragraph explaining an earnings report (it says
        "earnings report" and "company"), then the verdict, last 6 months, and a table with a row starting
        "| <start date>" per start day (an estimated day says "estimated"; the report says how many were "left out").
  If no earnings dates can be loaded, main returns 0 and writes a plain-English .md (mentioning "earnings") instead
  of crashing, without running any backtest.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from research import earnings_days as ed
from research import earnings_wide as ew       # expected module: research/earnings_wide.py
from research import multi_start_wide as mw
from research import signal_test as st

OUTCOMES = ("still keep", "drop", "needs more data")


# ---- the verdict rules ----------------------------------------------------------------------------------------

def _r(i, plain=0.10, gain=0.02, share=0.95, sig_share=None):
    sig = share if sig_share is None else sig_share
    return {"start": f"2024-01-{i + 1:02d}", "plain_return": plain, "signal_return": plain + gain,
            "spy_return": 0.05, "trades_changed": 3, "plain_real_share": share,
            "signal_real_share": sig, "estimated": min(share, sig) < 0.9 - 1e-9}


def _rows(gains, **kw):
    return [_r(i, gain=g, **kw) for i, g in enumerate(gains)]


GOOD6 = {"plain_return": 0.10, "signal_return": 0.12}
BAD6 = {"plain_return": 0.10, "signal_return": 0.08}


def verdict(rows, last6=GOOD6):
    out = ew.decide_wide(rows, last6)
    assert out["verdict"] in OUTCOMES
    assert isinstance(out["reason"], str) and out["reason"].strip()
    return out["verdict"]


def test_still_keep_at_exactly_sixty_percent():
    assert verdict(_rows([0.02, 0.02, 0.02, -0.01, -0.01])) == "still keep"


def test_still_keep_when_all_win():
    assert verdict(_rows([0.01] * 21)) == "still keep"


def test_below_sixty_percent_but_not_half_is_needs_more_data():
    assert verdict(_rows([0.02] * 13 + [-0.001] * 9)) == "needs more data"


def test_exactly_half_is_needs_more_data_not_drop():
    assert verdict(_rows([0.02, 0.02, -0.001, -0.001])) == "needs more data"


def test_fewer_than_half_is_drop():
    assert verdict(_rows([0.02, 0.02, -0.001, -0.001, -0.001])) == "drop"
    assert verdict(_rows([-0.01] * 4)) == "drop"


def test_drop_even_when_average_is_higher_and_last_6_months_good():
    assert verdict(_rows([0.50, -0.001, -0.001, -0.001]), GOOD6) == "drop"


def test_drop_even_when_last_6_months_worse():
    assert verdict(_rows([-0.01] * 5), BAD6) == "drop"


def test_a_tie_is_not_a_win():
    assert verdict(_rows([0.0] * 5)) == "drop"
    assert verdict(_rows([0.02, 0.02, 0.0, 0.0, 0.0])) == "drop"


def test_three_of_five_but_lower_average_is_needs_more_data():
    assert verdict(_rows([0.001, 0.001, 0.001, -0.5, -0.5])) == "needs more data"


def test_average_equal_is_not_higher():
    assert verdict(_rows([0.02, 0.02, 0.02, -0.03, -0.03])) == "needs more data"


def test_last_6_months_worse_blocks_keep():
    assert verdict(_rows([0.02] * 5), BAD6) == "needs more data"


def test_last_6_months_equal_is_not_worse():
    assert verdict(_rows([0.02] * 5), {"plain_return": 0.10, "signal_return": 0.10}) == "still keep"


def test_missing_last_6_months_blocks_keep():
    assert verdict(_rows([0.02] * 5), None) == "needs more data"


def test_estimated_rows_are_left_out_of_wins_and_average():
    bad = [_r(10 + i, gain=-0.9, share=0.5) for i in range(5)]
    assert verdict(_rows([0.02, 0.02, 0.02]) + bad) == "still keep"


def test_estimated_wins_do_not_rescue_a_drop():
    fake_wins = [_r(10 + i, gain=0.9, share=0.5) for i in range(10)]
    assert verdict(_rows([-0.01] * 3) + fake_wins) == "drop"


def test_one_side_under_90_makes_the_day_estimated():
    low_signal = [_r(10 + i, gain=-0.9, share=0.95, sig_share=0.85) for i in range(4)]
    low_plain = [_r(20 + i, gain=-0.9, share=0.85, sig_share=0.95) for i in range(4)]
    assert verdict(_rows([0.02] * 3) + low_signal + low_plain) == "still keep"


def test_exactly_90_percent_real_is_counted():
    assert verdict(_rows([-0.01] * 3, share=0.90) + _rows([0.02] * 2)) == "drop"


def test_missing_real_share_is_estimated():
    rows = _rows([0.02] * 3)
    rows += [{**_r(9, gain=-0.9), "plain_real_share": None, "signal_real_share": None, "estimated": True}]
    assert verdict(rows) == "still keep"


def test_nothing_counted_is_needs_more_data():
    assert verdict(_rows([0.02] * 4, share=0.5)) == "needs more data"
    assert verdict([]) == "needs more data"


def test_single_counted_row():
    assert verdict(_rows([0.02])) == "still keep"
    assert verdict(_rows([-0.02])) == "drop"


# ---- built from the earlier studies, not copied ---------------------------------------------------------------

def test_reuses_earlier_code():
    assert ew.EarningsPause is ed.EarningsPause
    assert ew.load_dates is ed.load_dates
    assert ew.start_days is mw.start_days
    assert ew.FIRST == mw.FIRST == "2023-12-28" and ew.LAST == mw.LAST == "2024-01-29"


def test_module_defines_no_overlay_or_backtest_of_its_own():
    from agent.overlays import Overlay
    own = [c for c in vars(ew).values()
           if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == ew.__name__]
    assert own == []
    assert not hasattr(ew, "run_backtest")


def test_default_output_file():
    assert ew.OUT.name == "earnings_wide.json" and ew.OUT.parent.name == "results"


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


def _made_up_dates():
    return {"AAPL": np.array(["2024-01-25", "2024-04-25"], dtype="datetime64[D]"),
            "MSFT": np.array(["2024-01-30"], dtype="datetime64[D]")}


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    for mod in (ew, ed, st):
        if hasattr(mod, "OUT_DIR"):
            monkeypatch.setattr(mod, "OUT_DIR", out)
    dates = {"value": _made_up_dates()}
    monkeypatch.setattr(ew, "load_dates", lambda: dates["value"])    # never reach the network
    monkeypatch.setattr(ed, "load_dates", lambda: dates["value"])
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

    def run(argv=None, **over):
        cfg.update(over)
        calls.clear()
        dest = out / "earnings_wide.json"
        argv = list(argv) if argv is not None else [
            "--source", "synthetic", "--years", str(YEARS), "--first", FIRST_ARG, "--last", LAST_ARG,
            "--out", str(dest)]
        code = ew.main(argv)
        assert code in (0, None)
        data = json.loads(dest.read_text())
        return data, dest.with_suffix(".md").read_text(), capsys.readouterr().out

    return run, calls, out, cfg, dates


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


def test_one_row_per_start_day_with_both_returns(stage):
    run, calls, out, _, _ = stage
    data, md, _p = run()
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


def test_runs_are_with_and_without_the_earnings_rule_with_fresh_overlays(stage):
    run, calls, _, _, _ = stage
    run()
    assert len(calls) == 8                      # 3 start days x 2, plus the last-6-months pair
    overlays = [c["overlay"] for c in calls if c["overlay"] is not None]
    assert len(overlays) == 4 and len({id(o) for o in overlays}) == 4
    for o in overlays:
        assert isinstance(o, ed.EarningsPause)
        assert (o.before, o.after) == ed.WINDOWS[1] == (1, 0)      # variant 1: day before and day of
        assert set(o.dates) == {"AAPL", "MSFT"}
    assert sum(c["overlay"] is None for c in calls) == 4


def test_each_start_day_runs_with_its_own_length(stage):
    run, calls, _, _, _ = stage
    run()
    day_years = sorted(round(c["years"], 4) for c in calls if c["years"] > 1)
    assert day_years == sorted(y for _, y in DAYS for _ in (0, 1))


def test_dates_are_loaded_once_not_per_start_day(stage, monkeypatch):
    run, calls, _, _, dates = stage
    n = []
    monkeypatch.setattr(ew, "load_dates", lambda: n.append(1) or dates["value"])
    run()
    assert len(n) == 1


def test_last_six_months_pair_is_about_half_a_year(stage):
    run, calls, _, _, _ = stage
    data, md, _p = run()
    short = [c for c in calls if c["years"] < 1]
    assert len(short) == 2 and all(abs(c["years"] - 0.5) < 0.05 for c in short)
    assert sorted(c["overlay"] is None for c in short) == [False, True]
    assert data["last6"]["plain_return"] == pytest.approx(0.08)
    assert data["last6"]["signal_return"] == pytest.approx(0.12)


def test_report_shows_last_six_months_with_and_without(stage):
    run, _, _, _, _ = stage
    _d, md, _p = run()
    assert "6 months" in md.lower()
    assert _has_pct(md, 0.08) and _has_pct(md, 0.12)


def test_report_table_has_a_row_per_start_day(stage):
    run, _, _, _, _ = stage
    data, md, _p = run()
    for r in data["rows"]:
        ln = _day_row(md, r["start"])
        assert _has_pct(ln, r["plain_return"]) and _has_pct(ln, r["signal_return"])
        assert re.search(r"\|\s*2\s*\|", ln), "trades changed"
        assert re.search(r"(?<![\d.])95(\.0)?%", ln), "real-priced share"
        assert "estimated" not in ln.lower()


def test_first_and_last_limit_the_start_days(stage):
    run, calls, out, _, _ = stage
    data, _md, _p = run(["--source", "synthetic", "--years", str(YEARS), "--first", "2024-01-03", "--last",
                         "2024-01-03", "--out", str(out / "earnings_wide.json")])
    assert [r["start"] for r in data["rows"]] == ["2024-01-03"]


# ---- estimated start days --------------------------------------------------------------------------------------

def test_start_day_under_90_percent_is_estimated_and_left_out(stage):
    run, _, _, _, _ = stage
    data, md, _p = run(low_first_day=True)
    assert [r["estimated"] for r in data["rows"]] == [True, False, False]
    assert data["rows"][0]["plain_real_share"] == pytest.approx(0.8)
    assert "estimated" in _day_row(md, DAYS[0][0]).lower()
    for d, _y in DAYS[1:]:
        assert "estimated" not in _day_row(md, d).lower()
    assert re.search(r"\b1\b[^.\n]*left out|left out[^.\n]*\b1\b", md)


def test_report_says_zero_left_out_when_all_counted(stage):
    run, _, _, _, _ = stage
    _d, md, _p = run()
    assert re.search(r"\b0\b[^.\n]*left out|left out[^.\n]*\b0\b|\bno\b[^.\n]*left out", md.lower())


# ---- verdict through the whole run -------------------------------------------------------------------------------

def test_run_still_keep(stage):
    run, _, _, _, _ = stage
    data, md, _p = run()
    assert data["verdict"] == "still keep"
    assert "still keep" in md.lower()


def test_run_drop(stage):
    run, _, _, _, _ = stage
    data, md, _p = run(gain=-0.02)
    assert data["verdict"] == "drop"
    assert re.search(r"\bdrop\b", md.lower()) and "still keep" not in md.lower()


def test_run_needs_more_data_when_last_six_months_worse(stage):
    run, _, _, _, _ = stage
    data, md, _p = run(last6_gain=-0.02)
    assert data["verdict"] == "needs more data"
    assert "needs more data" in md.lower()


# ---- the beginner summary and the earnings explanation -----------------------------------------------------------

def test_summary_is_first_and_two_sentences(stage):
    run, _, _, _, _ = stage
    _d, md, _p = run()
    paras = _paragraphs(md)
    assert _sentences(paras[0]) == 2, paras[0]
    before = md[:md.index(paras[0].splitlines()[0])]
    assert all(re.match(r"^\s*(#{1,6}\s.*)?$", ln) for ln in before.splitlines())
    assert not paras[0].lstrip().startswith("|")


def test_summary_counts_the_counted_start_days_and_the_last_six_months(stage):
    run, _, _, _, _ = stage
    _d, md, _p = run()
    s = _paragraphs(md)[0]
    assert re.search(r"\b3\s*of\s*3\b", s), s
    assert "6 months" in s.lower()
    _d, md, _p = run(low_first_day=True)
    assert re.search(r"\b2\s*of\s*2\b", _paragraphs(md)[0])


def test_summary_says_whether_it_held_over_the_last_six_months(stage):
    run, _, _, _, _ = stage
    _d, good, _p = run()
    _d, bad, _p = run(last6_gain=-0.02)
    g, b = _paragraphs(good)[0].lower(), _paragraphs(bad)[0].lower()
    assert g != b
    assert re.search(r"\bheld\b|\bhold|\bbetter\b|\bahead\b|\bhelped\b", g)
    assert re.search(r"\bnot\b|\bworse\b|\bbehind\b|\bdidn.t\b|\blost\b", b)


def test_summary_is_plain_english(stage):
    run, _, _, _, _ = stage
    _d, md, _p = run()
    for jargon in ("overlay", "walk-forward", "p-value", "sharpe", "threshold", "variant"):
        assert jargon not in _paragraphs(md)[0].lower()


def test_explains_an_earnings_report_before_the_verdict(stage):
    run, _, _, _, _ = stage
    _d, md, _p = run()
    paras = _paragraphs(md)
    idx = [i for i, p in enumerate(paras) if re.search(r"earnings report", p, re.I) and re.search(r"company", p, re.I)
           and i > 0]
    assert idx, "a paragraph after the summary must say what an earnings report is, mentioning a company"
    verdict_idx = next(i for i, p in enumerate(paras) if "verdict" in p.lower())
    assert idx[0] < verdict_idx
    assert md.lower().index("verdict") > md.lower().index("earnings report", len(paras[0]))


# ---- saved after every start day ---------------------------------------------------------------------------------

def test_a_run_cut_short_keeps_the_start_days_it_finished(stage):
    run, calls, out, cfg, _ = stage
    cfg["boom_day"] = DAYS[2][1]
    dest = out / "earnings_wide.json"
    try:
        run()
    except Boom:
        pass
    assert dest.exists(), "the results file must exist after the first start day"
    rows = json.loads(dest.read_text())["rows"]
    done = [r for r in rows if r.get("plain_return") is not None]
    assert [r["start"] for r in done] == [DAYS[0][0], DAYS[1][0]]
    assert all(r["signal_return"] is not None for r in done)


def test_report_is_rewritten_not_appended(stage):
    run, _, _, _, _ = stage
    run()
    _d, md, _p = run()
    assert md.count(f"| {DAYS[0][0]}") == 1


# ---- no earnings dates -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("empty", [{}, {"AAPL": np.array([], dtype="datetime64[D]")}])
def test_no_earnings_dates_gives_plain_message(stage, empty):
    run, calls, out, _, dates = stage
    dates["value"] = empty
    dest = out / "earnings_wide.json"
    code = ew.main(["--source", "synthetic", "--years", str(YEARS), "--first", FIRST_ARG, "--last", LAST_ARG,
                    "--out", str(dest)])
    assert code in (0, None)
    assert calls == []                              # nothing was backtested
    md = dest.with_suffix(".md").read_text()
    assert "Traceback" not in md and md.strip()
    assert "earnings" in md.lower()
