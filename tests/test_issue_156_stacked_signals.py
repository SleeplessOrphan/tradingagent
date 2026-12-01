"""Task 156: the three kept signal rules switched on together (page-view pause 2x, earnings pause variant 1,
chips announcement pause), tested as one overlay from the 5 start dates.

Expected module: research/stacked_signals.py (run as `python -m research.stacked_signals`) with
  OUT_DIR          Path of the results folder (research/results). main() writes OUT_DIR / "stacked_signals.md" (the
                   study's own report, written AFTER signal_test.compare, which writes its own .md of the same name).
                   Each rule's own saved result is read from OUT_DIR (tests put made-up copies there):
                     attention_signal_2x.json, earnings_days_v1_day_before_and_day_of.json, policy_signal_chips.json
                   (each is {"rows": [{"plain_return", "signal_return", ...}, ...]}); a rule's own average change is the
                   mean of signal_return - plain_return over its rows.
  ATTENTION_INPUT  Path of the page-views csv (columns ticker,day,views,spike,available). Missing file, empty file or
                   header-only file => that rule is left out.
  POLICY_INPUT     Path of the announcements csv (columns research.policy_news.COLUMNS). Same rule. The study only READS
                   the file (no download).
  load_dates       the SAME object as research.earnings_days.load_dates, looked up on the stacked_signals module at call
                   time (tests replace `stacked_signals.load_dates`). No dates at all (empty dict, or only empty
                   lists) => the earnings rule is left out.
  AttentionPause, EarningsPause, PolicyPause, Chain   the SAME objects as in the earlier modules (imported, not copied).
  build_overlay(attention_table, dates, policy_table) -> (overlay, used)
                   Tables are DataFrames (or None/empty = left out); dates is the load_dates() dict (or None/empty).
                   overlay is an agent.overlays.Chain whose parts are, in this order and only for inputs present:
                   AttentionPause(table, 2.0), EarningsPause(dates, 1), PolicyPause(table, "chips").
                   used is the list of the rules in it, named "page views", "earnings", "chips" in that order.
  main(argv=None)  --source (default "auto"), --years (default None). Calls signal_test.compare (looked up as
                   signal_test.compare at call time) ONCE as compare(make_overlay, name, source=..., years=..., ...) with
                   a zero-argument make_overlay that builds a FRESH Chain each call, and name containing
                   "stacked_signals". If all three inputs are missing nothing is run (compare not called), a plain
                   .md is still written, and it returns 0.
  The report (OUT_DIR/stacked_signals.md), in this order:
     1. a two-sentence beginner summary (only a title may come before it): did the rules together beat the plain
        champion, and by how much (the average change in percentage points, one decimal, e.g. "3.1");
     2. a line containing "verdict" and the verdict text (keep / drop / needs more data);
     3. one table row per start date ("| <start date> ..." with both returns as "12.3%");
     4. the comparison table: one "|" line per rule (containing "page view", "earnings" or "chips") with that rule's own
        saved average change as a number with one decimal (e.g. "2.4"), or "not run yet" if its file is missing; and
        one "|" line containing "combined" / "together" / "all three" with the combined average change;
     5. one everyday sentence containing "overlap" when the combined change is smaller than the sum of the used rules'
        own changes, otherwise one containing "add" (and not "overlap").
     A rule that was left out is named on a line that says "left out" (the line names no other rule).
Everything is built from small made-up tables; nothing touches the network or data/.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from agent.model import Forecast
from agent.overlays import Chain, Overlay
from research import attention_signal as asig
from research import earnings_days as ed
from research import policy_news as pn
from research import policy_signal as ps
from research import signal_test as st
from research import stacked_signals as ss      # expected module: research/stacked_signals.py
from research.multi_start import START_DATES

OUTCOMES = ("keep", "drop", "needs more data")
ATT_HEADER = "ticker,day,views,spike,available\n"
POL_HEADER = ",".join(pn.COLUMNS) + "\n"
KEYWORDS = {"page views": "page view", "earnings": "earnings", "chips": "chips"}


def _fc(sym, day, p=0.8):
    return Forecast(sym, pd.Timestamp(day), p)


# ---- made-up inputs --------------------------------------------------------------------------------------------

def att_table(spike=2.5):
    # AAPL's views spiked on Mon 2024-03-04, public on Tue 2024-03-05
    return pd.DataFrame([{"ticker": "AAPL", "day": "2024-03-04", "views": 900, "spike": spike,
                          "available": "2024-03-05"}])


def dates():
    # MSFT reports Thu 2024-03-14; the day before (Wed 03-13) and the day of are skipped by variant 1
    return {"MSFT": np.array(["2024-03-14"], dtype="datetime64[D]"),
            "AAPL": np.array([], dtype="datetime64[D]")}


def pol_table(topic="chips", pub="2024-05-13"):
    return pd.DataFrame([{"title": "Made-up", "doc_type": "Rule", "agency": "Commerce", "publication_date": pub,
                          "signing_date": "2024-05-10", "url": "https://example.test/x", "topic": topic,
                          "document_number": "2024-00009"}])


def all_three():
    overlay, used = ss.build_overlay(att_table(), dates(), pol_table())
    return overlay


def skipped(overlay, sym, day):
    return overlay.adjust(0, pd.Timestamp(day), _fc(sym, day)) is None


# ---- the combined overlay (acceptance 1) -----------------------------------------------------------------------

def test_overlay_is_a_chain_of_the_three_existing_rules_in_order():
    overlay, used = ss.build_overlay(att_table(), dates(), pol_table())
    assert isinstance(overlay, Chain)
    p = overlay.parts
    assert [type(x) for x in p] == [asig.AttentionPause, ed.EarningsPause, ps.PolicyPause]
    assert p[0].threshold == 2.0
    assert (p[1].before, p[1].after) == ed.WINDOWS[1] == (1, 0)
    assert p[2].topic == "chips"
    assert used == ["page views", "earnings", "chips"]


def test_reuses_earlier_code_not_copies():
    assert ss.AttentionPause is asig.AttentionPause
    assert ss.EarningsPause is ed.EarningsPause
    assert ss.PolicyPause is ps.PolicyPause
    assert ss.Chain is Chain
    assert ss.load_dates is ed.load_dates


def test_module_defines_no_overlay_of_its_own():
    own = [c for c in vars(ss).values()
           if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == ss.__name__]
    assert own == []
    assert not hasattr(ss, "run_backtest")


def test_skips_a_trade_that_only_the_page_view_rule_would_skip():
    o = all_three()
    assert skipped(o, "AAPL", "2024-03-06")          # AAPL page views spiked; others have nothing on AAPL
    assert skipped(o, "AAPL", "2024-03-05")          # public from the 5th


def test_skips_a_trade_that_only_the_earnings_rule_would_skip():
    o = all_three()
    assert skipped(o, "MSFT", "2024-03-13")          # the day before MSFT reports
    assert skipped(o, "MSFT", "2024-03-14")          # the day of


def test_skips_a_trade_that_only_the_chips_rule_would_skip():
    o = all_three()
    assert skipped(o, "NVDA", "2024-05-13")          # publication day
    assert skipped(o, "AMD", "2024-05-14")           # the next trading day


def test_lets_through_a_trade_none_of_the_rules_would_skip():
    o = all_three()
    for sym, day in [("AAPL", "2024-06-03"), ("MSFT", "2024-06-03"), ("NVDA", "2024-06-03"), ("SPY", "2024-06-03"),
                     ("TSLA", "2024-03-20")]:
        fc = _fc(sym, day)
        assert o.adjust(0, pd.Timestamp(day), fc) is fc


def test_each_rule_stays_in_its_own_lane():
    o = all_three()
    assert not skipped(o, "MSFT", "2024-03-06")      # page-view spike is AAPL's, not MSFT's
    assert not skipped(o, "AAPL", "2024-03-13")      # earnings pause is MSFT's
    assert not skipped(o, "AAPL", "2024-05-13")      # chips announcements pause chip makers only
    assert not skipped(o, "MSFT", "2024-05-13")


def test_puts_are_skipped_as_well_as_calls():
    o = all_three()
    assert o.adjust(0, pd.Timestamp("2024-03-06"), _fc("AAPL", "2024-03-06", 0.2)) is None
    assert o.adjust(0, pd.Timestamp("2024-05-13"), _fc("NVDA", "2024-05-13", 0.2)) is None


def test_nothing_is_used_before_it_became_public():
    o = all_three()
    assert not skipped(o, "AAPL", "2024-03-04")      # the spike day's views are not out until the 5th
    assert not skipped(o, "NVDA", "2024-05-10")      # the signing day is never used, only publication
    assert not skipped(o, "NVDA", "2024-05-09")


def test_pauses_end_when_each_rule_says_so():
    o = all_three()
    assert not skipped(o, "AAPL", "2024-03-11")      # well past the 3 trading days
    assert not skipped(o, "NVDA", "2024-05-15")      # past the 2 trading days
    assert not skipped(o, "MSFT", "2024-03-15")      # day after the report: variant 1 lets it through


def test_a_spike_under_2x_is_ignored_and_exactly_2x_counts():
    o_low, _ = ss.build_overlay(att_table(1.9), dates(), pol_table())
    assert not skipped(o_low, "AAPL", "2024-03-06")
    o_eq, _ = ss.build_overlay(att_table(2.0), dates(), pol_table())
    assert skipped(o_eq, "AAPL", "2024-03-06")


def test_chips_rule_uses_chips_rows_only_and_tariff_plus_chips_counts():
    o, _ = ss.build_overlay(att_table(), dates(), pol_table("tariff"))
    assert not skipped(o, "NVDA", "2024-05-13")
    o, _ = ss.build_overlay(att_table(), dates(), pol_table("tariff+chips"))
    assert skipped(o, "NVDA", "2024-05-13")


def test_overlay_with_a_rule_left_out_still_skips_for_the_others():
    o, used = ss.build_overlay(att_table(), dates(), None)
    assert used == ["page views", "earnings"]
    assert [type(x) for x in o.parts] == [asig.AttentionPause, ed.EarningsPause]
    assert skipped(o, "AAPL", "2024-03-06") and skipped(o, "MSFT", "2024-03-13")
    assert not skipped(o, "NVDA", "2024-05-13")
    o, used = ss.build_overlay(None, dates(), pol_table())
    assert used == ["earnings", "chips"]
    o, used = ss.build_overlay(att_table(), {}, pol_table())
    assert used == ["page views", "chips"]
    o, used = ss.build_overlay(att_table(), {"MSFT": np.array([], dtype="datetime64[D]")}, pol_table().iloc[0:0])
    assert used == ["page views"]


# ---- the run, with a stand-in for compare ----------------------------------------------------------------------

STARTS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]


def fake_result(gain=0.031, verdict="keep"):
    rows = [{"start": s, "plain_return": 0.10 + 0.01 * i, "signal_return": 0.10 + 0.01 * i + gain,
             "spy_return": 0.05, "plain_dip": -0.10, "signal_dip": -0.09, "plain_trades": 20, "signal_trades": 17,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": 6}
            for i, s in enumerate(STARTS)]
    return {"name": "stacked_signals", "verdict": verdict, "reason": "Made-up reason for the verdict.", "rows": rows}


def save_own(out, fname, gains):
    rows = [{"plain_return": 0.1, "signal_return": 0.1 + g} for g in gains]
    (out / fname).write_text(json.dumps({"rows": rows}))


OWN = {"attention_signal_2x.json": [0.01, 0.02, 0.03, 0.02, 0.02],                    # +2.0
       "earnings_days_v1_day_before_and_day_of.json": [0.024] * 5,                      # +2.4
       "policy_signal_chips.json": [0.007] * 5}                                         # +0.7


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(ss, "OUT_DIR", out)
    monkeypatch.setattr(st, "OUT_DIR", out)
    monkeypatch.setattr(ss, "ATTENTION_INPUT", out / "crowd_attention.csv")
    monkeypatch.setattr(ss, "POLICY_INPUT", out / "policy_news.csv")
    state = {"dates": dates()}
    monkeypatch.setattr(ss, "load_dates", lambda: state["dates"])
    monkeypatch.setattr(ed, "load_dates", lambda: state["dates"])
    calls = []
    cfg = {"gain": 0.031, "verdict": "keep"}

    def fake_compare(make_overlay, name, source="auto", years=None, out=None):
        calls.append({"make": make_overlay, "name": name, "source": source, "years": years, "overlay": make_overlay()})
        return fake_result(cfg["gain"], cfg["verdict"])

    monkeypatch.setattr(st, "compare", fake_compare)

    def put(att=True, pol=True, own=True):
        if att:
            (out / "crowd_attention.csv").write_text(
                ATT_HEADER + "AAPL,2024-03-04,900,2.5,2024-03-05\nAAPL,2024-03-05,100,0.5,2024-03-06\n")
        if pol:
            (out / "policy_news.csv").write_text(
                POL_HEADER + "Made-up,Rule,Commerce,2024-05-13,2024-05-10,https://example.test/x,chips,2024-00009\n")
        if own is True:
            for f, g in OWN.items():
                save_own(out, f, g)
        elif own:
            for f in own:
                save_own(out, f, OWN[f])

    def run(argv=None, **over):
        cfg.update(over)
        calls.clear()
        code = ss.main(argv if argv is not None else ["--source", "synthetic", "--years", "0.25"])
        assert code in (0, None)
        return (out / "stacked_signals.md").read_text(), capsys.readouterr().out

    return run, put, calls, out, state, cfg


def _paragraphs(md):
    found = []
    for block in re.split(r"\n\s*\n", md.strip()):
        text = "\n".join(ln for ln in block.splitlines() if not re.match(r"^#{1,6}\s", ln)).strip()
        if text:
            found.append(text)
    return found


def _sentences(text):
    return len(re.findall(r"[.!?](?:\s|$)", text.strip()))


def _num(text, x):
    """True when `text` shows x (in percentage points, 1 decimal) as its own number."""
    return re.search(rf"(?<![\d.]){re.escape(f'{x:.1f}')}(?!\d)", text) is not None


def _table_lines(md):
    return [ln for ln in md.splitlines() if ln.lstrip().startswith("|") and not re.match(r"^\|\s*(-|:)", ln.strip())
            and not re.match(r"^\|\s*\d{4}-\d\d-\d\d", ln)]


def _rule_line(md, key):
    found = [ln for ln in _table_lines(md) if KEYWORDS[key] in ln.lower()]
    assert len(found) == 1, (key, found)
    return found[0]


def _combined_line(md):
    found = [ln for ln in _table_lines(md) if re.search(r"combined|together|all three", ln.lower())]
    assert len(found) == 1, found
    return found[0]


def test_compare_is_called_once_with_a_fresh_chain_each_time(stage):
    run, put, calls, *_ = stage
    put()
    run(["--source", "synthetic", "--years", "0.25"])
    assert len(calls) == 1
    c = calls[0]
    assert "stacked_signals" in c["name"]
    assert c["source"] == "synthetic" and c["years"] == 0.25
    assert isinstance(c["overlay"], Chain)
    assert [type(x) for x in c["overlay"].parts] == [asig.AttentionPause, ed.EarningsPause, ps.PolicyPause]
    again = c["make"]()
    assert again is not c["overlay"] and again.parts[0] is not c["overlay"].parts[0]


def test_defaults_are_auto_and_no_years(stage):
    run, put, calls, *_ = stage
    put()
    run([])
    assert calls[0]["source"] == "auto" and calls[0]["years"] is None


def test_the_overlay_built_from_the_files_skips_as_the_inputs_say(stage):
    run, put, calls, *_ = stage
    put()
    run()
    o = calls[0]["overlay"]
    assert skipped(o, "AAPL", "2024-03-06")      # from the csv's 2.5x spike
    assert not skipped(o, "AAPL", "2024-03-08")  # the 0.5x row does not pause (and the 3-day pause has ended)
    assert skipped(o, "MSFT", "2024-03-13")      # from the made-up earnings dates
    assert skipped(o, "NVDA", "2024-05-13")      # from the policy csv
    assert not skipped(o, "NVDA", "2024-05-10")


def test_report_starts_with_a_two_sentence_beginner_summary(stage):
    run, put, *_ = stage
    put()
    md, _ = run()
    paras = _paragraphs(md)
    assert _sentences(paras[0]) == 2, paras[0]
    assert not paras[0].lstrip().startswith("|")
    before = md[:md.index(paras[0].splitlines()[0])]
    assert all(re.match(r"^\s*(#{1,6}\s.*)?$", ln) for ln in before.splitlines())
    s = paras[0].lower()
    for jargon in ("overlay", "chain", "walk-forward", "p-value", "sharpe", "threshold", "variant"):
        assert jargon not in s


def test_summary_says_beat_and_by_how_much(stage):
    run, put, *_ = stage
    put()
    md, _ = run(gain=0.031)
    s = _paragraphs(md)[0]
    assert re.search(r"\bbeat\b|\bahead\b|\bbetter\b|\bhigher\b|\bmore\b|\bhelped\b", s.lower()), s
    assert _num(s, 3.1), s


def test_summary_says_when_the_rules_together_did_not_beat_the_champion(stage):
    run, put, *_ = stage
    put()
    good, _ = run(gain=0.031)
    bad, _ = run(gain=-0.02, verdict="drop")
    s = _paragraphs(bad)[0]
    assert s != _paragraphs(good)[0]
    assert re.search(r"\bnot\b|\bworse\b|\bbehind\b|\bdidn.t\b|\blower\b|\bless\b|\bfell\b|\blost\b", s.lower()), s
    assert _num(s, 2.0), s


def test_verdict_line_follows_the_summary_and_matches(stage):
    run, put, *_ = stage
    put()
    for v in OUTCOMES:
        md, _ = run(verdict=v)
        lines = [ln for ln in md.splitlines() if "verdict" in ln.lower()]
        assert lines, md
        assert any(v in ln.lower() for ln in lines)
        assert md.lower().index("verdict") >= md.index(_paragraphs(md)[0])


def test_five_start_date_rows_with_both_returns(stage):
    run, put, *_ = stage
    put()
    md, _ = run()
    lines = md.splitlines()
    for i, s in enumerate(STARTS):
        found = [ln for ln in lines if re.match(rf"\|\s*{re.escape(s)}\b", ln)]
        assert len(found) == 1, s
        assert f"{(0.10 + 0.01 * i) * 100:.1f}%" in found[0]
        assert f"{(0.10 + 0.01 * i + 0.031) * 100:.1f}%" in found[0]
    assert len(START_DATES) == 5


def test_comparison_table_shows_each_rules_own_saved_result(stage):
    run, put, *_ = stage
    put()
    md, _ = run()
    assert _num(_rule_line(md, "page views"), 2.0)
    assert _num(_rule_line(md, "earnings"), 2.4)
    assert _num(_rule_line(md, "chips"), 0.7)
    assert _num(_combined_line(md), 3.1)
    assert "not run yet" not in md.lower()


def test_comparison_table_comes_after_the_start_date_rows(stage):
    run, put, *_ = stage
    put()
    md, _ = run()
    last_row = max(md.index(ln) for ln in md.splitlines() if re.match(r"\|\s*\d{4}-\d\d-\d\d", ln))
    assert md.index(_rule_line(md, "earnings")) > last_row
    assert md.index(_combined_line(md)) > last_row


def test_a_rule_with_no_saved_result_says_not_run_yet(stage):
    run, put, *_ = stage
    put(own=["attention_signal_2x.json", "earnings_days_v1_day_before_and_day_of.json"])
    md, _ = run()
    assert "not run yet" in _rule_line(md, "chips").lower()
    assert "not run yet" not in _rule_line(md, "earnings").lower()
    assert "not run yet" not in _rule_line(md, "page views").lower()
    assert _num(_rule_line(md, "earnings"), 2.4)


def test_no_saved_results_at_all_still_reports(stage):
    run, put, *_ = stage
    put(own=False)
    md, _ = run()
    for key in KEYWORDS:
        assert "not run yet" in _rule_line(md, key).lower()
    assert _num(_combined_line(md), 3.1)


def _last_sentence_para(md, word):
    hits = [p for p in _paragraphs(md) if re.search(word, p, re.I) and not p.lstrip().startswith("|")
            and p is not _paragraphs(md)[0]]
    return hits


def test_overlap_sentence_when_the_gains_did_not_add_up(stage):
    run, put, *_ = stage
    put()
    md, _ = run(gain=0.031)          # own changes sum to 5.1, combined is 3.1
    hits = _last_sentence_para(md, r"overlap")
    assert hits, "one everyday sentence on whether the gains added up or overlapped"
    assert _sentences(hits[-1]) == 1, hits[-1]
    assert md.index(hits[-1]) > md.index(_combined_line(md))


def test_added_up_sentence_when_the_gains_were_at_least_the_sum(stage):
    run, put, *_ = stage
    put()
    md, _ = run(gain=0.08)           # 8.0 against a sum of 5.1
    hits = _last_sentence_para(md, r"\badd")
    assert hits
    assert _sentences(hits[-1]) == 1, hits[-1]
    assert not re.search(r"overlap", hits[-1], re.I)
    assert md.index(hits[-1]) > md.index(_combined_line(md))


def test_report_names_the_rules_that_were_used(stage):
    run, put, *_ = stage
    put()
    md, _ = run()
    used = [ln for ln in md.splitlines() if re.search(r"\bused\b|\bincluded\b|\bswitched on\b", ln.lower())]
    assert used, "the report says which rules were used"
    joined = " ".join(used).lower()
    for kw in KEYWORDS.values():
        assert kw in joined
    assert not [ln for ln in md.splitlines() if "left out" in ln.lower() and any(k in ln.lower() for k in KEYWORDS.values())]


# ---- a missing input file (acceptance 3) ------------------------------------------------------------------------

def _left_out_lines(md):
    return [ln for ln in md.splitlines() if "left out" in ln.lower()]


@pytest.mark.parametrize("missing,key,others", [
    ("att", "page views", ("earnings", "chips")),
    ("pol", "chips", ("page views", "earnings")),
    ("earn", "earnings", ("page views", "chips")),
])
def test_one_missing_input_still_runs_and_the_report_names_it(stage, missing, key, others):
    run, put, calls, out, state, _ = stage
    put(att=missing != "att", pol=missing != "pol")
    if missing == "earn":
        state["dates"] = {}
    md, _ = run()
    assert len(calls) == 1
    parts = [type(x) for x in calls[0]["overlay"].parts]
    expect = {"page views": asig.AttentionPause, "earnings": ed.EarningsPause, "chips": ps.PolicyPause}
    assert len(parts) == 2 and expect[key] not in parts
    lines = _left_out_lines(md)
    assert lines, md
    hit = [ln for ln in lines if KEYWORDS[key] in ln.lower()]
    assert hit, lines
    assert not any(KEYWORDS[o] in ln.lower() for ln in hit for o in others)
    assert _paragraphs(md)[0] and _sentences(_paragraphs(md)[0]) == 2
    assert len([ln for ln in md.splitlines() if re.match(r"\|\s*\d{4}-\d\d-\d\d", ln)]) == 5


def test_header_only_and_empty_files_count_as_missing(stage):
    run, put, calls, out, state, _ = stage
    put()
    (out / "crowd_attention.csv").write_text(ATT_HEADER)
    (out / "policy_news.csv").write_text("")
    md, _ = run()
    assert [type(x) for x in calls[0]["overlay"].parts] == [ed.EarningsPause]
    left = " ".join(_left_out_lines(md)).lower()
    assert "page view" in left and "chips" in left


def test_dates_that_are_all_empty_lists_count_as_missing(stage):
    run, put, calls, out, state, _ = stage
    put()
    state["dates"] = {"AAPL": np.array([], dtype="datetime64[D]"), "MSFT": []}
    md, _ = run()
    assert ed.EarningsPause not in [type(x) for x in calls[0]["overlay"].parts]
    assert any("earnings" in ln.lower() for ln in _left_out_lines(md))


def test_the_missing_rules_own_saved_result_does_not_change_the_run(stage):
    run, put, calls, out, state, _ = stage
    put(att=False)               # its saved 2x result exists, but there is no input to build the rule from
    md, _ = run()
    assert asig.AttentionPause not in [type(x) for x in calls[0]["overlay"].parts]
    assert any("page view" in ln.lower() for ln in _left_out_lines(md))


def test_nothing_to_test_at_all_writes_a_plain_report_and_runs_nothing(stage):
    run, put, calls, out, state, _ = stage
    state["dates"] = {}
    md, _ = run()
    assert calls == []
    assert md.strip() and "Traceback" not in md
    low = md.lower()
    assert "page view" in low and "earnings" in low and "chips" in low


def test_report_is_rewritten_not_appended(stage):
    run, put, *_ = stage
    put()
    run()
    md, _ = run()
    assert md.count(f"| {STARTS[0]}") == 1


# ---- the real with-and-without test on made-up prices (acceptance 2) ---------------------------------------------

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("stacked_signals")
    today = pd.Timestamp.today().normalize()
    # made-up views: every ticker spikes about every 3 weeks over the last 2 years, published the next day
    rows = []
    for t in ("AAPL", "MSFT", "NVDA", "AMD", "TSLA"):
        for k in range(1, 30):
            d = today - pd.Timedelta(days=21 * k)
            rows.append(f"{t},{d.date()},1000,2.5,{(d + pd.Timedelta(days=1)).date()}")
    (out / "crowd_attention.csv").write_text(ATT_HEADER + "\n".join(rows) + "\n")
    pol = []
    for k in range(1, 20):
        d = today - pd.Timedelta(days=30 * k)
        pol.append(f"Made-up,Rule,Commerce,{d.date()},{d.date()},https://example.test/{k},chips,2024-{k:05d}")
    (out / "policy_news.csv").write_text(POL_HEADER + "\n".join(pol) + "\n")
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    for mod in (ss, st):
        mp.setattr(mod, "OUT_DIR", out)
    mp.setattr(ss, "ATTENTION_INPUT", out / "crowd_attention.csv")
    mp.setattr(ss, "POLICY_INPUT", out / "policy_news.csv")
    made_up = {"AAPL": np.array([str((today - pd.Timedelta(days=40 * k)).date()) for k in range(1, 12)],
                                dtype="datetime64[D]")}
    mp.setattr(ss, "load_dates", lambda: made_up)
    results = []
    real = st.compare

    def spy(*a, **kw):
        r = real(*a, **kw)
        results.append(r)
        return r

    mp.setattr(st, "compare", spy)
    try:
        code = ss.main(["--source", "synthetic", "--years", "0.25"])
    finally:
        mp.undo()
    assert code in (0, None)
    return out, results


def test_synthetic_run_writes_a_verdict_and_five_start_date_rows(real_run):
    out, results = real_run
    assert len(results) == 1 and len(results[0]["rows"]) == 5
    assert results[0]["verdict"] in OUTCOMES
    md = (out / "stacked_signals.md").read_text()
    lines = md.splitlines()
    assert any("verdict" in ln.lower() and results[0]["verdict"] in ln.lower() for ln in lines)
    for row in results[0]["rows"]:
        assert any(re.match(rf"\|\s*{re.escape(str(row['start']))}\b", ln) for ln in lines), row["start"]
    assert _sentences(_paragraphs(md)[0]) == 2
    assert not _left_out_lines(md) or all(
        not any(k in ln.lower() for k in KEYWORDS.values()) for ln in _left_out_lines(md))


def test_synthetic_run_comparison_table_says_not_run_yet_without_saved_files(real_run):
    out, _ = real_run
    md = (out / "stacked_signals.md").read_text()
    for key in KEYWORDS:
        assert "not run yet" in _rule_line(md, key).lower()
    assert _combined_line(md)
