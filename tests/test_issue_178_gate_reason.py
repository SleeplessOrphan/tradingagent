"""Task 178: the promotion-check report names the real reason a rule failed.

Expected module: research/attention_gate.py
  build_report(res, title=<default TITLE>, description=<default page-view text>, candidate_file=<default
  "attention_gate_candidate.py">)
  The summary is the first paragraph after the title line (text between blank lines).
  "Today's champion" is read from research.attention_gate.CHAMPION_JSON (its "model_key"); tests point it at a
  temporary file.
Uses the real settings: IMPROVE.gate_margin (0.002 = 0.2 points) and the result's verdict.min_pass.
"""
from __future__ import annotations

import json

import pytest

from agent.config import IMPROVE
from research import attention_gate as ag

OLD = "c714_re_enable_spy_via_deflow_c"
NEW = "c806_dynamic_0_505_hurdle_durin"


def start(i, passed=True):
    pr = {"trades_in_real_period": 100, "trades_real_priced": 95}
    return {"offset": i, "passed": passed, "failed": [] if passed else ["beats_by_margin"],
            "period": [f"2024-01-0{i + 2}", "2026-11-30"],
            "challenger": {"total_return": 0.5, "max_drawdown": -0.2},
            "champion": {"total_return": 0.4, "max_drawdown": -0.25},
            "challenger_pricing": pr, "champion_pricing": pr}


def result(passed_n, avg, champion=OLD, passed=False, min_pass=3):
    return {"champion": champion,
            "verdict": {"starts": 5, "passed_starts": passed_n, "avg_delta": avg, "min_pass": min_pass,
                        "passed": passed},
            "starts": [start(i, i < passed_n) for i in range(5)]}


@pytest.fixture(autouse=True)
def today(tmp_path, monkeypatch):
    cj = tmp_path / "champion.json"
    cj.write_text(json.dumps({"model_key": OLD}))
    monkeypatch.setattr(ag, "CHAMPION_JSON", cj)
    return cj


def summary(text):
    return text.split("\n\n")[1]


def test_margin_is_the_real_one():
    assert IMPROVE.gate_margin == 0.002


def test_three_of_five_small_lead_says_lead_too_small():
    s = summary(ag.build_report(result(3, 0.0018))).lower()
    assert "lead" in s and "small" in s
    assert "0.18" in s and "0.2 " in s + " "
    assert "only 3 of 5" not in s
    assert "at least 3 of 5" not in s
    assert "too few start dates" not in s


def test_two_of_five_big_lead_says_too_few_dates():
    s = summary(ag.build_report(result(2, 0.01))).lower()
    assert "too few start dates" in s
    assert "2 of 5" in s and "3" in s
    assert "too small" not in s


def test_two_of_five_and_small_lead_says_both():
    s = summary(ag.build_report(result(2, 0.0005))).lower()
    assert "too few start dates" in s
    assert "small" in s and "0.05" in s


def test_min_pass_is_read_from_verdict():
    s = summary(ag.build_report(result(3, 0.01, min_pass=4))).lower()
    assert "too few start dates" in s
    assert "3 of 5" in s and "4" in s


def test_lead_exactly_at_margin_is_not_too_small():
    s = summary(ag.build_report(result(2, 0.002))).lower()
    assert "too few start dates" in s
    assert "too small" not in s


def test_passed_summary_unchanged():
    s = summary(ag.build_report(result(4, 0.01, passed=True)))
    assert s == ("The page-view rule passed the official promotion check, winning from 4 of 5 start dates. "
                 "It still needs Kirsten's decision before it could become the champion.")


def test_missing_avg_delta_does_not_crash():
    res = result(3, None)
    res["verdict"].pop("avg_delta")
    assert "failed" in summary(ag.build_report(res)).lower()


def test_names_champion_and_same_as_today():
    t = ag.build_report(result(3, 0.0018))
    assert OLD in t
    assert "no longer" not in t.lower()


def test_says_when_champion_is_not_todays(today):
    today.write_text(json.dumps({"model_key": NEW}))
    t = ag.build_report(result(3, 0.0018))
    assert OLD in t and "no longer" in t.lower()
    assert NEW in t


def test_custom_title_description_file():
    t = ag.build_report(result(3, 0.0018), title="# The earnings rule check",
                        description="skips new trades on earnings day", candidate_file="earn_candidate.py")
    assert t.split("\n")[0].lstrip("# ") == "The earnings rule check"
    assert "skips new trades on earnings day" in t
    assert "earn_candidate.py" in t
    assert "attention_gate_candidate.py" not in t
    assert "page-view" not in t and "page view" not in t.lower() and "Wikipedia" not in t


def test_default_wording_and_table_unchanged():
    t = ag.build_report(result(3, 0.0018))
    lines = t.split("\n")
    assert lines[0] == "# The Wikipedia page-view rule through the official promotion check"
    assert "The candidate file is saved next to this report as `attention_gate_candidate.py` so it can be read." in t
    assert ("(the champion that skips new trades for 3 trading days after a stock's Wikipedia page views reach "
            "2 times the usual)") in t
    assert "Nothing was promoted: the champion is unchanged" in t
    assert ("| Start date | Champion return | Candidate return | Champion worst dip | Candidate worst dip | "
            "Champion real-priced | Candidate real-priced | Result |") in t
    assert "| 2024-01-02 | 40.0% | 50.0% | 25.0% | 20.0% | 95.0% | 95.0% | passed |" in t
    assert ("| 2024-01-05 | 40.0% | 50.0% | 25.0% | 20.0% | 95.0% | 95.0% | "
            "failed: it did not beat the champion by enough |") in t
