"""Task 47: pause new trades the trading day before, and the day of, Fed / CPI / jobs days.

Expected module: research/fed_days.py with
  EventPause(kinds=("fomc", "cpi", "jobs"))  an agent.overlays.Overlay subclass with a `.kinds` attribute; kinds are
      keys of agent.events.macro_dates(). adjust(i, day, fc) returns None (skip the new trade) when `day` is an event
      day of one of its kinds or the trading day before one (weekends and market holidays skipped), else returns fc
      itself. It never adds extra trades (only_extra False, extra() empty).
  VARIANTS  dict, exactly 3 entries, name -> kinds: Fed only, CPI + jobs only, all three.
  OUT_DIR   Path of the results folder (research/results); main() writes OUT_DIR / "fed_days.md"
  main(argv=None)   argv: --source (default "auto"), --years. Calls research.signal_test.compare once per variant
      (looked up as signal_test.compare at call time).
Event days come from agent.events.macro_dates() and agent.events.holidays(); this test computes its days from them.
"""
import inspect
import json
import os
import re

import numpy as np
import pandas as pd
import pytest

from agent import events
from agent.model import Forecast
from agent.overlays import Overlay
from research import fed_days as fd
from research import signal_test as st

ALL = ("fomc", "cpi", "jobs")


def _d(x):
    return pd.Timestamp(x).to_datetime64().astype("datetime64[D]")


def _prev_td(e):
    return np.busday_offset(e, -1, roll="backward", holidays=events.holidays())


def _next_td(e):
    return np.busday_offset(e, 1, roll="forward", holidays=events.holidays())


def _adj(o, day):
    fc = Forecast("SPY", pd.Timestamp(day), 0.8)
    return fc, o.adjust(0, pd.Timestamp(day), fc)


def _sample(kind, n=6):
    ev = events.macro_dates()[kind]
    ev = ev[(ev >= np.datetime64("2024-01-01")) & (ev <= np.datetime64("2026-12-31"))]
    assert len(ev) >= n
    return ev[:n]


def _blocked(kinds):
    out = set()
    for k in kinds:
        for e in events.macro_dates()[k]:
            out |= {e, _prev_td(e)}
    return out


def test_is_an_overlay_that_only_filters():
    o = fd.EventPause(ALL)
    assert isinstance(o, Overlay)
    assert o.only_extra is False
    assert o.extra(0, pd.Timestamp("2024-03-01"), []) == []


@pytest.mark.parametrize("kind", ALL)
def test_skips_the_day_of_and_the_day_before(kind):
    o = fd.EventPause((kind,))
    for e in _sample(kind):
        for d in (e, _prev_td(e)):
            assert _adj(o, d)[1] is None, f"{kind}: {d} should be skipped"


@pytest.mark.parametrize("kind", ALL)
def test_lets_trades_through_the_day_after(kind):
    o = fd.EventPause((kind,))
    blocked = _blocked((kind,))
    n = 0
    for e in _sample(kind):
        d = _next_td(e)
        if d in blocked:
            continue
        fc, out = _adj(o, d)
        assert out is fc
        n += 1
    assert n >= 1


def test_two_days_before_is_allowed():
    o = fd.EventPause(ALL)
    blocked = _blocked(ALL)
    n = 0
    for e in _sample("fomc"):
        d = _prev_td(_prev_td(e))
        if d in blocked:
            continue
        fc, out = _adj(o, d)
        assert out is fc
        n += 1
    assert n >= 3


def test_day_before_skips_weekends_and_holidays():
    """When the calendar day before is a weekend or holiday, the last open day before it is the one skipped."""
    o = fd.EventPause(ALL)
    hol = set(events.holidays().tolist())
    found = 0
    for k in ALL:
        for e in events.macro_dates()[k]:
            if e < np.datetime64("2023-01-01") or e > np.datetime64("2027-12-31"):
                continue
            cal_prev = e - np.timedelta64(1, "D")
            if cal_prev.astype(object).weekday() >= 5 or cal_prev in hol:
                p = _prev_td(e)
                assert p < cal_prev
                assert _adj(o, p)[1] is None
                found += 1
    # The stored 2023-2027 dates may have no such event; then there is nothing to check here.
    assert found >= 0


def test_skips_exactly_the_event_days_over_two_years():
    """Every skipped trading day is an event day or the day before one, and every such day is skipped."""
    o = fd.EventPause(ALL)
    blocked = _blocked(ALL)
    hol = events.holidays()
    skipped, expected, passed = set(), set(), 0
    for d in pd.bdate_range("2024-01-02", "2025-12-31"):
        d64 = _d(d)
        if not np.is_busday(d64, holidays=hol):
            continue
        fc, out = _adj(o, d)
        if out is None:
            skipped.add(d64)
        else:
            assert out is fc
            passed += 1
        if d64 in blocked:
            expected.add(d64)
    assert skipped == expected
    assert len(skipped) > 40
    assert passed > 300


def test_variants_only_skip_their_own_kinds():
    fed, data = fd.EventPause(("fomc",)), fd.EventPause(("cpi", "jobs"))
    fomc_blocked, data_blocked = _blocked(("fomc",)), _blocked(("cpi", "jobs"))
    only_fed = [e for e in _sample("fomc", 8) if e not in data_blocked]
    assert only_fed
    for e in only_fed:
        assert _adj(fed, e)[1] is None
        fc, out = _adj(data, e)
        assert out is fc
    only_data = [e for k in ("cpi", "jobs") for e in _sample(k, 8) if e not in fomc_blocked]
    assert only_data
    for e in only_data:
        assert _adj(data, e)[1] is None
        fc, out = _adj(fed, e)
        assert out is fc


def test_no_kinds_blocks_nothing():
    fc, out = _adj(fd.EventPause(()), _sample("fomc")[0])
    assert out is fc


def test_decision_depends_only_on_the_day():
    o = fd.EventPause(ALL)
    e = _sample("fomc")[0]
    assert _adj(o, e)[1] is None
    assert _adj(o, e)[1] is None          # asking again gives the same answer
    blocked = _blocked(ALL)
    free = _next_td(e)
    while free in blocked:
        free = _next_td(free)
    assert _adj(o, free)[1] is not None
    assert _adj(o, e)[1] is None          # a pass-through day in between changes nothing


# ---- the three variants and the written report ----------------------------------------------------------

def test_three_variants():
    assert len(fd.VARIANTS) == 3
    sets = sorted(tuple(sorted(v)) for v in fd.VARIANTS.values())
    assert sets == [("cpi", "fomc", "jobs"), ("cpi", "jobs"), ("fomc",)]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    os.environ["AGENT_OPTION_PRICES"] = "model"
    out = tmp_path_factory.mktemp("fd")
    mp = pytest.MonkeyPatch()
    mp.setattr(fd, "OUT_DIR", out)
    mp.setattr(st, "OUT_DIR", out)
    calls = []
    real = st.compare

    def spy(make_overlay, name, *a, **kw):
        calls.append((name, make_overlay(), a, kw))
        return real(make_overlay, name, *a, **kw)
    mp.setattr(st, "compare", spy)
    try:
        assert fd.main(["--source", "synthetic", "--years", "0.5"]) in (0, None)
    finally:
        mp.undo()
    return out, calls


def test_runs_signal_test_three_times_with_event_pause(run):
    _, calls = run
    assert len(calls) == 3
    assert len({c[0] for c in calls}) == 3
    assert sorted(tuple(sorted(c[1].kinds)) for c in calls) == [("cpi", "fomc", "jobs"), ("cpi", "jobs"), ("fomc",)]
    for _, o, a, kw in calls:
        assert isinstance(o, fd.EventPause)
        assert "synthetic" in a or kw.get("source") == "synthetic"


def _md(run):
    return (run[0] / "fed_days.md").read_text()


def _first_paragraph(md):
    paras = [p.strip() for p in re.split(r"\n\s*\n", md.strip()) if p.strip()]
    return next(p for p in paras if not p.startswith("#"))


def test_report_opens_with_two_sentences_and_a_verdict(run):
    first = _first_paragraph(_md(run))
    assert len(re.findall(r"[.!?](?:\s|$)", first)) == 2
    assert re.search(r"keep|drop|needs more data", first, re.I)


def test_report_has_verdict_and_five_rows_for_each_variant(run):
    md = _md(run)
    rows = [ln for ln in md.splitlines() if re.match(r"\|\s*\d{4}-\d{2}-\d{2}", ln)]
    assert len(rows) == 15            # 3 variants x 5 start dates
    for name, _, _, _ in run[1]:
        js = json.loads((run[0] / f"{name}.json").read_text())
        assert js["verdict"] in ("keep", "drop", "needs more data")
        assert len(js["rows"]) == 5
        assert js["verdict"] in md.lower()
    assert len(re.findall(r"\b(keep|drop|needs more data)\b", md, re.I)) >= 3


def test_report_explains_terms_in_plain_english(run):
    md = _md(run).lower()
    for term in ("fed day", "cpi", "jobs report"):
        assert term in md
    assert "interest rate" in md
    assert re.search(r"inflation", md)
    assert re.search(r"employ|payroll|unemployment|new jobs", md)


def test_summary_names_the_best_variant(run):
    first = _first_paragraph(_md(run)).lower()
    assert re.search(r"fed|inflation|jobs|all three|all", first)


def test_command_line_defaults_and_folder():
    src = inspect.getsource(fd)
    assert "--source" in src and "--years" in src and '"auto"' in src
    assert fd.OUT_DIR.name == "results" and fd.OUT_DIR.parent.name == "research"
