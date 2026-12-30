"""Task 50: how early simple warnings notice a jumpy quarter. Expected module: research/jumpy_warning.py

Assumed interface (see .pipeline/questions.md):
    WARNINGS = ("fast_moves", "slide", "not_quiet")
    warning_flags(close: pd.Series) -> pd.DataFrame   bool columns = WARNINGS, same index as close, True = warning on
        fast_moves: 20-day daily-move volatility * sqrt(252) > quarter_blocks.JUMPY_VOL (15%)
        slide:      close more than 5% below the highest close of the last 60 days (60-day window incl. today)
        not_quiet:  ~agent.regimes.quiet_flags(close)
        Days without enough history never trigger fast_moves or slide.
    build(close, out_md, out_json) -> dict   (writes both files, returns the JSON content)
        JSON: {"quarters": [{"quarter": "2024Q1", "kind": ..., "info_only": bool,
                             "warnings": {name: {"first_day": int|None, "false_alarm_days": int|None}}}]}
        One entry per quarter from 2019Q1 on (info_only True before 2024). first_day (1 = the quarter's first
        trading day) is set only for jumpy quarters (None if it never fired); false_alarm_days (count of days it
        was on) is set only for smooth/flat quarters; the other field is None.
    main(argv) -> int with --source, --years, --out-md, --out-json.
"""
import json
import re
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from agent import quarter_blocks as qb
from agent.regimes import quiet_flags
from research import jumpy_warning as jw

NAMES = ("fast_moves", "slide", "not_quiet")
_TMP = []


def _tmp(name):
    if not _TMP:
        _TMP.append(Path(tempfile.mkdtemp()))
    return _TMP[0] / name


def _walk(start="2018-01-02", end="2024-09-30", seed=3, vol=0.012):
    idx = pd.bdate_range(start, end)
    r = np.random.default_rng(seed).normal(0.0003, vol, len(idx))
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx)


def _calm_then_crash():
    idx = pd.bdate_range("2023-01-02", "2024-06-28")
    crash = pd.Timestamp("2024-05-15")
    r = pd.Series(np.where(np.arange(len(idx)) % 2 == 0, 0.0015, 0.0005), index=idx)
    r[crash] = -0.05
    r[crash + pd.offsets.BDay(1)] = -0.05
    r[crash + pd.offsets.BDay(2)] = -0.05
    return pd.Series(100 * np.exp(np.log1p(r).cumsum()), index=idx), crash


def _spy_all_kinds():
    """2018-2024Q3: jumpy, smooth and flat quarters mixed, with a long run-in before 2019."""
    idx = pd.bdate_range("2018-01-02", "2024-09-30")
    rng = np.random.default_rng(11)
    r = np.empty(len(idx))
    qtr = idx.to_period("Q")
    for i, q in enumerate(sorted(set(qtr))):
        m = np.asarray(qtr == q)
        n = m.sum()
        mode = i % 3
        if mode == 0:
            r[m] = rng.normal(0.0, 0.02, n)           # jumpy
        elif mode == 1:
            r[m] = 0.0009 + rng.normal(0, 0.002, n)   # smooth climb
        else:
            r[m] = rng.normal(0.0, 0.0015, n)         # flat-ish
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx)


def test_flags_shape_and_names():
    c = _walk()
    f = jw.warning_flags(c)
    assert tuple(jw.WARNINGS) == NAMES
    assert list(f.columns) == list(NAMES)
    assert f.index.equals(c.index)
    assert all(f[n].dtype == bool for n in NAMES)


def test_flags_match_the_stated_rules():
    c = _walk()
    f = jw.warning_flags(c)
    vol = c.pct_change().rolling(20).std() * np.sqrt(252)
    assert (f["fast_moves"] == (vol > qb.JUMPY_VOL)).all()
    dd = c / c.rolling(60).max() - 1
    assert (f["slide"] == (dd < -0.05)).all()
    assert (f["not_quiet"] == ~quiet_flags(c)).all()
    # both kinds of day occur, so the checks above are not trivial
    assert f["fast_moves"].any() and (~f["fast_moves"]).any()
    assert f["slide"].any() and (~f["slide"]).any()


def test_slide_boundary():
    idx = pd.bdate_range("2023-01-02", periods=100)
    c = pd.Series(100.0, index=idx)
    c.iloc[80] = 95.5   # 4.5% below the high: no warning
    c.iloc[90] = 94.0   # 6% below: warning
    f = jw.warning_flags(c)
    assert not f["slide"].iloc[80]
    assert f["slide"].iloc[90]


def test_no_warning_without_enough_history():
    idx = pd.bdate_range("2023-01-02", periods=15)
    c = pd.Series([100, 90, 110, 80, 120, 70, 130, 60, 140, 50, 150, 40, 160, 30, 170.0], index=idx)
    f = jw.warning_flags(c)
    assert not f["fast_moves"].any()
    assert not f["slide"].any()


def test_each_warning_uses_only_closes_up_to_that_day():
    c = _walk()
    full = jw.warning_flags(c)
    for k in (70, 130, 400, 900, len(c) - 1):
        pd.testing.assert_frame_equal(jw.warning_flags(c.iloc[:k]), full.iloc[:k])
    d = c.copy()
    d.iloc[600:] *= 0.5   # changing later prices never changes an earlier warning
    pd.testing.assert_frame_equal(jw.warning_flags(d).iloc[:600], full.iloc[:600])


def test_calm_then_crash_fires_after_not_before():
    c, crash = _calm_then_crash()
    f = jw.warning_flags(c)
    before = f[f.index < crash].iloc[60:]
    assert len(before) > 100
    assert not before.any().any(), "a warning fired during the calm stretch"
    after = f[(f.index >= crash) & (f.index <= crash + pd.offsets.BDay(3))]
    for n in NAMES:
        assert after[n].any(), f"{n} never fired after the crash began"
    assert f.loc[crash + pd.offsets.BDay(3)].all()


def test_report_first_day_in_a_crash_quarter():
    c, crash = _calm_then_crash()
    d = jw.build(c, out_md=_tmp("a.md"), out_json=_tmp("a.json"))
    by = {q["quarter"]: q for q in d["quarters"]}
    q2 = by["2024Q2"]
    assert q2["kind"] == "jumpy" and q2["info_only"] is False
    days = c[(c.index >= "2024-04-01") & (c.index <= "2024-06-30")].index
    crash_day = list(days).index(crash) + 1
    for n in NAMES:
        w = q2["warnings"][n]
        assert w["false_alarm_days"] is None
        assert w["first_day"] is not None
        assert crash_day <= w["first_day"] <= crash_day + 3
    q1 = by["2024Q1"]
    assert q1["kind"] != "jumpy"
    for n in NAMES:
        assert q1["warnings"][n]["first_day"] is None
        assert q1["warnings"][n]["false_alarm_days"] == 0


def test_build_against_independent_computation():
    c = _spy_all_kinds()
    d = jw.build(c, out_md=_tmp("b.md"), out_json=_tmp("b.json"))
    flags = jw.warning_flags(c)
    qs = d["quarters"]
    assert [q["quarter"] for q in qs] == [str(p) for p in pd.period_range("2019Q1", "2024Q3", freq="Q")]
    kinds = set()
    for q in qs:
        p = pd.Period(q["quarter"], freq="Q")
        want = qb.kind(c, p)["kind"]
        kinds.add(want)
        assert q["kind"] == want
        assert q["info_only"] == (p.year < 2024)
        inside = flags[(flags.index >= p.start_time) & (flags.index <= p.end_time)]
        for n in NAMES:
            w = q["warnings"][n]
            on = inside[n].to_numpy()
            if want == "jumpy":
                assert w["false_alarm_days"] is None
                assert w["first_day"] == (int(np.argmax(on)) + 1 if on.any() else None)
            else:
                assert w["first_day"] is None
                assert w["false_alarm_days"] == int(on.sum())
    assert "jumpy" in kinds and len(kinds) >= 2


def test_later_prices_do_not_change_earlier_quarters():
    c = _spy_all_kinds()
    full = jw.build(c, out_md=_tmp("c1.md"), out_json=_tmp("c1.json"))
    cut = jw.build(c[c.index <= "2024-06-30"], out_md=_tmp("c2.md"), out_json=_tmp("c2.json"))
    a = {q["quarter"]: q for q in full["quarters"]}
    b = {q["quarter"]: q for q in cut["quarters"]}
    assert "2024Q1" in b
    for k in b:
        assert a[k] == b[k], k


def test_markdown_report():
    c = _spy_all_kinds()
    d = jw.build(c, out_md=_tmp("d.md"), out_json=_tmp("d.json"))
    md = _tmp("d.md").read_text()
    for q in ("2024Q1", "2024Q2", "2024Q3"):
        rows = [ln for ln in md.splitlines() if ln.startswith("|") and q in ln]
        assert len(rows) == 1, q
        kind = next(x["kind"] for x in d["quarters"] if x["quarter"] == q)
        assert kind in rows[0]
    assert not any(ln.startswith("|") and "2024Q4" in ln for ln in md.splitlines())
    low = md.lower()
    assert "information only" in low and "2019" in md and "2023" in md
    for word in ("20 days", "15%", "5%", "60 days", "quiet"):
        assert word in low, word
    # opens with a two-sentence plain-English summary (first paragraph after the title)
    paras = [p.strip() for p in re.split(r"\n\s*\n", md) if p.strip()]
    summary = [p for p in paras if not p.startswith("#")][0]
    assert not summary.startswith("|")
    assert len(re.split(r"(?<=[.!?])\s+", summary)) == 2
    assert "false alarm" in summary.lower() and "fast" in summary.lower()
    assert json.loads(_tmp("d.json").read_text())["quarters"] == json.loads(json.dumps(d["quarters"]))


def test_duplicate_and_unsorted_rows():
    c = _spy_all_kinds()
    messy = pd.concat([c, c.iloc[100:110]]).sample(frac=1, random_state=1)
    a = jw.build(messy, out_md=_tmp("e1.md"), out_json=_tmp("e1.json"))
    b = jw.build(c, out_md=_tmp("e2.md"), out_json=_tmp("e2.json"))
    assert a["quarters"] == b["quarters"]


def test_empty_and_short_input():
    d = jw.build(pd.Series(dtype=float), out_md=_tmp("f.md"), out_json=_tmp("f.json"))
    assert d["quarters"] == []
    assert _tmp("f.md").exists() and _tmp("f.json").exists()
    short = pd.Series([100.0, 101.0], index=pd.bdate_range("2024-01-02", periods=2))
    assert jw.build(short, out_md=_tmp("g.md"), out_json=_tmp("g.json"))["quarters"] == []


def test_main_runs_offline_on_synthetic_prices():
    md, js = _tmp("h.md"), _tmp("h.json")
    # synthetic prices end today, so count the years back from today or 2019Q1 drops out as time passes
    years = str(date.today().year - 2016)
    rc = jw.main(["--source", "synthetic", "--years", years, "--out-md", str(md), "--out-json", str(js)])
    assert rc == 0
    labels = [q["quarter"] for q in json.loads(js.read_text())["quarters"]]
    assert "2024Q1" in labels and "2019Q1" in labels
    assert "information only" in md.read_text().lower()
