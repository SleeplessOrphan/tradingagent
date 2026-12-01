"""Task 157: does a big overnight move in Europe give the champion an edge?

Expected module: research/europe_signal.py (run as `python -m research.europe_signal`) with
  OUT_DIR   Path of the results folder. main() writes OUT_DIR/"europe_gaps.csv" and OUT_DIR/"europe_signal.md".
            Tests point it (and research.signal_test.OUT_DIR) at a temporary folder.
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Constructor: (gaps, skip)
            gaps  a pandas DataFrame with columns `date` (real dates or "YYYY-MM-DD" strings, as read back from
                  the csv) and `europe_gap` (a float, may be NaN). Rows may be unsorted or duplicated.
            skip  "call" (variant 1: skip new calls on big-up days) or "put" (variant 2: skip new puts on
                  big-down days).
            adjust(i, day, fc): `day` is the morning the new trade would open. ONLY the Europe gap dated `day`
            itself is looked at (it is public before the US opens on that day). It is compared with the
            europe_gap values of the 250 rows dated strictly BEFORE `day` (NaN ignored); nothing dated on or
            after `day` is ever used. Big-up = the gap is in the top 10% of those 250 earlier gaps (above their
            90th percentile), big-down = in the bottom 10%. No earlier rows at all, a missing day or a NaN gap
            never trips. A call is a forecast with p_up >= 0.5, a put has p_up < 0.5. Skipped means adjust
            returns None, otherwise the forecast unchanged. only_extra is False, extra() is empty, nothing is
            closed early, and the answer does not depend on the order the days are asked in.
  main(argv=None)  argv: --source (default "auto"), --years. It gets the download by calling
            research.world_markets._download and research.world_markets.build_table, looked up on the
            world_markets module at call time (tests replace them there). It writes the csv (columns `date`,
            `europe_gap`; the rows with a gap that it used), calls research.signal_test.compare (looked up as
            signal_test.compare at call time) once per variant with a zero-argument callable that builds a fresh
            overlay and a different name per variant, then writes the report: a title, then a two-sentence
            beginner summary naming the best variant and its verdict, one everyday sentence containing
            "opening gap", how many big-up and big-down days were found since January 2024 (lines that say
            "January 2024", "big-up" / "big-down" and the number), then per variant a heading (the one with
            "call" and no "put" for variant 1, "put" and no "call" for variant 2), its rule (what is measured,
            the threshold 10%, what happens when it trips), a line with "verdict" followed by keep / drop /
            needs more data, and its 5 start-date rows ("| <start date>").
            A failed download (it raises, returns nothing, or has no Europe data): the report says so plainly
            (mentions the download), the verdict is "needs more data", the summary is still two sentences, compare
            is not called, nothing crashes and main returns 0.
The tests build every table themselves (made-up numbers); no saved sample is used.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent.model import Forecast
from agent.overlays import Overlay
from research import europe_signal as es      # expected module: research/europe_signal.py
from research import signal_test as st
from research import world_markets as wm
from research.multi_start import START_DATES

OUTCOMES = ("keep", "drop", "needs more data")
PUT, CALL = 0.2, 0.8


def _cls():
    found = [c for c in vars(es).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == es.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/europe_signal.py, found {found}"
    return found[0]


# ---- made-up gap tables ---------------------------------------------------------------------------------------

def _calm(n):
    """Alternating signs, shrinking size: every new value sits in the middle of the ones before it (never a top
    or bottom 10% day), so only the values a test sets by hand are unusual."""
    k = np.arange(n)
    return ((-1.0) ** k) * 0.003 * (1 - k / (2.0 * n))


def _table(n=400, start="2023-01-02", set_=None):
    dates = pd.bdate_range(start, periods=n)
    v = _calm(n)
    for idx, val in (set_ or {}).items():
        v[idx] = val
    return pd.DataFrame({"date": dates, "europe_gap": v}), dates


def _ask(o, day, p_up, symbol="SPY"):
    d = pd.Timestamp(day)
    fc = Forecast(symbol, d - pd.offsets.BDay(1), p_up)
    return fc, o.adjust(0, d, fc)


def _skipped(o, day, p_up, symbol="SPY"):
    return _ask(o, day, p_up, symbol)[1] is None


def _passed(o, day, p_up, symbol="SPY"):
    fc, out = _ask(o, day, p_up, symbol)
    return out is not None and out.symbol == fc.symbol and out.p_up == fc.p_up and pd.Timestamp(out.date) == fc.date


# ---- the overlay: skipping rules -------------------------------------------------------------------------------

def test_one_overlay_that_only_filters_new_trades():
    t, d = _table(set_={300: 0.02})
    o = _cls()(t, "call")
    assert isinstance(o, Overlay)
    assert o.only_extra is False
    assert list(o.extra(300, d[300], [Forecast("SPY", d[300], PUT)])) == []
    if hasattr(o, "should_exit"):
        assert not o.should_exit(object(), 0, d[300])


def test_variant_1_skips_a_new_call_on_a_big_up_day_and_lets_a_put_through():
    t, d = _table(set_={300: 0.02})
    o = _cls()(t, "call")
    for sym in ("SPY", "NVDA", "AAPL"):
        assert _skipped(o, d[300], CALL, sym)
        assert _passed(o, d[300], PUT, sym)


def test_variant_1_lets_a_call_through_on_an_ordinary_day():
    t, d = _table(set_={300: 0.02})
    o = _cls()(t, "call")
    for idx in (299, 301, 320, 350, 399):
        assert _passed(o, d[idx], CALL), idx
        assert _passed(o, d[idx], PUT), idx


def test_variant_1_ignores_big_down_days():
    t, d = _table(set_={300: -0.02})
    o = _cls()(t, "call")
    assert _passed(o, d[300], CALL)
    assert _passed(o, d[300], PUT)


def test_variant_2_skips_a_new_put_on_a_big_down_day_and_lets_a_call_through():
    t, d = _table(set_={300: -0.02})
    o = _cls()(t, "put")
    for sym in ("SPY", "NVDA"):
        assert _skipped(o, d[300], PUT, sym)
        assert _passed(o, d[300], CALL, sym)
    for idx in (299, 301, 350):
        assert _passed(o, d[idx], PUT), idx
        assert _passed(o, d[idx], CALL), idx


def test_variant_2_ignores_big_up_days():
    t, d = _table(set_={300: 0.02})
    o = _cls()(t, "put")
    assert _passed(o, d[300], PUT)
    assert _passed(o, d[300], CALL)


def test_only_the_gap_of_the_day_itself_counts():
    # The day after a big-up day is ordinary again: the pause is not carried forward.
    t, d = _table(set_={300: 0.02})
    o = _cls()(t, "call")
    assert _passed(o, d[301], CALL)
    assert _passed(o, d[299], CALL)


# ---- the overlay: earlier days only ----------------------------------------------------------------------------

def test_big_up_is_judged_against_earlier_days_not_later_ones():
    # 0.01 tops every earlier gap. Later days are much bigger: if they were in the comparison it would look ordinary.
    later = {i: 0.5 for i in range(301, 400)}
    t, d = _table(set_={300: 0.01, **later})
    assert _skipped(_cls()(t, "call"), d[300], CALL)
    # same for big-down with later days far lower
    later = {i: -0.5 for i in range(301, 400)}
    t, d = _table(set_={300: -0.01, **later})
    assert _skipped(_cls()(t, "put"), d[300], PUT)


def test_a_gap_that_is_ordinary_against_earlier_days_is_not_marked_even_if_later_days_are_calm():
    early_big = {i: 0.5 for i in range(200, 260)}      # 60 big days inside D's 250-day window
    t, d = _table(set_={**early_big, 300: 0.01})
    assert _passed(_cls()(t, "call"), d[300], CALL)
    early_big = {i: -0.5 for i in range(200, 260)}
    t, d = _table(set_={**early_big, 300: -0.01})
    assert _passed(_cls()(t, "put"), d[300], PUT)


def test_old_days_beyond_250_are_not_used():
    # indices 0-99 are huge, 100-349 (exactly the 250 days before D) are calm: D is a big-up day.
    t, d = _table(set_={**{i: 0.5 for i in range(0, 100)}, 350: 0.01})
    assert _skipped(_cls()(t, "call"), d[350], CALL)
    t, d = _table(set_={**{i: -0.5 for i in range(0, 100)}, 350: -0.01})
    assert _skipped(_cls()(t, "put"), d[350], PUT)


def test_days_within_the_last_250_are_used():
    # indices 150-249 (100 days) are huge and sit inside the window 100-349, so D at 350 is only ordinary.
    t, d = _table(set_={**{i: 0.5 for i in range(150, 250)}, 350: 0.01})
    assert _passed(_cls()(t, "call"), d[350], CALL)
    t, d = _table(set_={**{i: -0.5 for i in range(150, 250)}, 350: -0.01})
    assert _passed(_cls()(t, "put"), d[350], PUT)


def test_the_first_day_has_nothing_earlier_to_compare_with():
    t, d = _table(set_={0: 0.05})
    assert _passed(_cls()(t, "call"), d[0], CALL)
    t, d = _table(set_={0: -0.05})
    assert _passed(_cls()(t, "put"), d[0], PUT)
    one = pd.DataFrame({"date": [pd.Timestamp("2024-02-05")], "europe_gap": [0.05]})
    assert _passed(_cls()(one, "call"), "2024-02-05", CALL)
    assert _passed(_cls()(pd.DataFrame({"date": [], "europe_gap": []}), "call"), "2024-02-05", CALL)


def test_decisions_do_not_change_when_everything_after_the_day_is_removed():
    rng = np.random.default_rng(11)
    t = pd.DataFrame({"date": pd.bdate_range("2023-01-02", periods=420), "europe_gap": rng.normal(0, 0.006, 420)})
    for skip, p in (("call", CALL), ("put", PUT)):
        full = _cls()(t, skip)
        for idx in range(255, 420, 7):
            day = t["date"].iloc[idx]
            cut = _cls()(t.iloc[:idx + 1].copy(), skip)
            assert _skipped(full, day, p) == _skipped(cut, day, p), (skip, idx)
    # and changing only later rows leaves an earlier answer alone
    changed = t.copy()
    changed.loc[changed.index[300:], "europe_gap"] = 0.9
    for skip, p in (("call", CALL), ("put", PUT)):
        a, b = _cls()(t, skip), _cls()(changed, skip)
        for idx in range(255, 300):
            day = t["date"].iloc[idx]
            assert _skipped(a, day, p) == _skipped(b, day, p), (skip, idx)


def test_about_one_day_in_ten_is_marked_each_way():
    rng = np.random.default_rng(5)
    t = pd.DataFrame({"date": pd.bdate_range("2021-01-04", periods=750), "europe_gap": rng.normal(0, 0.006, 750)})
    days = list(t["date"].iloc[250:])
    up = _cls()(t, "call")
    down = _cls()(t, "put")
    n_up = sum(_skipped(up, d, CALL) for d in days)
    n_down = sum(_skipped(down, d, PUT) for d in days)
    assert 0.06 * len(days) <= n_up <= 0.14 * len(days), n_up
    assert 0.06 * len(days) <= n_down <= 0.14 * len(days), n_down
    # the two kinds of day are different days
    assert not any(_skipped(up, d, CALL) and _skipped(down, d, PUT) for d in days)


# ---- the overlay: messy input ----------------------------------------------------------------------------------

def test_blank_gap_and_missing_day_never_trip():
    t, d = _table(set_={300: float("nan")})
    for skip, p in (("call", CALL), ("put", PUT)):
        assert _passed(_cls()(t, skip), d[300], p)
    t, d = _table(set_={300: 0.02})
    o = _cls()(t.drop(index=300).reset_index(drop=True), "call")
    assert _passed(o, d[300], CALL), "a day with no row has no gap"
    assert _passed(o, "2030-01-01", CALL), "a day after the table ends"
    assert _passed(o, "2020-01-01", CALL), "a day before the table starts"


def test_blank_days_in_the_window_are_ignored():
    holes = {i: float("nan") for i in range(60, 300, 5)}
    t, d = _table(set_={**holes, 300: 0.02})
    assert _skipped(_cls()(t, "call"), d[300], CALL)
    t, d = _table(set_={**holes, 300: -0.02})
    assert _skipped(_cls()(t, "put"), d[300], PUT)


def test_works_on_unsorted_duplicated_rows_and_a_table_read_back_from_csv(tmp_path):
    t, d = _table(set_={300: 0.02})
    before = t.copy()
    messy = pd.concat([t, t.iloc[[100, 200, 300]]], ignore_index=True).sample(frac=1, random_state=2)
    o = _cls()(messy, "call")
    assert _skipped(o, d[300], CALL)
    assert _passed(o, d[301], CALL)
    f = tmp_path / "gaps.csv"
    t.to_csv(f, index=False, date_format="%Y-%m-%d")
    o = _cls()(pd.read_csv(f), "call")
    assert _skipped(o, d[300], CALL)
    assert _passed(o, d[300], PUT)
    assert _passed(o, d[301], CALL)
    pd.testing.assert_frame_equal(t, before)


def test_answer_does_not_depend_on_the_order_of_questions():
    t, d = _table(set_={300: 0.02})
    o = _cls()(t, "call")
    assert _passed(o, d[350], CALL)
    assert _skipped(o, d[300], CALL)
    assert _passed(o, d[299], CALL)
    assert _skipped(o, d[300], CALL)
    assert _passed(o, d[350], CALL)


def test_uses_the_world_markets_download_and_table_and_does_not_copy_them():
    src = Path(es.__file__).read_text()
    assert "world_markets" in src
    assert "def build_table" not in src and "def _download" not in src
    assert "yfinance" not in src


# ---- main() with a stand-in for the with-and-without test ------------------------------------------------------

PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
SIG = {"keep": [0.123, 0.134, 0.145, 0.156, 0.167], "drop": [0.071, 0.072, 0.073, 0.074, 0.076]}

UP_DAYS = ["2024-01-10", "2024-02-05", "2024-03-12"]                                       # since Jan 2024: 3
DOWN_DAYS = ["2024-01-24", "2024-02-14", "2024-02-28", "2024-03-06", "2024-03-20"]          # since Jan 2024: 5
OLD = {"2023-06-14": 0.02, "2023-09-12": -0.02}                                            # 2023: not counted
N_UP, N_DOWN = 3, 5


def _fake_gaps():
    dates = pd.bdate_range("2022-12-01", "2024-03-29")
    v = pd.Series(_calm(len(dates)), index=dates)
    for day in UP_DAYS:
        v[pd.Timestamp(day)] = 0.02
    for day in DOWN_DAYS:
        v[pd.Timestamp(day)] = -0.02
    for day, x in OLD.items():
        v[pd.Timestamp(day)] = x
    v[pd.Timestamp("2024-02-20")] = np.nan
    return pd.DataFrame({"europe_gap": v})


def _rows(verdict):
    return [{"start": s, "plain_return": PLAIN[i], "signal_return": SIG[verdict][i], "spy_return": 0.05,
             "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 36,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": 4}
            for i, s in enumerate(START_DATES)]


def _variant_of(o):
    try:
        if _skipped(o, "2024-02-05", CALL) and _passed(o, "2024-02-05", PUT):
            return "call"
        if _skipped(o, "2024-02-14", PUT) and _passed(o, "2024-02-14", CALL):
            return "put"
    except Exception:
        pass
    return None


def _dummy_px():
    d = pd.bdate_range("2023-01-02", periods=300)
    return {"SPY": pd.DataFrame({"open": 1.0, "close": 1.0}, index=d)}


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(es, "OUT_DIR", out)
    monkeypatch.setattr(st, "OUT_DIR", out)
    calls, plan, downloads = [], {}, []

    def fake(make_overlay, name, *a, **kw):
        o1, o2 = make_overlay(), make_overlay()
        v = _variant_of(o1)
        calls.append({"overlay": o1, "overlay2": o2, "name": name, "variant": v,
                      "source": kw.get("source", a[0] if a else "auto"),
                      "years": kw.get("years", a[1] if len(a) > 1 else None)})
        verdict = plan.get(v, "keep")
        res = {"name": name, "verdict": verdict, "reason": f"Made-up reason ({verdict}).", "rows": _rows(verdict)}
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text(f"# Signal test: {name}\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(es, "compare"):
        monkeypatch.setattr(es, "compare", fake)

    def run(gaps="default", download=None, verdicts=None, argv=("--source", "synthetic", "--years", "0.5")):
        plan.clear()
        plan.update(verdicts or {"call": "drop", "put": "keep"})
        downloads.clear()

        def fake_download(*a, **k):
            downloads.append(1)
            if isinstance(download, Exception):
                raise download
            return _dummy_px() if download is None else download

        monkeypatch.setattr(wm, "_download", fake_download)
        if hasattr(es, "_download"):
            monkeypatch.setattr(es, "_download", fake_download)
        if gaps is not None:
            table = _fake_gaps() if isinstance(gaps, str) else gaps
            monkeypatch.setattr(wm, "build_table", lambda px: table)
            if hasattr(es, "build_table"):
                monkeypatch.setattr(es, "build_table", lambda px: table)
        code = es.main(list(argv))
        assert code in (0, None)
        report = out / "europe_signal.md"
        md = report.read_text() if report.exists() else ""
        return md, capsys.readouterr().out

    return run, calls, out, downloads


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


CALLS = re.compile(r"\bcalls?\b", re.I)
PUTS = re.compile(r"\bputs?\b", re.I)
SUMMARY = {"call": (CALLS, re.compile(r"big[- ]up", re.I)), "put": (PUTS, re.compile(r"big[- ]down", re.I))}


def test_runs_each_variant_with_fresh_overlays_and_the_option_source(stage):
    run, calls, _, _ = stage
    run()
    assert sorted(c["variant"] or "?" for c in calls) == ["call", "put"]
    assert len({c["name"] for c in calls}) == 2
    for c in calls:
        assert c["source"] == "synthetic" and c["years"] == 0.5
        assert isinstance(c["overlay"], _cls()) and c["overlay"] is not c["overlay2"]


def test_source_defaults_to_auto(stage):
    run, calls, _, _ = stage
    run(argv=())
    assert calls and all(c["source"] == "auto" for c in calls)
    assert all(not c["years"] for c in calls)


def test_saves_the_dates_and_values_it_used(stage):
    run, _, out, _ = stage
    run()
    f = out / "europe_gaps.csv"
    assert f.exists()
    got = pd.read_csv(f)
    assert {"date", "europe_gap"} <= set(got.columns)
    got = got.dropna(subset=["europe_gap"])
    got["date"] = pd.to_datetime(got["date"])
    want = _fake_gaps()["europe_gap"].dropna()
    assert set(got["date"]) == set(want.index)
    assert not got["date"].duplicated().any()
    merged = got.set_index("date")["europe_gap"].reindex(want.index)
    assert np.allclose(merged.values, want.values, atol=1e-6)


@pytest.mark.parametrize("verdicts,best", [({"call": "keep", "put": "drop"}, "call"),
                                           ({"call": "drop", "put": "keep"}, "put")])
def test_report_opens_with_two_sentence_summary_naming_best_variant(stage, verdicts, best):
    run, _, _, _ = stage
    md, _ = run(verdicts=verdicts)
    first = _paragraphs(md)[0]
    assert _sentences(first) == 2, first
    assert not first.lstrip().startswith("|")
    word, kind = SUMMARY[best]
    assert word.search(first) and kind.search(first), first
    assert re.search(rf"\b{verdicts[best]}\b", first, re.I), first
    assert md.strip().splitlines()[0].startswith("#")
    before = md[:md.index(first.splitlines()[0])]
    assert all(re.match(r"^#{1,6}\s", ln) for ln in before.splitlines() if ln.strip())


def test_report_explains_opening_gap_and_counts_big_days_since_january_2024(stage):
    run, _, _, _ = stage
    md, _ = run()
    lines = md.splitlines()
    gap_lines = [k for k, ln in enumerate(lines) if "opening gap" in ln.lower()]
    assert gap_lines, "one everyday sentence explaining the opening gap"
    first_variant = min(k for k, ln in enumerate(lines)
                        if re.match(r"^#{1,6}\s", ln) and bool(CALLS.search(ln)) != bool(PUTS.search(ln)))
    assert gap_lines[0] < first_variant
    for kind, n in (("big[- ]up", N_UP), ("big[- ]down", N_DOWN)):
        hits = [ln for ln in lines if re.search("january 2024", ln, re.I) and re.search(kind, ln, re.I)]
        assert hits, f"a line saying how many {kind} days were found since January 2024"
        assert any(re.search(rf"(?<![\d.]){n}(?![\d.%])", re.sub(r"2024", "", ln)) for ln in hits), hits


def test_count_ignores_2023_and_missing_gaps(stage):
    run, _, _, _ = stage
    t = _fake_gaps()
    for day in UP_DAYS + DOWN_DAYS:
        t.loc[pd.Timestamp(day), "europe_gap"] = _calm(len(t))[list(t.index).index(pd.Timestamp(day))]
    md, _ = run(gaps=t)
    for kind in ("big[- ]up", "big[- ]down"):
        hits = [ln for ln in md.splitlines() if re.search("january 2024", ln, re.I) and re.search(kind, ln, re.I)]
        assert hits
        assert any(re.search(r"(?<![\d.])(0|no|zero)(?![\d.])|\bno\b|\bzero\b", re.sub(r"2024", "", ln), re.I)
                   for ln in hits), hits


@pytest.mark.parametrize("verdicts", [{"call": "drop", "put": "keep"}, {"call": "keep", "put": "drop"}])
def test_each_variant_has_rule_verdict_and_five_start_date_rows(stage, verdicts):
    run, _, _, _ = stage
    md, _ = run(verdicts=verdicts)
    lines = md.splitlines()
    verdict_lines = [(k, _outcome_after_verdict(ln)) for k, ln in enumerate(lines) if _outcome_after_verdict(ln)]
    assert len(verdict_lines) >= 2
    assert re.search(r"10\s*%", md), "the threshold (top / bottom 10%) must be stated"
    assert re.search(r"250", md), "the 250 earlier trading days must be stated"
    for variant, v in verdicts.items():
        rows = [_row_line(lines, s, x) for s, x in zip(START_DATES, SIG[v])]
        assert None not in rows, f"the 5 start-date rows of the {variant} variant ({v})"
        before = [(k, o) for k, o in verdict_lines if k < min(rows)]
        assert before
        k, outcome = before[-1]
        assert outcome == v
        heads = [h for h in range(k + 1) if re.match(r"^#{1,6}\s", lines[h])]
        assert heads, "each variant needs a heading"
        head = lines[heads[-1]]
        want, other = (CALLS, PUTS) if variant == "call" else (PUTS, CALLS)
        assert want.search(head) and not other.search(head), head
        context = "\n".join(lines[heads[-1]:k + 1])
        assert re.search(r"what is measured|measured", context, re.I)
        assert re.search(r"threshold", context, re.I)
        assert re.search(r"big[- ]up" if variant == "call" else r"big[- ]down", context, re.I)


# ---- failed download -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("how", ["raises", "empty", "no_europe"])
def test_a_failed_download_is_said_plainly_and_does_not_crash(stage, how):
    run, calls, out, _ = stage
    if how == "raises":
        md, printed = run(gaps=None, download=RuntimeError("network down"))
    elif how == "empty":
        md, printed = run(gaps=None, download={})
    else:   # only US funds came back: the real table builder gives a Europe gap that is all blank
        d = pd.bdate_range("2023-01-02", periods=300)
        px = {s: pd.DataFrame({"open": 100.0 + np.arange(300), "close": 100.5 + np.arange(300)}, index=d)
              for s in ("SPY", "QQQ")}
        md, printed = run(gaps=None, download=px)
    text = (md + "\n" + printed).lower()
    assert "download" in text and re.search(r"fail|could not|couldn't|unable|no data|not available|empty|missing", text), text
    assert "needs more data" in md.lower()
    assert "traceback" not in text and "runtimeerror" not in text and "network down" not in text.replace("download", "")
    assert not calls, "with no data there is nothing to test"
    first = _paragraphs(md)[0]
    assert _sentences(first) == 2, first
    assert md.strip().splitlines()[0].startswith("#")


def test_too_few_days_to_compare_is_not_a_crash(stage):
    run, _, _, _ = stage
    short = _fake_gaps().iloc[:5]
    md, _ = run(gaps=short)
    assert "needs more data" in md.lower() or "verdict" in md.lower()
    assert _sentences(_paragraphs(md)[0]) == 2


# ---- real table builder + the real with-and-without test on synthetic prices -------------------------------------

def _px(seed=3, n=700):
    rng = np.random.default_rng(seed)
    us_days = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    spy_c = 400 * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
    out = {}
    for s, k in (("SPY", 1.0), ("QQQ", 1.2)):
        c = 100 * spy_c / spy_c[0] * k
        o = c * (1 + rng.normal(0, 0.002, n))
        out[s] = pd.DataFrame({"open": o, "close": c}, index=us_days)
    for s in wm.ASIA:
        c = 100 * np.cumprod(1 + rng.normal(0, 0.008, n))
        out[s] = pd.DataFrame({"open": c, "close": c}, index=us_days)
    for s in wm.EUROPE:
        c = 100 * np.cumprod(1 + rng.normal(0, 0.008, n))
        out[s] = pd.DataFrame({"open": c * (1 + rng.normal(0, 0.003, n)), "close": c}, index=us_days)
    return out


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("europe_signal")
    px = _px()
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    mp.setattr(es, "OUT_DIR", out)
    mp.setattr(st, "OUT_DIR", out)
    mp.setattr(wm, "_download", lambda *a, **k: px)
    if hasattr(es, "_download"):
        mp.setattr(es, "_download", lambda *a, **k: px)
    results = []
    real = st.compare

    def spy(*a, **kw):
        r = real(*a, **kw)
        results.append(r)
        return r

    mp.setattr(st, "compare", spy)
    if hasattr(es, "compare"):
        mp.setattr(es, "compare", spy)
    try:
        code = es.main(["--source", "synthetic", "--years", "0.25"])
    finally:
        mp.undo()
    assert code in (0, None)
    return out, results, px


def test_synthetic_run_writes_a_verdict_for_each_variant_with_five_start_date_rows(real_run):
    out, results, _ = real_run
    assert len(results) == 2
    md = (out / "europe_signal.md").read_text()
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


def test_the_saved_gaps_are_the_ones_world_markets_builds(real_run):
    out, _, px = real_run
    want = wm.build_table(px)["europe_gap"].dropna()
    got = pd.read_csv(out / "europe_gaps.csv").dropna(subset=["europe_gap"])
    got["date"] = pd.to_datetime(got["date"])
    assert set(got["date"]) == set(want.index)
    assert np.allclose(got.set_index("date")["europe_gap"].reindex(want.index).values, want.values, atol=1e-6)
