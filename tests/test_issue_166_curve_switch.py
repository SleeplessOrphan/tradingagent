"""Task #166: the champion's own-results switch to cash, replayed on saved money curves.

Expected module: research/curve_switch.py with
  simulate(champ, cash, n, level) -> dict   (curves are [[date, value], ...], oldest first)
      keys: "in_cash" (one bool per curve date: True = that day's money sits in cash),
            "return", "worst_dip", "champion_return", "champion_worst_dip",
            "switches" (every change into or out of cash), "cash_share" (days in cash / days in curve)
  verdict(rows) -> "keep" | "drop" | "needs more data"   (rows have "switched_return", "champion_return")
  build_results(data, champion_id) -> {"settings": [{"n","level","verdict","rows":[...5 rows...]}]}
      row keys: "start", "switched_return", "champion_return", "switched_worst_dip",
                "champion_worst_dip", "switches", "cash_share"
  main(["--curves", f, "--champion", f, "--out", dir]) -> int, writes curve_switch.json and curve_switch.md
"""
import json
import re

import pandas as pd
import pytest

from research import curve_switch as cs

STARTS = ["2024-01-02", "2024-01-04", "2024-01-09", "2024-01-17", "2024-01-24"]


def _dates(k, start="2024-01-02"):
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, periods=k)]


def _curve(vals, start="2024-01-02"):
    return [[d, v] for d, v in zip(_dates(len(vals), start), vals)]


# ---------- timing: no peeking ----------

def test_moves_to_cash_next_day_and_back_next_day():
    champ = _curve([100, 100, 100, 96, 90, 95, 100, 101])
    cash = _curve([100 * 1.001 ** i for i in range(8)])
    r = cs.simulate(champ, cash, 2, -0.03)
    # d3: 2-day result 96/100-1 = -4% -> trips that evening, d3 itself is still the champion's day.
    # d6: 2-day result 100/90-1 > 0 -> back that evening, d6 itself is still cash.
    assert r["in_cash"] == [False, False, False, False, True, True, True, False]
    assert r["switches"] == 2
    assert r["cash_share"] == pytest.approx(3 / 8)


def test_switched_return_uses_champion_then_cash_then_champion():
    champ = _curve([100, 100, 100, 96, 90, 95, 100, 101])
    cash = _curve([100 * 1.001 ** i for i in range(8)])
    r = cs.simulate(champ, cash, 2, -0.03)
    ch = [c[1] for c in champ]
    ca = [c[1] for c in cash]
    eq = 1.0
    for i in range(1, 8):
        use_cash = r["in_cash"][i]
        eq *= (ca[i] / ca[i - 1]) if use_cash else (ch[i] / ch[i - 1])
    assert r["return"] == pytest.approx(eq - 1)
    assert r["champion_return"] == pytest.approx(101 / 100 - 1)


def test_crash_on_last_day_cannot_be_dodged():
    champ = _curve([100, 100, 100, 100, 50])
    cash = _curve([100] * 5)
    r = cs.simulate(champ, cash, 2, -0.03)
    assert r["in_cash"] == [False] * 5
    assert r["return"] == pytest.approx(-0.5)
    assert r["switches"] == 0


def test_boundary_equal_to_level_does_not_trip():
    champ = _curve([100, 100, 50, 50, 50])     # 2-day result at d2 is exactly -50%
    cash = _curve([100] * 5)
    r = cs.simulate(champ, cash, 2, -0.5)
    assert r["in_cash"] == [False] * 5


def test_boundary_just_below_level_trips():
    champ = _curve([100, 100, 49, 49, 49])
    cash = _curve([100] * 5)
    r = cs.simulate(champ, cash, 2, -0.5)
    assert r["in_cash"] == [False, False, False, True, True]


def test_back_only_when_strictly_above_zero():
    # d2: 40/100-1 = -60% trips. d3: -60%. d4: 40/40 = exactly 0 -> stays. d5: 50/40 > 0 -> back from d6.
    champ = _curve([100, 100, 40, 40, 40, 50, 50, 50])
    cash = _curve([100] * 8)
    r = cs.simulate(champ, cash, 2, -0.5)
    assert r["in_cash"] == [False, False, False, True, True, True, False, False]


def test_stays_in_cash_while_hidden_champion_keeps_falling():
    champ = _curve([100, 100, 90, 80, 70, 60, 50, 40])
    cash = _curve([100 * 1.0005 ** i for i in range(8)])
    r = cs.simulate(champ, cash, 2, -0.03)
    assert r["in_cash"][3:] == [True] * 5
    assert r["return"] > r["champion_return"]


def test_no_trip_before_n_days_of_history():
    champ = _curve([100, 50, 50, 50, 50])
    cash = _curve([100] * 5)
    r = cs.simulate(champ, cash, 3, -0.03)
    # a 3-day result first exists at d3 (50/100-1): trips that evening, cash only from d4
    assert r["in_cash"] == [False, False, False, False, True]


def test_never_trips_on_a_rising_champion():
    champ = _curve([100 + i for i in range(30)])
    cash = _curve([100] * 30)
    r = cs.simulate(champ, cash, 10, -0.03)
    assert not any(r["in_cash"])
    assert r["switches"] == 0 and r["cash_share"] == 0
    assert r["return"] == pytest.approx(r["champion_return"])
    assert r["worst_dip"] == pytest.approx(0) and r["champion_worst_dip"] == pytest.approx(0)


def test_worst_dip_matches_peak_to_trough():
    champ = _curve([100, 120, 90, 110, 80, 100])
    cash = _curve([100] * 6)
    r = cs.simulate(champ, cash, 20, -0.99)       # never trips
    assert abs(r["champion_worst_dip"]) == pytest.approx(40 / 120)
    assert abs(r["worst_dip"]) == pytest.approx(40 / 120)


def test_single_row_curve_does_not_crash():
    r = cs.simulate(_curve([100]), _curve([100]), 10, -0.03)
    assert r["return"] == pytest.approx(0)
    assert r["switches"] == 0


# ---------- verdict ----------

def _rows(pairs):
    return [{"switched_return": s, "champion_return": c} for s, c in pairs]


def test_verdict_keep():
    assert cs.verdict(_rows([(.1, 0), (.1, 0), (.1, 0), (0, .05), (0, .05)])) == "keep"


def test_verdict_keep_with_four_wins():
    assert cs.verdict(_rows([(.1, 0)] * 4 + [(-.01, 0)])) == "keep"


def test_verdict_three_wins_but_lower_average_is_drop():
    assert cs.verdict(_rows([(.01, 0)] * 3 + [(-.5, 0)] * 2)) == "drop"


def test_verdict_one_win_is_drop_even_if_average_higher():
    assert cs.verdict(_rows([(1.0, 0)] + [(-.01, 0)] * 4)) == "drop"


def test_verdict_zero_wins_is_drop():
    assert cs.verdict(_rows([(-.1, 0)] * 5)) == "drop"


def test_verdict_two_wins_higher_average_needs_more_data():
    assert cs.verdict(_rows([(.1, 0)] * 2 + [(-.01, 0)] * 3)) == "needs more data"


def test_verdict_two_wins_lower_average_is_drop():
    assert cs.verdict(_rows([(.01, 0)] * 2 + [(-.5, 0)] * 3)) == "drop"


def test_verdict_ties_are_not_wins():
    assert cs.verdict(_rows([(.1, .1)] * 3 + [(.2, 0)] * 2)) == "needs more data"


# ---------- results file ----------

def _book(i, kind, curve):
    return {"id": i, "kind": kind, "name": i, "curve": curve}


def _data(pre=None):
    """60 days. If pre=(k, factor): every value before index k is multiplied by factor (history before a start)."""
    k = 60
    wob = [100000 * (1 + 0.004 * ((i * 7) % 5 - 2)) * (1 - 0.003 * i) for i in range(k)]
    other = [100000 * (1 + 0.001 * i) for i in range(k)]
    cash = [100000 * 1.0002 ** i for i in range(k)]
    if pre:
        cut, f = pre
        wob = [v * f if i < cut else v for i, v in enumerate(wob)]
        cash = [v * f if i < cut else v for i, v in enumerate(cash)]
    return {"from": "2024-01-02", "books": [
        _book("v3", "version", _curve(wob)),
        _book("v2", "version", _curve(other)),
        _book("cash", "cash", _curve(cash)),
    ]}


def test_build_results_shape():
    res = cs.build_results(_data(), "v3")
    sets = res["settings"]
    assert sorted((s["n"], s["level"]) for s in sets) == [(10, -0.05), (10, -0.03), (20, -0.05), (20, -0.03)]
    for s in sets:
        assert s["verdict"] in ("keep", "drop", "needs more data")
        assert [r["start"] for r in s["rows"]] == STARTS
        for r in s["rows"]:
            for key in ("switched_return", "champion_return", "switched_worst_dip",
                        "champion_worst_dip", "switches", "cash_share"):
                assert key in r and r[key] is not None
            assert 0 <= r["cash_share"] <= 1
            assert r["switches"] >= 0


def test_rows_equal_simulation_on_slice_from_each_start():
    data = _data()
    champ = data["books"][0]["curve"]
    cash = data["books"][2]["curve"]
    res = cs.build_results(data, "v3")
    s = next(x for x in res["settings"] if x["n"] == 10 and x["level"] == -0.03)
    for row in s["rows"]:
        i = [c[0] for c in champ].index(row["start"])
        exp = cs.simulate(champ[i:], cash[i:], 10, -0.03)
        assert row["switched_return"] == pytest.approx(exp["return"])
        assert row["champion_return"] == pytest.approx(exp["champion_return"])
        assert row["switches"] == exp["switches"]
        assert row["cash_share"] == pytest.approx(exp["cash_share"])
        assert row["champion_return"] == pytest.approx(champ[-1][1] / champ[i][1] - 1)


def test_history_before_a_start_date_is_not_used():
    # Changing values before 2024-01-17 (index 11) must not change the 17 Jan or 24 Jan rows.
    a = cs.build_results(_data(), "v3")
    b = cs.build_results(_data(pre=(11, 0.5)), "v3")
    for sa, sb in zip(a["settings"], b["settings"]):
        for ra, rb in zip(sa["rows"][3:], sb["rows"][3:]):
            assert ra == pytest.approx(rb) if False else ra["switched_return"] == pytest.approx(rb["switched_return"])
            assert ra["champion_return"] == pytest.approx(rb["champion_return"])
            assert ra["switches"] == rb["switches"]
            assert ra["cash_share"] == pytest.approx(rb["cash_share"])


def test_champion_chosen_by_id_else_newest_version_book():
    data = _data()
    a = cs.build_results(data, "v2")
    b = cs.build_results(data, "v3")
    assert a["settings"][0]["rows"][0]["champion_return"] != b["settings"][0]["rows"][0]["champion_return"]
    c = cs.build_results(data, "v99")      # no match -> newest version book (first listed, v3)
    assert c["settings"][0]["rows"][0]["champion_return"] == b["settings"][0]["rows"][0]["champion_return"]


# ---------- main: files, messages, report ----------

def _write_inputs(tmp_path, champ_id="v3"):
    curves = tmp_path / "switcher.json"
    curves.write_text(json.dumps(_data()))
    champ = tmp_path / "champion.json"
    champ.write_text(json.dumps({"champion": champ_id}))
    out = tmp_path / "out"
    return curves, champ, out


def _run(curves, champ, out):
    return cs.main(["--curves", str(curves), "--champion", str(champ), "--out", str(out)])


def test_main_writes_json_and_report(tmp_path):
    curves, champ, out = _write_inputs(tmp_path)
    assert _run(curves, champ, out) == 0
    res = json.loads((out / "curve_switch.json").read_text())
    assert len(res["settings"]) == 4
    assert all(len(s["rows"]) == 5 for s in res["settings"])
    assert (out / "curve_switch.md").read_text().strip()


def test_report_summary_two_sentences_then_rules(tmp_path):
    curves, champ, out = _write_inputs(tmp_path)
    _run(curves, champ, out)
    md = (out / "curve_switch.md").read_text()
    paras = [p.strip() for p in md.split("\n\n") if p.strip()]
    first = next(p for p in paras if not p.lstrip().startswith("#"))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", first.replace("\n", " ")) if s.strip()]
    assert len(sentences) == 2
    low = md.lower()
    for needle in ("10", "20", "-3%", "-5%", "cash", "0%"):
        assert needle in md
    assert low.count("keep") + low.count("drop") + low.count("needs more data") >= 4
    for d in STARTS:
        assert d in md
    assert "replay" in low
    assert "not a full backtest" in low
    assert "full real-price backtest" in low


def test_report_states_each_rule_in_four_parts(tmp_path):
    curves, champ, out = _write_inputs(tmp_path)
    _run(curves, champ, out)
    low = (out / "curve_switch.md").read_text().lower()
    for word in ("measured", "threshold", "trips", "switches back"):
        assert low.count(word) >= 4, word


@pytest.mark.parametrize("kind", ["missing", "garbage", "empty_books", "no_cash"])
def test_bad_curve_file_gives_plain_message_not_crash(tmp_path, capsys, kind):
    curves, champ, out = _write_inputs(tmp_path)
    if kind == "missing":
        curves.unlink()
    elif kind == "garbage":
        curves.write_text("{not json")
    elif kind == "empty_books":
        curves.write_text(json.dumps({"books": []}))
    else:
        d = _data()
        d["books"] = [b for b in d["books"] if b["kind"] != "cash"]
        curves.write_text(json.dumps(d))
    rc = _run(curves, champ, out)
    text = capsys.readouterr()
    msg = (text.out + text.err).strip()
    assert isinstance(rc, int)
    assert msg and "Traceback" not in msg
    assert not (out / "curve_switch.json").exists()


def test_missing_champion_file_falls_back_to_newest_version(tmp_path):
    curves, champ, out = _write_inputs(tmp_path)
    champ.unlink()
    assert _run(curves, champ, out) == 0
    assert (out / "curve_switch.json").exists()
