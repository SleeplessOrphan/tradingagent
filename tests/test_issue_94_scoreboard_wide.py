"""Task 94: 21-start-day table on the scoreboard. Expected module: research/scoreboard.py

Assumed interface (see .pipeline/questions.md): main(argv) with --input --champion --out-md --out-json --wide.
The wide file has the shape research.multi_start_wide saves: results -> list of versions with id, name and
starts (planned_start, return, spy_return, real_share, ...), plus a summary.
"""
import json
import re

from research import scoreboard

STARTS5 = ["2024-01-02", "2024-01-04", "2024-01-09", "2024-01-17", "2024-01-24"]
DAYS = ["2023-12-28", "2023-12-29", "2024-01-02"]
SPY = [0.10, 0.20, 0.30]
HEADING = "From every start day (28 Dec 2023 to 29 Jan 2024)"


def _s5(vid, ret):
    return {"id": vid, "name": vid, "starts": [
        {"start": d, "planned_start": d, "end": "2024-12-31", "return": ret, "spy_return": 0.10,
         "worst_dip": -0.05, "trades": 10, "real_share": 1.0, "error": None} for d in STARTS5]}


def _w(vid, rets, shares=None):
    shares = shares or [1.0] * len(rets)
    return {"id": vid, "name": vid, "starts": [
        {"start": d, "planned_start": d, "end": "2024-12-31", "return": r, "spy_return": s, "worst_dip": -0.05,
         "trades": 10, "real_share": sh, "error": None if r is not None else "boom"}
        for d, r, s, sh in zip(DAYS, rets, SPY, shares)]}


def _run(tmp_path, wide_results, wide_raw=None):
    inp = tmp_path / "multi_start.json"
    inp.write_text(json.dumps({"results": [_s5("v9", 0.19), _s5("v10", 0.10)]}))
    ch = tmp_path / "champion.json"
    ch.write_text(json.dumps({"champion": "v9"}))
    wide = tmp_path / "wide.json"
    if wide_raw is not None:
        wide.write_text(wide_raw)
    elif wide_results is not None:
        wide.write_text(json.dumps({"results": wide_results}))
    md, js = tmp_path / "s.md", tmp_path / "s.json"
    rc = scoreboard.main(["--input", str(inp), "--champion", str(ch), "--out-md", str(md), "--out-json", str(js),
                          "--wide", str(wide)])
    assert rc == 0
    return md.read_text()


def _second(text):
    assert HEADING in text
    return text.split(HEADING, 1)[1]


def _row(text, vid):
    lines = [ln for ln in _second(text).splitlines() if ln.startswith("|") and re.search(rf"\b{vid}\b", ln)]
    assert len(lines) == 1, lines
    return lines[0]


A = [_w("v9", [0.20, 0.40, 0.30]), _w("v10", [0.30, 0.20, 0.30])]


def test_second_table_rows_and_numbers(tmp_path):
    text = _run(tmp_path, A)
    v10 = _row(text, "v10")
    assert "26.7%" in v10                      # average
    assert "30.0%" in v10 and "20.0%" in v10   # median/best and worst
    assert "1.33" in v10                       # ratio to the S&P (0.2667 / 0.20)
    assert "beat the champion from 1 of 3 start days" in v10   # D1 yes, D2 no, D3 tie
    v9 = _row(text, "v9")
    assert "30.0%" in v9 and "1.50" in v9
    sp = [ln for ln in _second(text).splitlines() if ln.startswith("|") and "S&P" in ln]
    assert len(sp) == 1 and "20.0%" in sp[0]


def test_first_table_unchanged(tmp_path):
    text = _run(tmp_path, A)
    first = text.split(HEADING, 1)[0]
    assert "Start 5" in first and "beat the champion from 0 of 5 start dates" in first
    assert "19.0%" in first


def test_low_real_share_start_not_counted(tmp_path):
    text = _run(tmp_path, [_w("v9", [0.20, 0.40, 0.30]), _w("v10", [0.30, 0.90, 0.30], [1.0, 0.89, 1.0])])
    v10 = _row(text, "v10")
    assert "30.0%" in v10 and "50.0%" not in v10          # average of the 2 counted days, not 3
    assert "1.50" in v10                                   # 0.30 / S&P over the same two days (0.20)
    assert re.search(r"\b2 of 3\b|\b2 start days\b|\b2/3\b", v10)
    assert "beat the champion from 1 of" in v10            # the 89% day's big win must not count


def test_boundary_ninety_percent_counts(tmp_path):
    text = _run(tmp_path, [_w("v9", [0.20, 0.40, 0.30]), _w("v10", [0.30, 0.90, 0.30], [1.0, 0.90, 1.0])])
    assert "50.0%" in _row(text, "v10")


def test_failed_start_day_not_counted(tmp_path):
    text = _run(tmp_path, [_w("v9", [0.20, 0.40, 0.30]), _w("v10", [0.30, None, 0.30])])
    assert "30.0%" in _row(text, "v10")


def test_summary_names_best_from_wide_study(tmp_path):
    # the five-start-date best is v9 (1.9x); the wide best is v10 (2.33x, past 2.00)
    text = _run(tmp_path, [_w("v9", [0.20, 0.40, 0.30]), _w("v10", [0.35, 0.45, 0.60])])
    assert "3 of 3 start days" in _row(text, "v10")
    summary = text.split("\n\n")[1]
    assert "v10" in summary and "2.00" in summary and "21" in summary


def test_missing_wide_file(tmp_path):
    text = _run(tmp_path, None)
    assert HEADING not in text
    assert "not been saved yet" in text
    assert "Start 5" in text


def test_unreadable_wide_file(tmp_path):
    text = _run(tmp_path, None, wide_raw="{not json")
    assert HEADING not in text
    assert "wider study" in text.lower()
    assert "Start 5" in text


def test_empty_wide_results_does_not_crash(tmp_path):
    text = _run(tmp_path, [])
    assert "Start 5" in text
