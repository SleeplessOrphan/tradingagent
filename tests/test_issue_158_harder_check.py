"""Task 158: a "Harder check" column on the signal verdicts page.

Expected module: research/signal_verdicts.py (main(argv) with --results-dir and --out, as in task 83).
Assumed matching table (signal file name -> wide-check file):
  attention_signal_2x -> attention_wide.json, attention_neighbours_1.5x -> attention_wide_1.5x.json,
  policy_signal_chips -> chips_wide.json, earnings_days_v1_day_before_and_day_of -> earnings_wide.json.
All files are built in a temporary folder; nothing is read from research/results.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from research import signal_verdicts as sv


def _signal(name: str, verdict: str = "keep") -> dict:
    rows = [{"start": f"2024-01-0{i}", "plain_return": 0.1, "signal_return": 0.2,
             "plain_real_share": 0.95, "signal_real_share": 0.95} for i in range(1, 6)]
    return {"name": name, "verdict": verdict, "reason": "x", "rows": rows}


def _wide(wins: int, n: int = 21, verdict="still keep", held: bool = True) -> dict:
    rows = [{"start": f"2024-01-{i + 1:02d}", "plain_return": 0.1, "signal_return": 0.2 if i < wins else 0.05,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "estimated": False} for i in range(n)]
    last6 = {"plain_return": 0.1, "signal_return": 0.2 if held else 0.0, "spy_return": 0.1}
    return {"source": "auto", "rows": rows, "last6": last6, "verdict": verdict, "reason": "r"}


def _put(folder: Path, name: str, data: dict) -> None:
    (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def _run(folder: Path) -> str:
    out = folder / "page" / "signal_verdicts.md"
    sv.main(["--results-dir", str(folder), "--out", str(out)])
    return out.read_text(encoding="utf-8")


def _table_rows(page: str) -> list[str]:
    return [ln for ln in page.splitlines() if ln.lstrip().startswith("|")]


def _row(page: str, report: str) -> str:
    hits = [ln for ln in _table_rows(page) if f"{report}.md" in ln]
    assert len(hits) == 1, page
    return hits[0]


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _cell(page: str, report: str, column: str) -> str:
    header = next(ln for ln in _table_rows(page) if "Signal" in ln and "Verdict" in ln)
    names = _cells(header)
    assert column in names, names
    return _cells(_row(page, report))[names.index(column)]


def _summary(page: str) -> str:
    return next(ln for ln in page.splitlines() if ln.strip() and not ln.startswith("#"))


def test_still_keep_shows_in_column(tmp_path):
    _put(tmp_path, "attention_signal_2x", _signal("attention_signal_2x"))
    _put(tmp_path, "attention_wide", _wide(20))
    cell = _cell(_run(tmp_path), "attention_signal_2x", "Harder check").lower()
    assert "still keep" in cell
    assert "20 of 21" in cell
    assert "last 6 months held" in cell


def test_all_four_signals_matched_by_own_file(tmp_path):
    pairs = {"attention_signal_2x": "attention_wide", "attention_neighbours_1.5x": "attention_wide_1.5x",
             "policy_signal_chips": "chips_wide", "earnings_days_v1_day_before_and_day_of": "earnings_wide"}
    for i, (sig, wide) in enumerate(pairs.items()):
        _put(tmp_path, sig, _signal(sig))
        _put(tmp_path, wide, _wide(15 + i))
    page = _run(tmp_path)
    for i, sig in enumerate(pairs):
        assert f"{15 + i} of 21" in _cell(page, sig, "Harder check")


def test_wide_file_does_not_leak_to_other_signals(tmp_path):
    _put(tmp_path, "attention_signal_2x", _signal("attention_signal_2x"))
    _put(tmp_path, "fed_days_fed_only", _signal("fed_days_fed_only", "drop"))
    _put(tmp_path, "attention_wide", _wide(20))
    page = _run(tmp_path)
    assert "20 of 21" not in _row(page, "fed_days_fed_only")
    assert "not run yet" in _cell(page, "fed_days_fed_only", "Harder check").lower()


def test_no_file_says_not_run_yet(tmp_path):
    _put(tmp_path, "attention_signal_2x", _signal("attention_signal_2x"))
    assert "not run yet" in _cell(_run(tmp_path), "attention_signal_2x", "Harder check").lower()


def test_unfinished_file_says_run_not_finished(tmp_path):
    _put(tmp_path, "attention_signal_2x", _signal("attention_signal_2x"))
    data = _wide(3)
    data.update({"verdict": None, "reason": "run not finished"})
    _put(tmp_path, "attention_wide", data)
    cell = _cell(_run(tmp_path), "attention_signal_2x", "Harder check").lower()
    assert "run not finished" in cell
    assert "not run yet" not in cell


def test_unreadable_wide_file_does_not_crash(tmp_path):
    _put(tmp_path, "attention_signal_2x", _signal("attention_signal_2x"))
    (tmp_path / "attention_wide.json").write_text("{broken", encoding="utf-8")
    page = _run(tmp_path)
    assert _cell(page, "attention_signal_2x", "Harder check")


def test_wide_files_are_not_listed_as_signals(tmp_path):
    _put(tmp_path, "attention_signal_2x", _signal("attention_signal_2x"))
    _put(tmp_path, "attention_wide", _wide(20))
    page = _run(tmp_path)
    assert not [ln for ln in _table_rows(page) if "attention_wide.md" in ln]


def test_summary_counts_kept_that_passed_harder_check(tmp_path):
    for n in ("attention_signal_2x", "attention_neighbours_1.5x", "policy_signal_chips"):
        _put(tmp_path, n, _signal(n))
    _put(tmp_path, "fed_days_fed_only", _signal("fed_days_fed_only", "drop"))
    _put(tmp_path, "attention_wide", _wide(20))                         # passed
    _put(tmp_path, "attention_wide_1.5x", _wide(5, verdict="drop"))     # failed
    summary = _summary(_run(tmp_path))
    assert "harder check" in summary.lower()
    assert re.search(r"\b(1|one)\b[^.]*harder check|harder check[^.]*\b(1|one)\b", summary, re.I), summary
    assert re.search(r"\b(3|three)\b", summary)


def test_summary_zero_passed(tmp_path):
    _put(tmp_path, "attention_signal_2x", _signal("attention_signal_2x"))
    summary = _summary(_run(tmp_path))
    assert "harder check" in summary.lower()
    assert re.search(r"\b(0|none|no|zero)\b[^.]*harder check|harder check[^.]*\b(0|none|no|zero)\b", summary, re.I)


def test_page_explains_harder_check(tmp_path):
    _put(tmp_path, "attention_signal_2x", _signal("attention_signal_2x"))
    page = _run(tmp_path)
    prose = [ln for ln in page.splitlines() if ln.strip() and not ln.lstrip().startswith(("|", "#"))]
    assert [ln for ln in prose if "harder check" in ln.lower() and "21" in ln and "6 months" in ln], page


def test_rest_of_page_unchanged(tmp_path):
    _put(tmp_path, "attention_signal_2x", _signal("attention_signal_2x"))
    page = _run(tmp_path)
    header = next(ln for ln in _table_rows(page) if "Signal" in ln and "Verdict" in ln)
    for col in ("Tested against", "Start dates won", "Average change (pp)", "Lowest real-priced share", "Report"):
        assert col in header
    assert "won from 5 of 5 start dates" in _row(page, "attention_signal_2x")
    assert "## Waiting for data" in page
