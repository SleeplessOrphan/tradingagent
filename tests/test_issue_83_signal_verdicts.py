"""Task 83: one plain-English page with every signal test's verdict side by side.

Expected module: research/signal_verdicts.py (run as `python -m research.signal_verdicts`) with
  main(argv=None)   argv: --results-dir DIR (default research/results) and --out PATH (default
                    research/results/signal_verdicts.md). --out is the path of the Markdown page; the JSON copy is
                    written beside it with the same name and a .json ending (PATH.with_suffix(".json")).
                    It only reads saved results (no backtest, no network).

What the page must hold (tests read it as text):
  - Only a title (lines starting with "#") may come before the opening summary paragraph. That paragraph is exactly
    two sentences and says how many signals were tested and how many were kept (digits or words).
  - One line (not a table row) explains what "keep", "drop" and "needs more data" mean.
  - One table row (a line starting with "|") per signal test. A signal test is a JSON file in the results folder
    with "name", "verdict" and "rows" keys, as written by research.signal_test.compare. Every other JSON file
    (other studies, lists, broken files, the page's own JSON) is skipped without an error.
    Each row has: a readable name (not the raw file name with underscores), the verdict (taken from the file),
    "N of 5" start dates won (a start date is won when signal_return > plain_return; a tie is not a win),
    the average of (signal_return - plain_return) in percentage points (shown with 1 or 2 decimals, negative
    numbers with a minus sign), the lowest real-priced share across all its runs (plain and with-signal, the same
    runs research.signal_test.decide checks) as a percentage with 1 or 2 decimals, and a Markdown link to the
    signal's own report <name-of-json-file>.md, written so that it resolves from the page's folder.
  - Rows are sorted: keep first, then needs more data, then drop.
  - With no signal results, the page says in a plain sentence that no signals have been tested yet.
  - The JSON file holds one object per signal with at least its "name" (the JSON file's "name") and "verdict".

The saved Fed day results are copied from research/results on main into tests/fixtures/issue_83/fed_days/.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from research import signal_verdicts as sv     # expected module: research/signal_verdicts.py

ROOT = Path(__file__).resolve().parents[1]
FED = Path(__file__).parent / "fixtures" / "issue_83" / "fed_days"
FED_NAMES = ["fed_days_fed_only", "fed_days_inflation_and_jobs", "fed_days_all_three"]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


# ---------- helpers ----------

def _run(results: Path, out: Path) -> str:
    sv.main(["--results-dir", str(results), "--out", str(out)])
    assert out.is_file(), "the page was not written to --out"
    return out.read_text(encoding="utf-8")


def _rows_of(page: str) -> list[str]:
    return [ln for ln in page.splitlines() if ln.lstrip().startswith("|")]


def _row_for(page: str, out: Path, report: Path) -> str:
    """The single table row whose link points at `report` (resolved from the page's folder)."""
    hits = []
    for ln in _rows_of(page):
        for target in LINK.findall(ln):
            t = target.split("#")[0]
            if (out.parent / t).resolve() == report.resolve():
                hits.append(ln)
                break
    assert len(hits) == 1, f"expected exactly one table row linking to {report.name}, found {len(hits)}:\n{page}"
    return hits[0]


def _no_links(row: str) -> str:
    return LINK.sub(" ", row).replace("−", "-")


def _has_pp(row: str, value: float) -> bool:
    """value (percentage points) shown with 1 or 2 decimals and the right sign."""
    text = _no_links(row)
    for dec in (1, 2):
        mag = f"{abs(value):.{dec}f}"
        if float(mag) == 0:
            pat = rf"(?<![\d.])[+-]?{re.escape(mag)}(?![\d])"
        elif value < 0:
            pat = rf"(?<![\d.])-\s?{re.escape(mag)}(?![\d])"
        else:
            pat = rf"(?<![\d.\-])\+?{re.escape(mag)}(?![\d])"
        if re.search(pat, text):
            return True
    return False


def _has_pct(row: str, share: float) -> bool:
    text = _no_links(row)
    return any(re.search(rf"(?<![\d.]){re.escape(f'{share * 100:.{d}f}')}\s?%", text) for d in (1, 2))


def _summary(page: str) -> str:
    """First paragraph after an optional title."""
    para: list[str] = []
    for ln in page.splitlines():
        s = ln.strip()
        if not para:
            if not s or s.startswith("#"):
                continue
            para.append(s)
        else:
            if not s:
                break
            para.append(s)
    return " ".join(para)


def _sentences(text: str) -> int:
    return len(re.findall(r"[.!?](?=\s|$)", text.strip()))


def _objects(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _objects(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _objects(v)


def _signal(path: Path, name: str, verdict: str, plain: list, signal: list, shares: list, reason: str = "Made up."):
    rows = []
    for i, (p, s, sh) in enumerate(zip(plain, signal, shares)):
        ps, ss = sh if isinstance(sh, tuple) else (sh, sh)
        rows.append({"start": f"2024-01-0{i + 2}", "plain_return": p, "signal_return": s, "spy_return": 0.2,
                     "plain_dip": -0.1, "signal_dip": -0.1, "plain_trades": 50, "signal_trades": 48,
                     "plain_real_share": ps, "signal_real_share": ss, "trades_changed": 10})
    path.write_text(json.dumps({"name": name, "verdict": verdict, "reason": reason, "rows": rows}, indent=1))
    path.with_suffix(".md").write_text(f"# Signal test: {name}\n\nA report.\n")


def _fed_dir(tmp_path: Path) -> Path:
    res = tmp_path / "results"
    res.mkdir()
    for n in FED_NAMES:
        shutil.copy(FED / f"{n}.json", res / f"{n}.json")
        (res / f"{n}.md").write_text(f"# Signal test: {n}\n\nA report.\n")
    (res / "fed_days.md").write_text("# Does pausing before Fed days help?\n\nIt does not.\n")
    (res / "market_types.json").write_text(json.dumps(
        {"rule": {"jumpy_vol": 0.15}, "quarters": [{"quarter": "2024Q1", "kind": "smooth"}]}))
    return res


def _fruit_dir(tmp_path: Path) -> Path:
    """Four made-up signals: one keep, one needs more data, two drops (file order is not verdict order)."""
    res = tmp_path / "fruit"
    res.mkdir()
    _signal(res / "sig_apple.json", "sig_apple", "drop", [0.2] * 5, [0.1] * 5, [0.93] * 5)
    # 2 wins, 2 ties (not wins), 1 loss; average change +0.6 pp
    _signal(res / "sig_banana.json", "sig_banana", "needs more data",
            [0.1, 0.2, 0.3, 0.4, 0.5], [0.12, 0.2, 0.3, 0.43, 0.48], [0.95] * 5)
    # 4 wins, average change +3.0 pp, lowest real share is a plain run (90.5%), not a with-signal run
    _signal(res / "sig_cherry.json", "sig_cherry", "keep",
            [0.10, 0.20, 0.30, 0.10, 0.20], [0.15, 0.25, 0.28, 0.13, 0.24],
            [0.97, (0.905, 0.96), 0.97, 0.97, 0.97])
    # one run with no real-price share recorded
    _signal(res / "sig_date.json", "sig_date", "drop",
            [0.3, 0.3, 0.3, 0.3, 0.3], [0.31, 0.2, 0.2, 0.2, 0.2], [0.95, None, 0.95, 0.95, 0.95])
    return res


def _fed_expect(name: str) -> tuple[int, float, float]:
    d = json.loads((FED / f"{name}.json").read_text())
    rows = d["rows"]
    wins = sum(1 for r in rows if r["signal_return"] > r["plain_return"])
    change = sum(r["signal_return"] - r["plain_return"] for r in rows) / len(rows) * 100
    low = min(r[k] for r in rows for k in ("plain_real_share", "signal_real_share"))
    return wins, change, low


# ---------- the saved Fed day results ----------

def test_fed_days_three_variants_listed_with_verdict_and_wins(tmp_path):
    res = _fed_dir(tmp_path)
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    assert "start date" in page.lower()
    assert "won" in page.lower()
    for n in FED_NAMES:
        row = _row_for(page, out, res / f"{n}.md")
        wins, _, _ = _fed_expect(n)
        assert "drop" in row.lower(), f"{n}: verdict missing from row {row!r}"
        assert re.search(rf"(?<!\d){wins} of 5(?!\d)", row), f"{n}: expected '{wins} of 5' in {row!r}"
    assert len([r for r in _rows_of(page) if LINK.search(r)]) == 3


def test_fed_days_known_numbers(tmp_path):
    # worked out by hand from the saved results: wins 1, 1, 0; changes -7.5, -5.6, -11.8 pp; lowest 93.2, 93.0, 93.0 %
    res = _fed_dir(tmp_path)
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    known = {"fed_days_fed_only": (1, -7.5, 93.2), "fed_days_inflation_and_jobs": (1, -5.6, 93.0),
             "fed_days_all_three": (0, -11.8, 93.0)}
    for n, (wins, change, low) in known.items():
        w, c, s = _fed_expect(n)
        assert (w, round(c, 1), round(s * 100, 1)) == (wins, change, low)
        row = _row_for(page, out, res / f"{n}.md")
        assert _has_pp(row, c), f"{n}: average change {c:.2f} pp not shown in {row!r}"
        assert _has_pct(row, s), f"{n}: lowest real share {s:.2%} not shown in {row!r}"


def test_fed_rows_use_readable_names(tmp_path):
    res = _fed_dir(tmp_path)
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    for n in FED_NAMES:
        row = _no_links(_row_for(page, out, res / f"{n}.md"))
        assert n not in row, f"raw file name used as the name: {row!r}"
        assert "fed" in row.lower() or "inflation" in row.lower(), row


def test_page_explains_percentage_points(tmp_path):
    res = _fed_dir(tmp_path)
    page = _run(res, res / "signal_verdicts.md")
    assert "percentage point" in page.lower() or re.search(r"\bpp\b", page)


def test_summary_two_sentences_fed(tmp_path):
    res = _fed_dir(tmp_path)
    page = _run(res, res / "signal_verdicts.md")
    s = _summary(page)
    assert s and not s.startswith("|") and not s.startswith(("-", "*"))
    assert _sentences(s) == 2, f"summary should be two sentences: {s!r}"
    low = s.lower()
    assert re.search(r"\b(3|three)\b", low), s
    assert re.search(r"\b(0|no|none|zero)\b", low), s
    assert "kept" in low or "keep" in low, s


def test_meaning_of_verdicts_in_one_line(tmp_path):
    res = _fed_dir(tmp_path)
    page = _run(res, res / "signal_verdicts.md")
    lines = [ln.lower() for ln in page.splitlines() if not ln.lstrip().startswith("|")]
    assert any("keep" in ln and "drop" in ln and "needs more data" in ln for ln in lines), page


def test_json_written_beside_page(tmp_path):
    res = _fed_dir(tmp_path)
    out = res / "signal_verdicts.md"
    _run(res, out)
    data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    found = {o["name"]: o.get("verdict") for o in _objects(data) if isinstance(o.get("name"), str)}
    for n in FED_NAMES:
        assert found.get(n) == "drop", f"{n} missing from the JSON or wrong verdict: {found}"
    assert "market_types" not in found


# ---------- sorting, counting and the real-share rule ----------

def test_rows_sorted_keep_then_more_data_then_drop(tmp_path):
    res = _fruit_dir(tmp_path)
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    rows = _rows_of(page)
    pos = {n: rows.index(_row_for(page, out, res / f"{n}.md")) for n in ("sig_apple", "sig_banana", "sig_cherry", "sig_date")}
    assert pos["sig_cherry"] < pos["sig_banana"] < pos["sig_apple"]
    assert pos["sig_banana"] < pos["sig_date"]
    assert "keep" in _no_links(rows[pos["sig_cherry"]]).lower()
    assert "needs more data" in _no_links(rows[pos["sig_banana"]]).lower()
    for n in ("sig_apple", "sig_date"):
        assert "drop" in _no_links(rows[pos[n]]).lower()


def test_ties_are_not_wins_and_change_sign(tmp_path):
    res = _fruit_dir(tmp_path)
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    banana = _row_for(page, out, res / "sig_banana.md")
    assert re.search(r"(?<!\d)2 of 5(?!\d)", banana), banana
    assert _has_pp(banana, 0.6), banana
    assert _has_pct(banana, 0.95), banana
    cherry = _row_for(page, out, res / "sig_cherry.md")
    assert re.search(r"(?<!\d)4 of 5(?!\d)", cherry), cherry
    assert _has_pp(cherry, 3.0), cherry
    apple = _row_for(page, out, res / "sig_apple.md")
    assert re.search(r"(?<!\d)0 of 5(?!\d)", apple), apple
    assert _has_pp(apple, -10.0), apple
    assert _has_pct(apple, 0.93), apple


def test_lowest_share_counts_plain_runs_too(tmp_path):
    res = _fruit_dir(tmp_path)
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    cherry = _row_for(page, out, res / "sig_cherry.md")
    assert _has_pct(cherry, 0.905), cherry
    assert not _has_pct(cherry, 0.96) and not _has_pct(cherry, 0.97), cherry


def test_missing_real_share_does_not_crash(tmp_path):
    res = _fruit_dir(tmp_path)
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    row = _row_for(page, out, res / "sig_date.md")
    assert re.search(r"(?<!\d)1 of 5(?!\d)", row), row


def test_summary_counts_tested_and_kept(tmp_path):
    res = _fruit_dir(tmp_path)
    page = _run(res, res / "signal_verdicts.md")
    s = _summary(page)
    assert _sentences(s) == 2, s
    low = s.lower()
    assert re.search(r"\b(4|four)\b", low), s
    assert re.search(r"\b(1|one)\b", low), s
    assert "kept" in low or "keep" in low, s


# ---------- other files in the results folder ----------

def test_other_json_files_are_skipped_quietly(tmp_path):
    res = _fed_dir(tmp_path)
    (res / "zz_gate_check.json").write_text(json.dumps(
        {"challenger": "c1", "verdict": {"starts": 5, "passed": True}, "starts": []}))
    (res / "zz_no_rows.json").write_text(json.dumps({"name": "zz_no_rows", "verdict": "keep"}))
    (res / "zz_list.json").write_text(json.dumps([{"name": "zz_x", "verdict": "keep", "rows": []}]))
    (res / "zz_broken.json").write_text("{not json at all")
    (res / "zz_empty.json").write_text("")
    (res / "zz_notes.csv").write_text("a,b\n1,2\n")
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    linked = [r for r in _rows_of(page) if LINK.search(r)]
    assert len(linked) == 3, page
    low = page.lower()
    assert "zz" not in low, f"other files should have been skipped:\n{page}"
    assert "market_types" not in low and "market types" not in low, page


def test_running_twice_does_not_read_its_own_output(tmp_path):
    res = _fed_dir(tmp_path)
    out = res / "signal_verdicts.md"
    first = _run(res, out)
    second = _run(res, out)
    assert len([r for r in _rows_of(second) if LINK.search(r)]) == 3
    assert _summary(first) == _summary(second)
    assert "signal_verdicts" not in _no_links("\n".join(_rows_of(second)))


def test_page_can_be_written_elsewhere(tmp_path):
    res = _fed_dir(tmp_path)
    out = tmp_path / "elsewhere" / "page.md"
    out.parent.mkdir()
    page = _run(res, out)
    assert out.with_suffix(".json").is_file()
    for n in FED_NAMES:
        _row_for(page, out, res / f"{n}.md")       # links still resolve from the page's own folder
    assert not (res / "signal_verdicts.md").exists()


# ---------- nothing tested yet ----------

def _says_none_tested(page: str) -> bool:
    for sentence in re.split(r"(?<=[.!?])\s+", page.replace("\n", " ")):
        low = sentence.lower()
        if "tested" in low and "yet" in low and re.search(r"\b(no|not|none|nothing)\b", low):
            return True
    return False


def test_empty_folder_says_nothing_tested_yet(tmp_path):
    res = tmp_path / "empty"
    res.mkdir()
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    assert _says_none_tested(page), page
    assert not [r for r in _rows_of(page) if LINK.search(r)]
    json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))


def test_only_other_studies_counts_as_empty(tmp_path):
    res = tmp_path / "others"
    res.mkdir()
    (res / "market_types.json").write_text(json.dumps({"rule": {}, "quarters": []}))
    (res / "market_types.md").write_text("# Market types\n\nSmooth and jumpy.\n")
    out = res / "signal_verdicts.md"
    page = _run(res, out)
    assert _says_none_tested(page), page
    assert "market_types" not in page.lower() and "market types" not in page.lower()


def test_runs_as_a_module(tmp_path):
    res = _fed_dir(tmp_path)
    out = tmp_path / "cli" / "signal_verdicts.md"
    out.parent.mkdir()
    proc = subprocess.run([sys.executable, "-m", "research.signal_verdicts", "--results-dir", str(res), "--out", str(out)],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    page = out.read_text(encoding="utf-8")
    for n in FED_NAMES:
        _row_for(page, out, res / f"{n}.md")
    assert out.with_suffix(".json").is_file()
