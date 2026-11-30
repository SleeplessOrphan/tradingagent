"""Tests for the plain-English report index.

Expected module: research/report_index.py with
  write_index(results_dir) -> Path   # writes <results_dir>/README.md, returns its path
  build_index(results_dir) -> str    # the same page as text
"""
from pathlib import Path

from research.report_index import build_index, write_index

MISSING = "Reports missing a plain-English summary"


def _w(d: Path, name: str, text: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(text, encoding="utf-8")


def _three(d: Path) -> None:
    _w(d, "alpha.md", "# Alpha study\n\nAlpha looks at apples. It found they are red.\n\n## Details\n\nMore.\n")
    _w(d, "beta.md", "# Beta study\n\nBeta looks at bananas. They are yellow.\n")
    _w(d, "gamma.md", "# Gamma study\n\nGamma looks at grapes. They are purple.\n")


def test_lists_all_three_with_titles_and_summaries(tmp_path):
    _three(tmp_path)
    path = write_index(tmp_path)
    assert path == tmp_path / "README.md"
    text = path.read_text(encoding="utf-8")
    for t in ("Alpha study", "Beta study", "Gamma study"):
        assert t in text
    assert "Alpha looks at apples. It found they are red." in text
    assert "Beta looks at bananas." in text
    assert "Gamma looks at grapes." in text
    assert "More." not in text
    assert build_index(tmp_path).strip() == text.strip()


def test_table_only_report_listed_as_missing(tmp_path):
    _three(tmp_path)
    _w(tmp_path, "tabley.md", "# Tabley\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n")
    text = write_index(tmp_path).read_text(encoding="utf-8")
    assert MISSING in text
    after = text.split(MISSING, 1)[1]
    assert "Tabley" in after or "tabley.md" in after
    for ok in ("Alpha study", "Beta study", "Gamma study"):
        assert ok not in after
    assert "| 1 | 2 |" not in text


def test_all_summarised_means_no_missing_entries(tmp_path):
    _three(tmp_path)
    text = write_index(tmp_path).read_text(encoding="utf-8")
    after = text.split(MISSING, 1)[1] if MISSING in text else ""
    for t in ("Alpha study", "Beta study", "Gamma study"):
        assert t not in after


def test_verdict_shown(tmp_path):
    _w(tmp_path, "v.md", "# Verdicty\n\nIt tried a thing. It worked.\n\nVerdict: keep\n")
    _w(tmp_path, "w.md", "# Other\n\nIt tried. It failed.\n\nVerdict: needs more data\n")
    _w(tmp_path, "x.md", "# Plain\n\nNothing decided here. Really.\n")
    text = write_index(tmp_path).read_text(encoding="utf-8")
    rows = {}
    for line in text.splitlines():
        for t in ("Verdicty", "Other", "Plain"):
            if t in line:
                rows[t] = line
    assert "keep" in rows["Verdicty"].lower()
    assert "needs more data" in rows["Other"].lower()
    assert "keep" not in rows["Plain"].lower() and "drop" not in rows["Plain"].lower()


def test_generated_date_shown_when_present(tmp_path):
    _w(tmp_path, "g.md", "# Gen\n\nSummary one. Summary two.\n\nGenerated: 2026-05-17 10:00 UTC\n")
    text = write_index(tmp_path).read_text(encoding="utf-8")
    assert "2026-05-17" in text


def test_index_excludes_itself_and_non_markdown(tmp_path):
    _three(tmp_path)
    _w(tmp_path, "data.json", '{"x": 1}')
    _w(tmp_path, "data.csv", "a,b\n1,2\n")
    first = write_index(tmp_path).read_text(encoding="utf-8")
    second = write_index(tmp_path).read_text(encoding="utf-8")
    assert first == second
    assert second.count("Alpha study") == 1
    assert "data.json" not in second and "data.csv" not in second


def test_empty_folder(tmp_path):
    text = write_index(tmp_path).read_text(encoding="utf-8")
    assert "no results have been saved yet" in text.lower()


def test_missing_folder(tmp_path):
    d = tmp_path / "nope"
    text = write_index(d).read_text(encoding="utf-8")
    assert "no results have been saved yet" in text.lower()


def test_opening_paragraph_before_rows(tmp_path):
    _three(tmp_path)
    text = write_index(tmp_path).read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert lines[0].startswith("#")
    assert "Alpha study" not in lines[1]
    assert len(lines[1]) > 40


def test_heading_only_report_is_missing(tmp_path):
    _w(tmp_path, "h.md", "# Lonely heading\n")
    text = write_index(tmp_path).read_text(encoding="utf-8")
    assert "Lonely heading" in text.split(MISSING, 1)[1]
