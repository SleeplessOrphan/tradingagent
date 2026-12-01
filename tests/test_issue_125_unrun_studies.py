"""Tests for the "Studies with no saved results yet" section of the report index.

Expected module: research/report_index.py with
  build_index(results_dir, research_dir=<real research folder>) -> str
  write_index(results_dir, research_dir=<real research folder>) -> Path
  SKIP_MODULES: a list/set/tuple of helper module names at the top of the file
"""
import subprocess
import sys
from pathlib import Path

from research import report_index
from research.report_index import build_index, write_index

SECTION = "Studies with no saved results yet"
ROOT = Path(__file__).resolve().parents[1]
HELPERS = ("signal_test", "report_index", "signal_verdicts", "scoreboard", "chain_snapshot")


def _w(d: Path, name: str, text: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(text, encoding="utf-8")


def _study(d: Path, name: str, doc: str) -> None:
    _w(d, name + ".py", '"""' + doc + '\n\nMore detail here.\n"""\n\n\ndef main():\n    pass\n')


def _section(text: str) -> str:
    assert SECTION in text
    rest = text.split(SECTION, 1)[1]
    return rest.split("\n## ", 1)[0]


def _opening(text: str) -> str:
    return text.split("## ")[0]


def _setup(tmp_path):
    rd, res = tmp_path / "research", tmp_path / "res"
    _study(rd, "alpha", "Alpha tests apples.")
    _study(rd, "beta", "Beta tests bananas.")
    _study(rd, "gamma", "Gamma tests grapes.")
    _w(rd, "__init__.py", "")
    _w(res, "alpha.md", "# Alpha\n\nAlpha summary here.\n")
    _w(res, "beta_extra.json", "{}")
    return rd, res


def test_only_unrun_study_listed(tmp_path):
    rd, res = _setup(tmp_path)
    sec = _section(build_index(res, research_dir=rd))
    assert "gamma" in sec
    assert "Gamma tests grapes." in sec
    assert "python -m research.gamma" in sec
    assert "alpha" not in sec.lower()
    assert "beta" not in sec.lower()
    assert "More detail here" not in sec


def test_json_only_results_count_as_having_results(tmp_path):
    rd, res = _setup(tmp_path)
    sec = _section(build_index(res, research_dir=rd))
    assert "python -m research.beta" not in sec


def test_helpers_in_skip_list_never_listed(tmp_path):
    rd, res = _setup(tmp_path)
    for h in HELPERS:
        _study(rd, h, "Helper " + h + ".")
    sec = _section(build_index(res, research_dir=rd))
    for h in HELPERS:
        assert h not in sec
    assert "gamma" in sec
    assert {"__init__", *HELPERS} <= set(report_index.SKIP_MODULES)


def test_module_without_main_is_not_a_study(tmp_path):
    rd, res = _setup(tmp_path)
    _w(rd, "libonly.py", '"""A library without main."""\n\nX = 1\n')
    sec = _section(build_index(res, research_dir=rd))
    assert "libonly" not in sec
    assert "gamma" in sec


def test_prefix_match_counts_as_results(tmp_path):
    rd, res = _setup(tmp_path)
    _w(res, "gamma_tariff.json", "{}")
    assert "python -m research.gamma" not in build_index(res, research_dir=rd)


def test_other_results_do_not_hide_unrun_study(tmp_path):
    rd, res = tmp_path / "research", tmp_path / "res"
    _study(rd, "gamma", "Gamma tests grapes.")
    _w(res, "other.md", "# Other\n\nOther summary.\n")
    assert "python -m research.gamma" in _section(build_index(res, research_dir=rd))


def test_opening_paragraph_states_count(tmp_path):
    rd, res = _setup(tmp_path)
    assert "1 stud" in _opening(build_index(res, research_dir=rd))
    _study(rd, "delta", "Delta tests dates.")
    assert "2 stud" in _opening(build_index(res, research_dir=rd))


def test_all_have_results_says_so(tmp_path):
    rd, res = _setup(tmp_path)
    _w(res, "gamma.md", "# Gamma\n\nGamma summary.\n")
    text = build_index(res, research_dir=rd)
    sec = _section(text)
    assert "python -m research." not in sec
    assert "every" in sec.lower() or "all" in sec.lower()
    opening = _opening(text).lower()
    assert "0 stud" in opening or "no stud" in opening


def test_empty_results_folder_lists_every_study(tmp_path):
    rd = tmp_path / "research"
    _study(rd, "alpha", "Alpha tests apples.")
    _study(rd, "gamma", "Gamma tests grapes.")
    text = build_index(tmp_path / "missing", research_dir=rd)
    sec = _section(text)
    assert "python -m research.alpha" in sec and "python -m research.gamma" in sec
    assert "2 stud" in text


def test_write_index_missing_folder_works(tmp_path):
    rd = tmp_path / "research"
    _study(rd, "alpha", "Alpha tests apples.")
    path = write_index(tmp_path / "new" / "res", research_dir=rd)
    assert path.read_text(encoding="utf-8").count("python -m research.alpha") == 1


def test_description_pipe_is_escaped_and_one_row(tmp_path):
    rd, res = tmp_path / "research", tmp_path / "res"
    _study(rd, "gamma", "Gamma | tests grapes.")
    sec = _section(build_index(res, research_dir=rd))
    rows = [ln for ln in sec.splitlines() if "research.gamma" in ln]
    assert len(rows) == 1
    assert "Gamma \\| tests grapes." in rows[0]


def test_real_folder_lists_calm_size_and_trump_signal_when_unsaved(tmp_path):
    sec = _section(build_index(tmp_path / "empty"))
    assert "python -m research.calm_size" in sec
    assert "python -m research.trump_signal" in sec
    assert "python -m research.chain_snapshot" not in sec


def test_cli_runs():
    r = subprocess.run([sys.executable, "-m", "research.report_index"], cwd=ROOT,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
