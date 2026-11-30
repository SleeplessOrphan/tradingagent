"""Task 83 review: the page built from the real saved signal results in research/results (read only, page in tmp).

Every saved research.signal_test result (a JSON with name, verdict and rows) must appear once, with its own verdict,
and no other study's JSON may appear.
"""
import json
from pathlib import Path

from research import signal_verdicts as sv

RESULTS = Path(__file__).resolve().parents[1] / "research" / "results"


def test_every_saved_signal_result_is_listed(tmp_path):
    out = tmp_path / "signal_verdicts.md"
    sv.main(["--results-dir", str(RESULTS), "--out", str(out)])
    expected = {}
    for p in RESULTS.glob("*.json"):
        if p.name == "signal_verdicts.json":
            continue
        d = json.loads(p.read_text())
        if isinstance(d, dict) and {"name", "verdict", "rows"} <= d.keys():
            expected[d["name"]] = d["verdict"]
    got = {s["name"]: s["verdict"] for s in json.loads(out.with_suffix(".json").read_text())["signals"]}
    assert got == expected
    page = out.read_text()
    table = [ln for ln in page.splitlines() if ln.startswith("| ") and "[report]" in ln]
    assert len(table) == len(expected)
    for n in ("fed_days_fed_only", "fed_days_inflation_and_jobs", "fed_days_all_three"):
        if n in expected:
            assert any(f"{n}.md" in row and "of 5 start dates" in row for row in table), n
