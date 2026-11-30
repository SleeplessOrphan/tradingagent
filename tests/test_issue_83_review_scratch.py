"""Task 83 review: edge cases for the signal verdicts page (one start date, capitalised verdict, no report yet)."""
import json

from research import signal_verdicts as sv


def _write(path, name, verdict, rows):
    path.write_text(json.dumps({"name": name, "verdict": verdict, "reason": "Made up.", "rows": rows}))


def test_single_row_and_capitalised_verdict(tmp_path):
    res = tmp_path / "res"
    res.mkdir()
    _write(res / "sig_one.json", "sig_one", "Drop",
           [{"plain_return": 0.1, "signal_return": 0.2, "plain_real_share": 0.95, "signal_real_share": 0.91}])
    _write(res / "sig_two.json", "sig_two", "keep",
           [{"plain_return": 0.1, "signal_return": 0.2, "plain_real_share": 0.95, "signal_real_share": 0.96}] * 5)
    out = res / "signal_verdicts.md"
    sv.main(["--results-dir", str(res), "--out", str(out)])
    rows = [ln for ln in out.read_text().splitlines() if ln.startswith("| ") and "report" in ln]
    assert len(rows) == 2
    assert "sig_two.md" in rows[0] and "sig_one.md" in rows[1]      # keep first, "Drop" still sorted as drop
    assert "1 of 1" in rows[1] and "91.0%" in rows[1] and "+10.0" in rows[1]
    data = json.loads(out.with_suffix(".json").read_text())
    assert data["tested"] == 2 and data["kept"] == 1
