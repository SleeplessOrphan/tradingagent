"""Task 168: verdicts page ignores README/itself as waiting; multi_start_wide report opens with a summary.
Expected modules: research.signal_verdicts, research.multi_start_wide, research.report_index (unchanged)."""
import json
import re

from research import multi_start_wide as w
from research import report_index as ri
from research import signal_verdicts as sv


def _waiting_names(tmp_path):
    out = tmp_path / "signal_verdicts.md"
    assert sv.main(["--results-dir", str(tmp_path), "--out", str(out)]) == 0
    data = json.loads(out.with_suffix(".json").read_text())
    return sorted(x["name"] for x in data["waiting"]), out.read_text()


def test_readme_and_own_page_not_waiting(tmp_path):
    (tmp_path / "README.md").write_text("# Research results\n\nThe fed study must run first.\n")
    (tmp_path / "real_study.md").write_text("# Real study\n\nThe prices are not there yet. Pull them must run first.\n")
    names, text = _waiting_names(tmp_path)
    assert names == ["real_study"]
    assert "README" not in text and "Real study" in text


def test_second_run_does_not_list_verdicts_page_itself(tmp_path):
    (tmp_path / "real_study.md").write_text("# Real study\n\nThis must run first.\n")
    _waiting_names(tmp_path)
    names, text = _waiting_names(tmp_path)
    assert names == ["real_study"]


def test_readme_only_means_none_waiting(tmp_path):
    (tmp_path / "README.md").write_text("# Index\n\nmust run first\n")
    names, text = _waiting_names(tmp_path)
    assert names == []
    assert "No tests are waiting for data right now." in text


def test_custom_out_name_is_also_left_out(tmp_path):
    (tmp_path / "real_study.md").write_text("# R\n\nThis must run first.\n")
    out = tmp_path / "other_page.md"
    sv.main(["--results-dir", str(tmp_path), "--out", str(out)])
    sv.main(["--results-dir", str(tmp_path), "--out", str(out)])
    names = [x["name"] for x in json.loads(out.with_suffix(".json").read_text())["waiting"]]
    assert names == ["real_study"]


def _row(start, ret, spy, share=0.95):
    return {"start": start, "planned_start": start, "end": "2026-11-27", "return": ret, "spy_return": spy,
            "worst_dip": -0.1, "trades": 10, "real_share": share, "error": None}


def _save(tmp_path):
    res = [{"id": "v9", "name": "v9", "starts": [_row("2024-01-02", 0.10, 0.05), _row("2024-01-03", 0.20, 0.05)]},
           {"id": "v10", "name": "v10", "starts": [_row("2024-01-02", 0.30, 0.05), _row("2024-01-03", 0.40, 0.05)]}]
    out = tmp_path / "multi_start_wide.json"
    w._save(out, res, "test", 2.9, [("2024-01-02", 0), ("2024-01-03", 1)])
    return out, res


def _block(md):
    lines = md.splitlines()
    assert lines[0].startswith("# ") and lines[1] == ""
    blk = []
    for line in lines[2:]:
        if not line.strip():
            break
        blk.append(line.strip())
    return " ".join(blk)


def test_report_opens_with_two_sentence_summary(tmp_path):
    out, _ = _save(tmp_path)
    blk = _block(out.with_suffix(".md").read_text())
    assert not blk.startswith(("#", "|", "-", "*", ">", "`", "+", "<", "Generated"))
    assert len(re.findall(r"[.!?](?:\s|$)", blk)) == 2
    assert "v10" in blk
    assert "35.0%" in blk
    assert "S&P" in blk and "5.0%" in blk
    assert "2" in blk


def test_summary_names_best_version_by_average(tmp_path):
    res = [{"id": "v9", "name": "v9", "starts": [_row("2024-01-02", 0.50, 0.05)]},
           {"id": "v10", "name": "v10", "starts": [_row("2024-01-02", 0.10, 0.05)]}]
    out = tmp_path / "m.json"
    w._save(out, res, "test", 2.9, [("2024-01-02", 0)])
    blk = _block(out.with_suffix(".md").read_text())
    assert "v9" in blk and "v10" not in blk


def test_tables_and_json_unchanged(tmp_path):
    out, res = _save(tmp_path)
    md = out.with_suffix(".md").read_text()
    assert "## Summary" in md and "## Head to head (same start day)" in md and "## Every start day" in md
    assert "| Version | Starts counted | Average | Median | Worst | Best | Beat S&P |" in md
    assert "| 2024-01-02 (one of the original 5) | +10.0% | +30.0% | +5.0% |" in md
    data = json.loads(out.read_text())
    assert set(data) == {"generated_at", "source", "years_from_2_jan", "first", "last", "end", "start_days",
                         "results", "summary"}
    assert data["summary"]["v10"]["average"] == 0.35 and data["results"] == res


def test_index_no_longer_lists_report_as_missing(tmp_path):
    _save(tmp_path)
    idx = ri.build_index(tmp_path, tmp_path / "nothing")
    assert ri.MISSING not in idx
    assert "multi_start_wide.md" in idx


def test_summary_with_no_counted_starts_still_ok(tmp_path):
    res = [{"id": "v9", "name": "v9", "starts": [_row("2024-01-02", 0.10, 0.05, share=0.5)]}]
    out = tmp_path / "m.json"
    w._save(out, res, "test", 2.9, [("2024-01-02", 0)])
    idx = ri.build_index(tmp_path, tmp_path / "nothing")
    assert ri.MISSING not in idx
