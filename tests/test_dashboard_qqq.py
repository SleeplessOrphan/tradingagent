import json

from agent.dashboard import _qqq_curve


def test_qqq_line_starts_with_the_same_money_as_the_sp(tmp_path):
    (tmp_path / "playbook.json").write_text(json.dumps({"benchmarks": {"qqq": [
        ["2023-12-29", 400.0], ["2024-01-02", 400.0], ["2024-01-03", 410.0], ["2024-01-05", 420.0]]}}))
    spy = [["2024-01-02", 100000.0], ["2024-01-03", 99000.0], ["2024-01-04", 99500.0], ["2024-01-05", 101000.0]]
    q = _qqq_curve(tmp_path, spy)
    assert q == [["2024-01-02", 100000.0], ["2024-01-03", 102500.0], ["2024-01-04", 102500.0], ["2024-01-05", 105000.0]]


def test_no_playbook_or_late_start_means_no_line(tmp_path):
    spy = [["2024-01-02", 100000.0], ["2024-01-03", 99000.0]]
    assert _qqq_curve(tmp_path, spy) == []
    (tmp_path / "playbook.json").write_text(json.dumps({"benchmarks": {"qqq": [["2024-01-03", 1.0]]}}))
    assert _qqq_curve(tmp_path, spy) == []
