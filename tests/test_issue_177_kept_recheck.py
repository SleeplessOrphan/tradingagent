"""Task 177: research/kept_recheck.py re-runs the four kept signal rules (expected module: research.kept_recheck).

All comparisons are faked: no prices, no network. Assumed hooks: the module imports `signal_test` and calls
`signal_test.compare(make_overlay, name, source=..., years=..., out=...)` at call time, exposes `main(argv)` and
`OUT_DIR` (where results and kept_recheck.md go), and uses attention_signal/attention_neighbours/earnings_days.
"""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from research import attention_neighbours, attention_signal, earnings_days, signal_test
from research import kept_recheck

FIX = Path(__file__).parent / "fixtures" / "issue_177" / "crowd_attention.csv"
NAMES = ["attention_signal_2x", "attention_neighbours_1.5x", "attention_neighbours_2.5x",
         "earnings_days_v1_day_before_and_day_of"]
OLD_CHAMP = {"attention_signal_2x": "v9", "attention_neighbours_1.5x": "v10",
             "attention_neighbours_2.5x": "v11", "earnings_days_v1_day_before_and_day_of": "v12"}
OLD_VERDICT = dict(zip(NAMES, ["keep", "keep", "needs more data", "keep"]))
NEW = {"attention_signal_2x": "keep", "attention_neighbours_1.5x": "drop",
       "attention_neighbours_2.5x": "keep", "earnings_days_v1_day_before_and_day_of": "needs more data"}
DIFFS = [0.012, 0.012, 0.012, 0.012, 0.012]   # average change 1.2 points, ahead on all 5 start dates


def _rows(diff):
    return [{"start": f"2024-01-0{i + 2}", "plain_return": 0.10, "signal_return": 0.10 + diff[i],
             "trades_changed": 3, "plain_real_share": 0.95, "signal_real_share": 0.95} for i in range(5)]


def _result(name, verdict, champ, diff):
    return {"name": name, "verdict": verdict, "reason": "fake reason.", "rows": _rows(diff),
            "champion_version": champ, "champion_model_key": "x"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    out = tmp_path / "results"
    out.mkdir()
    for m in (kept_recheck, signal_test, attention_signal, attention_neighbours, earnings_days):
        monkeypatch.setattr(m, "OUT_DIR", out, raising=False)
    shutil.copy(FIX, out / "crowd_attention.csv")
    monkeypatch.setattr(attention_signal, "INPUT", out / "crowd_attention.csv")
    monkeypatch.setattr(attention_neighbours, "INPUT", out / "crowd_attention.csv")
    monkeypatch.setattr(earnings_days, "earnings_dates",
                        lambda sym: np.array(["2024-01-25", "2024-04-25"], dtype="datetime64[D]"))
    for n in NAMES:
        (out / f"{n}.json").write_text(json.dumps(_result(n, OLD_VERDICT[n], OLD_CHAMP[n], DIFFS)))
    return out


class Fake:
    def __init__(self, out, fail=(), new=NEW):
        self.out, self.fail, self.new = out, set(fail), new
        self.calls, self.overlays, self.seen_report = [], {}, []

    def __call__(self, make_overlay, name, source="auto", years=None, out=None):
        report = self.out / "kept_recheck.md"
        self.seen_report.append(report.read_text() if report.exists() else None)
        self.calls.append(name)
        self.overlays[name] = make_overlay()
        if name in self.fail:
            raise RuntimeError("boom in " + name)
        res = _result(name, self.new[name], "v15", DIFFS)
        path = Path(out) if out else self.out / f"{name}.json"
        path.write_text(json.dumps(res))
        return res


def _run(env, monkeypatch, **kw):
    f = Fake(env, **kw)
    monkeypatch.setattr(signal_test, "compare", f)
    assert kept_recheck.main(["--source", "synthetic"]) in (0, None)
    return f, (env / "kept_recheck.md").read_text()


def _table_rows(text):
    rows = [l for l in text.splitlines() if l.startswith("|") and not re.match(r"^\|[\s\-|:]+$", l)]
    return rows[1:]   # drop the header


def _prose(text):
    return [l for l in text.splitlines() if l.strip() and not l.startswith(("|", "#"))]


def test_one_row_per_rule_old_beside_new(env, monkeypatch):
    f, text = _run(env, monkeypatch)
    assert f.calls == NAMES
    rows = _table_rows(text)
    assert len(rows) == 4
    for row, n in zip(rows, NAMES):
        assert OLD_CHAMP[n] in re.findall(r"v\d+", row)
        assert "v15" in row
        assert OLD_VERDICT[n] in row and NEW[n] in row
        assert row.index(OLD_VERDICT[n]) < row.index("v15")
        assert re.search(r"\b5\b", row) and "1.2" in row   # start dates won and average change


def test_overlays_are_the_studies_own(env, monkeypatch):
    f, _ = _run(env, monkeypatch)
    assert isinstance(f.overlays["attention_signal_2x"], attention_signal.AttentionPause)
    assert f.overlays["attention_signal_2x"].threshold == 2.0
    assert f.overlays["attention_neighbours_1.5x"].threshold == 1.5
    assert f.overlays["attention_neighbours_2.5x"].threshold == 2.5
    e = f.overlays["earnings_days_v1_day_before_and_day_of"]
    assert isinstance(e, earnings_days.EarningsPause) and (e.before, e.after) == (1, 0)


def test_summary_two_sentences_with_keep_count(env, monkeypatch):
    _, text = _run(env, monkeypatch)
    first = _prose(text)[0]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", first.strip()) if s]
    assert len(sentences) == 2
    assert "2" in first and "4" in first
    assert first.strip().endswith(".")
    assert text.index(first) < text.index("|")   # the summary comes before the table


@pytest.mark.parametrize("k", [0, 4])
def test_summary_count_follows_results(env, monkeypatch, k):
    new = {n: ("keep" if i < k else "drop") for i, n in enumerate(NAMES)}
    _, text = _run(env, monkeypatch, new=new)
    first = _prose(text)[0]
    assert str(k) in first and "4" in first


def test_report_exists_after_first_rule(env, monkeypatch):
    f, text = _run(env, monkeypatch)
    # when the second rule starts, the report from the first rule already exists and lists the rest as not run yet
    after_one = f.seen_report[1]
    assert after_one is not None
    assert OLD_VERDICT["attention_signal_2x"] in after_one and "v15" in after_one
    assert after_one.count("not run yet") == 3
    assert "not run yet" not in text


def test_failed_rule_reported_others_continue_old_file_untouched(env, monkeypatch):
    bad = "attention_neighbours_1.5x"
    before = (env / f"{bad}.json").read_bytes()
    f, text = _run(env, monkeypatch, fail=[bad])
    assert f.calls == NAMES
    assert (env / f"{bad}.json").read_bytes() == before
    assert text.count("v15") >= 3
    assert [l for l in _prose(text)[1:] if "1.5x" in l]
    assert "Traceback" not in text
    assert "2" in _prose(text)[0]   # 2x and 2.5x are still kept; the failed one is not counted


def test_failure_of_every_rule_does_not_crash(env, monkeypatch):
    f, text = _run(env, monkeypatch, fail=NAMES)
    for n in NAMES:
        assert json.loads((env / f"{n}.json").read_text())["champion_version"] == OLD_CHAMP[n]
    assert "0" in _prose(text)[0]


def test_missing_attention_table_skips_three_rules(env, monkeypatch):
    (env / "crowd_attention.csv").unlink()
    snap = {n: (env / f"{n}.json").read_bytes() for n in NAMES}
    f, text = _run(env, monkeypatch)
    assert f.calls == ["earnings_days_v1_day_before_and_day_of"]
    assert any("crowd_attention" in l for l in _prose(text))
    for n in NAMES[:3]:
        assert (env / f"{n}.json").read_bytes() == snap[n]


def test_missing_earnings_dates_skips_that_rule(env, monkeypatch):
    monkeypatch.setattr(earnings_days, "earnings_dates", lambda sym: np.array([], dtype="datetime64[D]"))
    snap = (env / f"{NAMES[3]}.json").read_bytes()
    f, text = _run(env, monkeypatch)
    assert f.calls == NAMES[:3]
    assert (env / f"{NAMES[3]}.json").read_bytes() == snap
    assert any("earnings" in l.lower() for l in _prose(text)[1:])


def test_no_old_result_still_runs(env, monkeypatch):
    (env / f"{NAMES[0]}.json").unlink()
    f, text = _run(env, monkeypatch)
    assert f.calls == NAMES
    assert len(_table_rows(text)) == 4
