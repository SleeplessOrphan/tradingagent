"""Task 37: research/multi_start.py replays every promoted version from the 5 start dates.

Expected module: research.multi_start (main(argv) with --source/--years/--only/--out; OUT = default results path).
The child process (python -m agent.regimes --worker ... --out FILE) is faked by patching subprocess.run, so the
tests run offline and fast. One end-to-end test runs the real keyless child on synthetic prices.

Assumed results file shape (see .pipeline/questions.md):
  {"generated_at": str, "start_dates": [5 ISO dates],
   "results": [{"id": "v8", "starts": [{"start","end","return","spy_return","worst_dip","trades","real_share","error"} x5]}]}
"""
import json
import re
import subprocess
from pathlib import Path

import pytest

from agent import regimes
from research import multi_start as ms

DATES = ["2024-01-02", "2024-01-04", "2024-01-09", "2024-01-17", "2024-01-24"]


def _result(i, real=True):
    pricing = {"option_prices": "real" if real else "estimated", "trades": 10,
               "trades_in_real_period": 10, "trades_real_priced": 9}
    return {"full": {"total_return": 0.10 + i / 100, "max_drawdown": -0.05 - i / 100, "trades": 10 + i},
            "pricing": pricing, "spy_return": 0.2 + i / 100, "windows": [], "wf_score": 1.0, "dev_score": 1.0,
            "period": ["2024-01-02", "2025-06-30"], "curve": [["2024-01-02", 100000.0]]}


class FakeChild:
    """Stands in for subprocess.run of the keyless child; records calls and the results file seen at each call."""

    def __init__(self, out, fail_files=(), real=True, timeout_files=()):
        self.out, self.fail_files, self.real, self.timeout_files = out, set(fail_files), real, set(timeout_files)
        self.calls, self.seen = [], []

    def __call__(self, cmd, *a, **kw):
        cmd = [str(c) for c in cmd]
        if "--worker" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        job = json.loads(Path(cmd[cmd.index("--job") + 1]).read_text())
        years = float(cmd[cmd.index("--years") + 1]) if "--years" in cmd else None
        self.calls.append((job["file"], years))
        self.seen.append(json.loads(self.out.read_text()) if self.out.exists() else None)
        if job["file"] in self.timeout_files:
            raise subprocess.TimeoutExpired(cmd, 1)
        o = Path(cmd[cmd.index("--out") + 1])
        if job["file"] in self.fail_files:
            o.write_text(json.dumps({"error": "ValueError: boom", "traceback": "Traceback ..."}))
        else:
            n = sum(1 for f, _ in self.calls if f == job["file"]) - 1
            o.write_text(json.dumps(_result(n, self.real)))
        return subprocess.CompletedProcess(cmd, 0, "", "")


def _run(tmp_path, monkeypatch, only="v8,v9", **kw):
    out = tmp_path / "ms.json"
    fake = FakeChild(out, **kw)
    monkeypatch.setattr(subprocess, "run", fake)
    argv = ["--source", "synthetic", "--years", "0.5", "--out", str(out)]
    if only:
        argv += ["--only", only]
    assert ms.main(argv) in (0, None)
    return json.loads(out.read_text()), fake


def _entry(data, vid):
    hits = [e for e in data["results"] if e["id"] == vid]
    assert len(hits) == 1
    return hits[0]


def test_package_and_default_output_path():
    assert (Path(ms.__file__).parent / "__init__.py").exists()
    assert Path(ms.OUT).as_posix().endswith("research/results/multi_start.json")


def test_one_entry_per_version_with_five_rows(tmp_path, monkeypatch):
    data, fake = _run(tmp_path, monkeypatch)
    assert data["start_dates"] == DATES
    assert data["generated_at"]
    assert sorted(e["id"] for e in data["results"]) == ["v8", "v9"]
    for e in data["results"]:
        assert len(e["starts"]) == 5
    assert len(fake.calls) == 10


def test_row_fields(tmp_path, monkeypatch):
    data, _ = _run(tmp_path, monkeypatch)
    rows = _entry(data, "v8")["starts"]
    for r in rows:
        assert not r.get("error")
        assert r["end"] == "2025-06-30"
        assert isinstance(r["start"], str)
        assert r["return"] == pytest.approx(0.10, abs=0.06)
        assert r["spy_return"] == pytest.approx(0.20, abs=0.06)
        assert r["worst_dip"] < 0
        assert r["trades"] >= 10
        assert r["real_share"] == pytest.approx(0.9)
    # values come from the child's result for that very start date, not copied between rows
    assert len({r["return"] for r in rows}) == 5
    assert len({r["spy_return"] for r in rows}) == 5


def test_real_share_empty_for_estimated_prices(tmp_path, monkeypatch):
    data, _ = _run(tmp_path, monkeypatch, real=False)
    for e in data["results"]:
        for r in e["starts"]:
            assert r["real_share"] is None
            assert r["return"] is not None


def test_later_start_means_shorter_replay(tmp_path, monkeypatch):
    _, fake = _run(tmp_path, monkeypatch, only="v8")
    years = [y for _, y in fake.calls]
    assert len(years) == 5 and all(y is not None for y in years)
    assert all(a > b for a, b in zip(years, years[1:]))          # 2, 4, 9, 17, 24 Jan: strictly later each time
    assert 0.03 < years[0] - years[-1] < 0.09                   # about 15 trading days = 0.06 years


def test_failed_version_gets_error_rows_and_study_continues(tmp_path, monkeypatch):
    bad = regimes.VERSIONS["v8"][1]
    data, _ = _run(tmp_path, monkeypatch, fail_files=[bad])
    e8, e9 = _entry(data, "v8"), _entry(data, "v9")
    assert len(e8["starts"]) == 5
    for r in e8["starts"]:
        assert isinstance(r["error"], str) and r["error"].strip()
        assert "Traceback" not in r["error"]
        assert r.get("return") is None
    assert len(e9["starts"]) == 5 and not any(r.get("error") for r in e9["starts"])


def test_timeout_is_an_error_row_not_a_crash(tmp_path, monkeypatch):
    bad = regimes.VERSIONS["v9"][1]
    data, _ = _run(tmp_path, monkeypatch, timeout_files=[bad])
    assert all(isinstance(r["error"], str) and r["error"] for r in _entry(data, "v9")["starts"])
    assert not any(r.get("error") for r in _entry(data, "v8")["starts"])


def test_results_saved_after_each_version(tmp_path, monkeypatch):
    data, fake = _run(tmp_path, monkeypatch)
    # before the very first replay nothing complete exists; by the last replay a finished version is already on disk
    assert not (fake.seen[0] or {}).get("results")
    last = fake.seen[-1]
    assert last is not None
    done = [e for e in last["results"] if len(e["starts"]) == 5]
    assert len(done) >= 1
    assert last["generated_at"] and last["start_dates"] == DATES


def test_all_promoted_versions_by_default(tmp_path, monkeypatch):
    data, _ = _run(tmp_path, monkeypatch, only=None)
    ids = [e["id"] for e in data["results"]]
    expected = {k for k, j in regimes.jobs().items() if j["kind"] == "version" and re.fullmatch(r"v\d+", k)}
    assert set(ids) == expected and len(ids) == len(set(ids))
    assert not any(i.startswith("v8_") for i in ids)            # forecaster experiments are not promoted versions


def test_only_filters_to_one_version(tmp_path, monkeypatch):
    data, fake = _run(tmp_path, monkeypatch, only="v9")
    assert [e["id"] for e in data["results"]] == ["v9"]
    assert len(fake.calls) == 5


def test_end_to_end_synthetic_offline(tmp_path):
    out = tmp_path / "real_child.json"
    assert ms.main(["--source", "synthetic", "--years", "0.3", "--only", "v8", "--out", str(out)]) in (0, None)
    data = json.loads(out.read_text())
    e = _entry(data, "v8")
    assert len(e["starts"]) == 5
    for r in e["starts"]:
        assert r.get("error") or r["return"] is not None
        if not r.get("error"):
            assert r["real_share"] is None                       # synthetic prices are estimates
