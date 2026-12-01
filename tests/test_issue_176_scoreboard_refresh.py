"""Task 176: research/scoreboard_refresh.py replays only the missing promoted versions, then rebuilds the scoreboard.

Expected modules: research.scoreboard_refresh (main(argv) with --source/--years plus the path options
--out (the replay file, same name as research.multi_start), --champion, --out-md, --out-json, --wide)
and research.multi_start (run(..., keep_existing=False) and main()).
The keyless child (python -m agent.regimes --worker ...) is faked by patching subprocess.run; the promoted list is
faked by patching research.multi_start.promoted_versions. Everything runs offline in a temp folder.
"""
import json
import subprocess
from pathlib import Path

import pytest

from research import multi_start as ms
from research import scoreboard_refresh as sr

DATES = ["2024-01-02", "2024-01-04", "2024-01-09", "2024-01-17", "2024-01-24"]
BASE = {"j9": 0.05, "j10": 0.30, "j11": 0.15}   # per job file: return of the n-th start = BASE + n/100


def _job(n):
    return {"kind": "version", "name": f"Version {n}", "file": f"j{n}"}


PROMOTED = [("v9", _job(9)), ("v10", _job(10)), ("v11", _job(11))]


def _fake_promoted(only=None):
    return [(k, j) for k, j in PROMOTED if not only or k in only]


def _worker_result(ret):
    return {"full": {"total_return": ret, "max_drawdown": -0.05, "trades": 10},
            "pricing": {"option_prices": "real", "trades": 10, "trades_in_real_period": 10, "trades_real_priced": 10},
            "spy_return": 0.2, "windows": [], "wf_score": 1.0, "dev_score": 1.0,
            "period": ["2024-01-02", "2025-06-30"], "curve": [["2024-01-02", 100000.0]]}


class FakeChild:
    def __init__(self):
        self.files = []

    def __call__(self, cmd, *a, **kw):
        cmd = [str(c) for c in cmd]
        if "--worker" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        job = json.loads(Path(cmd[cmd.index("--job") + 1]).read_text())
        n = sum(1 for f in self.files if f == job["file"])
        self.files.append(job["file"])
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(_worker_result(BASE[job["file"]] + n / 100)))
        return subprocess.CompletedProcess(cmd, 0, "", "")


def _saved_row(vid, name, ret):
    starts = [{"start": d, "planned_start": d, "end": "2025-06-30", "return": ret, "spy_return": 0.2,
               "worst_dip": -0.04, "trades": 12, "real_share": 1.0, "error": None} for d in DATES]
    return {"id": vid, "name": name, "starts": starts}


def _write_saved(path, versions):
    path.write_text(json.dumps({"generated_at": "2026-01-01T00:00:00+00:00", "source": "auto", "years": 1.5,
                                "start_dates": DATES, "results": versions}))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "promoted_versions", _fake_promoted)
    fake = FakeChild()
    monkeypatch.setattr(subprocess, "run", fake)
    saved = tmp_path / "multi_start.json"
    champ = tmp_path / "champion.json"
    champ.write_text(json.dumps({"champion": "v11"}))
    return {"tmp": tmp_path, "saved": saved, "champ": champ, "fake": fake,
            "md": tmp_path / "scoreboard.md", "js": tmp_path / "scoreboard.json", "wide": tmp_path / "no_wide.json"}


def _argv(e, *extra):
    return ["--source", "synthetic", "--years", "0.5", "--out", str(e["saved"]), "--champion", str(e["champ"]),
            "--out-md", str(e["md"]), "--out-json", str(e["js"]), "--wide", str(e["wide"]), *extra]


def _by_id(path):
    return {r["id"]: r for r in json.loads(Path(path).read_text())["results"]}


def test_only_missing_version_is_replayed_and_old_rows_untouched(env):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05), _saved_row("v10", "Version 10", 0.30)])
    before = _by_id(env["saved"])
    assert sr.main(_argv(env)) in (0, None)
    assert set(env["fake"].files) == {"j11"}
    assert len(env["fake"].files) == 5            # one replay per start date
    after = _by_id(env["saved"])
    assert set(after) == {"v9", "v10", "v11"}
    assert after["v9"] == before["v9"] and after["v10"] == before["v10"]
    assert len(after["v11"]["starts"]) == 5
    assert after["v11"]["name"] == "Version 11"
    assert all(s["error"] is None and s["return"] is not None for s in after["v11"]["starts"])


def test_several_missing_versions_all_replayed(env):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05)])
    sr.main(_argv(env))
    assert set(env["fake"].files) == {"j10", "j11"}
    assert list(_by_id(env["saved"])) == ["v9", "v10", "v11"]


def test_missing_replay_file_replays_everything(env):
    assert not env["saved"].exists()
    sr.main(_argv(env))
    assert set(env["fake"].files) == {"j9", "j10", "j11"}
    assert set(_by_id(env["saved"])) == {"v9", "v10", "v11"}


def test_scoreboard_has_champion_row_and_counts_wins_against_it(env):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05), _saved_row("v10", "Version 10", 0.30)])
    sr.main(_argv(env))
    md = env["md"].read_text()
    assert "v11 (champion)" in md
    data = json.loads(env["js"].read_text())
    assert data["champion"] == "v11"
    rows = {r["id"]: r for r in data["rows"]}
    assert set(rows) == {"v9", "v10", "v11"}
    assert rows["v10"]["beat_champion"] == 5     # 0.30 beats 0.15..0.19 on every start date
    assert rows["v9"]["beat_champion"] == 0
    assert rows["v11"]["beat_champion"] == 0
    assert "beat the champion from 5 of 5 start dates" in md


def test_champion_named_in_champion_json_is_used(env):
    env["champ"].write_text(json.dumps({"champion": "v10"}))
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05), _saved_row("v10", "Version 10", 0.30)])
    sr.main(_argv(env))
    assert "v10 (champion)" in env["md"].read_text()
    rows = {r["id"]: r for r in json.loads(env["js"].read_text())["rows"]}
    assert rows["v11"]["beat_champion"] == 0     # 0.15..0.19 never beats 0.30


def test_nothing_missing_prints_plain_sentence_and_runs_no_backtest(env, monkeypatch, capsys):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05), _saved_row("v10", "Version 10", 0.30),
                                _saved_row("v11", "Version 11", 0.15)])
    before = env["saved"].read_text()

    def boom(*a, **k):
        raise AssertionError("no backtest may run when nothing is missing")

    monkeypatch.setattr(subprocess, "run", boom)
    import agent.data
    monkeypatch.setattr(agent.data, "load_prices", boom)
    assert sr.main(_argv(env)) in (0, None)
    out = capsys.readouterr().out.lower()
    assert "already" in out and "replayed" in out
    assert env["saved"].read_text() == before
    # the scoreboard is still rebuilt
    assert "v11 (champion)" in env["md"].read_text()
    assert json.loads(env["js"].read_text())["champion"] == "v11"


def test_failed_start_is_kept_as_an_error_row_not_a_crash(env, monkeypatch):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05), _saved_row("v10", "Version 10", 0.30)])

    def bad(cmd, *a, **kw):
        cmd = [str(c) for c in cmd]
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps({"error": "ValueError: boom"}))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", bad)
    sr.main(_argv(env))
    row = _by_id(env["saved"])["v11"]
    assert all(s["error"] and s["return"] is None for s in row["starts"])
    assert "v11" in env["md"].read_text()


# ---- multi_start.run keep_existing ----

def test_run_keep_existing_keeps_old_rows_and_adds_new(env):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05), _saved_row("v10", "Version 10", 0.30)])
    before = _by_id(env["saved"])
    res = ms.run("synthetic", 0.5, ["v11"], env["saved"], keep_existing=True)
    assert [r["id"] for r in res["results"]] == ["v9", "v10", "v11"]
    assert _by_id(env["saved"])["v9"] == before["v9"]
    assert _by_id(env["saved"])["v10"] == before["v10"]
    assert res["start_dates"] == DATES


def test_run_keep_existing_old_rows_are_on_disk_while_replaying(env, monkeypatch):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05), _saved_row("v10", "Version 10", 0.30)])
    seen = []

    class Spy(FakeChild):
        def __call__(self, cmd, *a, **kw):
            seen.append(json.loads(env["saved"].read_text()))
            return super().__call__(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", Spy())
    ms.run("synthetic", 0.5, ["v11"], env["saved"], keep_existing=True)
    assert seen and all({"v9", "v10"} <= {r["id"] for r in s["results"]} for s in seen)
    assert set(_by_id(env["saved"])) == {"v9", "v10", "v11"}


def test_run_default_still_starts_a_fresh_file(env):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05), _saved_row("v10", "Version 10", 0.30)])
    res = ms.run("synthetic", 0.5, ["v11"], env["saved"])
    assert [r["id"] for r in res["results"]] == ["v11"]
    assert list(_by_id(env["saved"])) == ["v11"]


def test_multi_start_main_still_starts_fresh(env):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05)])
    assert ms.main(["--source", "synthetic", "--years", "0.5", "--only", "v11", "--out", str(env["saved"])]) in (0, None)
    assert list(_by_id(env["saved"])) == ["v11"]


def test_keep_existing_replaces_a_stale_row_of_same_id_instead_of_duplicating(env):
    _write_saved(env["saved"], [_saved_row("v9", "Version 9", 0.05), _saved_row("v11", "Version 11", 0.99)])
    res = ms.run("synthetic", 0.5, ["v11"], env["saved"], keep_existing=True)
    assert sorted(r["id"] for r in res["results"]) == ["v11", "v9"]
    assert _by_id(env["saved"])["v11"]["starts"][0]["return"] != 0.99


def test_keep_existing_with_missing_file_just_starts_fresh(env):
    res = ms.run("synthetic", 0.5, ["v11"], env["saved"], keep_existing=True)
    assert [r["id"] for r in res["results"]] == ["v11"]
