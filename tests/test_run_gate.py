"""The early-stop check for scheduled workflow runs (.github/scripts/run_gate.py)."""
import datetime as dt
import importlib.util
import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_gate", ROOT / ".github/scripts/run_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
MORNING, HOURLY, NIGHTLY = "45 14 * * 1-5", "50 15-18 * * 1-5", "30 19 * * 1-5"


def at(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc)


def go(kind, when, event="schedule", schedule="", **kw):
    return gate.decide(kind, event, schedule, at(when), **kw)


@pytest.mark.parametrize("when", ["2026-12-30T14:45", "2026-12-30T20:59", "2026-07-01T13:45", "2026-07-01T19:59"])
def test_market_hours_always_run(when):
    assert go("trade", when, schedule=MORNING)["go"]
    assert go("trade", when, schedule=HOURLY)["go"]
    assert go("guard", when)["go"]


@pytest.mark.parametrize("when", ["2026-12-30T21:41", "2026-12-31T00:56", "2026-07-01T20:30", "2026-12-26T15:00"])
def test_late_and_weekend_timer_runs_stop(when):
    assert not go("trade", when, schedule=MORNING)["go"]
    assert not go("trade", when, schedule=HOURLY)["go"]
    assert not go("guard", when)["go"]


def test_nightly_run_goes_however_late():
    assert go("trade", "2026-12-31T00:56", schedule=NIGHTLY) == {"go": True, "nightly": True}


@pytest.mark.parametrize("kind", ["trade", "guard", "chains", "improve"])
def test_runs_started_by_hand_always_go(kind):
    assert go(kind, "2026-12-26T03:00", event="workflow_dispatch")["go"]


def test_backup_runs_build_reports_once_a_day():
    assert not go("trade", "2026-12-30T14:55", event="workflow_dispatch")["nightly"]
    assert not go("trade", "2026-12-30T19:52", event="workflow_dispatch")["nightly"]
    assert go("trade", "2026-12-30T20:52", event="workflow_dispatch")["nightly"]
    assert go("trade", "2026-12-30T15:00", event="workflow_dispatch", reports=True)["nightly"]


def test_chains_only_in_an_unsaved_slot(tmp_path):
    assert go("chains", "2026-12-30T20:40", root=tmp_path)["go"]
    d = tmp_path / "data/vendor/option_chains"
    d.mkdir(parents=True)
    (d / "2026-12-30_close.csv.gz.enc").touch()
    assert not go("chains", "2026-12-30T20:52", root=tmp_path)["go"]
    assert not go("chains", "2026-12-30T22:29", root=tmp_path)["go"]


def test_slots_match_the_snapshot_program():
    from research.chain_snapshot import SLOTS
    assert gate.SLOTS == SLOTS


def test_improve_waits_only_while_this_months_budget_is_used(tmp_path):
    (tmp_path / "scores").mkdir()
    f = tmp_path / "scores/attempts.jsonl"
    rec = {"outcome": "skipped_budget", "started_at": "2026-12-30T21:55:29+00:00",
           "reason": "would go over the loop's $52.17 share of the $25 monthly budget (spent $51.00)"}
    f.write_text(json.dumps(rec) + "\n")
    dec, jan = at("2026-12-31T10:00"), at("2027-01-01T00:05")
    assert not gate.improve_go(dec, tmp_path, cap=25.0)
    assert gate.improve_go(jan, tmp_path, cap=25.0)       # a new month starts a fresh budget
    assert gate.improve_go(dec, tmp_path, cap=40.0)       # Kirsten raised the budget
    f.write_text(json.dumps({**rec, "outcome": "rejected"}) + "\n")
    assert gate.improve_go(dec, tmp_path, cap=25.0)


def test_every_step_after_the_check_respects_it():
    for name in ("trade", "guard", "option-chains", "improve"):
        job = next(iter(yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())["jobs"].values()))
        i = next(k for k, s in enumerate(job["steps"]) if s.get("id") == "gate")
        assert all("steps.gate.outputs.go != 'false'" in s.get("if", "") for s in job["steps"][i + 1:]), name
