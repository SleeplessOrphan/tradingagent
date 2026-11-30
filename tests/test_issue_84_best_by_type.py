"""Task 84: research/best_by_type.py replays the best techniques per market type from the 5 start dates.

Expected module: research.best_by_type
  - MARKET_TYPES: Path of the input file (default research/results/market_types.json); tests patch it to a small
    sample in tests/fixtures/issue_84/ (the task names no CLI flag for it).
  - OUT: default results path (research/results/best_by_type.json); the report is the same path with .md.
  - main(argv) with --source/--years/--top/--out.
The child process (python -m agent.regimes --worker ...) is faked by patching subprocess.run.

Assumed results file shape (see .pipeline/questions.md):
  {"start_dates": [5 ISO dates],
   "results": [{"id", "name", "is_champion": bool, "picked_for": [kinds], "beat_champion": int,
                "starts": [{"start","end","return","spy_return","worst_dip","trades","real_share","error"} x5]}]}
"""
import json
import re
import subprocess
from pathlib import Path

import pytest

from agent import regimes
from research import best_by_type as bbt

FIXTURE = Path(__file__).parent / "fixtures" / "issue_84" / "market_types_small.json"
DATES = ["2024-01-02", "2024-01-04", "2024-01-09", "2024-01-17", "2024-01-24"]
CHAMP = "v11"
# return of each job at each of the 5 start dates (the champion is always 0.10)
RETURNS = {
    "v11": [0.10] * 5,
    "cut60_soft": [0.20, 0.20, 0.20, 0.05, 0.05],     # beats the champion 3 times
    "v9": [0.20, 0.20, 0.05, 0.05, 0.05],             # 2 times
    "trend_cut60": [0.05] * 5,                        # never
    "v8": [0.11] * 5,                                 # 5 times
}
BEATS = {"cut60_soft": 3, "v9": 2, "trend_cut60": 0, "v8": 5}


def _result(ret, real_priced=10, option_prices="real"):
    pricing = {"option_prices": option_prices, "trades": 10, "trades_in_real_period": 10,
               "trades_real_priced": real_priced}
    return {"full": {"total_return": ret, "max_drawdown": -0.07, "trades": 10}, "pricing": pricing,
            "spy_return": 0.2, "windows": [], "wf_score": 1.0, "dev_score": 1.0,
            "period": ["2024-01-02", "2025-06-30"], "curve": [["2024-01-02", 100000.0]]}


class FakeChild:
    def __init__(self, out, fail=(), timeout=(), real_priced=None, option_prices="real"):
        self.out, self.fail, self.timeout = out, set(fail), set(timeout)
        self.real_priced, self.option_prices = real_priced or {}, option_prices
        self.calls, self.seen = [], []
        self.jobs = regimes.jobs()

    def job_id(self, job):
        ids = [k for k, v in self.jobs.items() if v == job]
        assert ids, f"a job that is not in agent.regimes.jobs(): {job}"
        return ids[0]

    def __call__(self, cmd, *a, **kw):
        cmd = [str(c) for c in cmd]
        if "--worker" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        jid = self.job_id(json.loads(Path(cmd[cmd.index("--job") + 1]).read_text()))
        years = float(cmd[cmd.index("--years") + 1])
        n = sum(1 for j, _ in self.calls if j == jid)
        self.calls.append((jid, years))
        self.seen.append(json.loads(self.out.read_text()) if self.out.exists() else None)
        if jid in self.timeout:
            raise subprocess.TimeoutExpired(cmd, 1)
        o = Path(cmd[cmd.index("--out") + 1])
        if jid in self.fail:
            o.write_text(json.dumps({"error": "ValueError: boom", "traceback": "Traceback ..."}))
        else:
            rp = self.real_priced.get(jid, [10] * 5)[n]
            o.write_text(json.dumps(_result(RETURNS[jid][n], real_priced=rp, option_prices=self.option_prices)))
        return subprocess.CompletedProcess(cmd, 0, "", "")


def _run(tmp_path, monkeypatch, extra=(), **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "bbt.json"
    monkeypatch.setattr(bbt, "MARKET_TYPES", FIXTURE)
    fake = FakeChild(out, **kw)
    monkeypatch.setattr(subprocess, "run", fake)
    assert bbt.main(["--source", "synthetic", "--years", "0.5", "--out", str(out), *extra]) in (0, None)
    return json.loads(out.read_text()), fake, out


def _entry(data, jid):
    hits = [e for e in data["results"] if e["id"] == jid]
    assert len(hits) == 1, f"{jid} should appear exactly once"
    return hits[0]


def _techniques(data):
    return [e for e in data["results"] if not e.get("is_champion")]


def _about(md, name):
    """Every part of the report about one technique: each line naming it plus the 12 lines after."""
    lines = md.splitlines()
    idx = [i for i, ln in enumerate(lines) if name in ln]
    assert idx, f"{name!r} is not in the report"
    return "\n".join("\n".join(lines[i: i + 13]) for i in idx)


def _md(out):
    return out.with_suffix(".md").read_text()


def test_default_paths():
    assert (Path(bbt.__file__).parent / "__init__.py").exists()
    assert Path(bbt.OUT).as_posix().endswith("research/results/best_by_type.json")
    assert Path(bbt.MARKET_TYPES).as_posix().endswith("research/results/market_types.json")


def test_picks_top_per_kind_never_champion_or_sp500_no_duplicates(tmp_path, monkeypatch):
    data, _, _ = _run(tmp_path, monkeypatch)
    ids = [e["id"] for e in _techniques(data)]
    assert len(ids) == len(set(ids)), "no technique listed twice"
    assert 1 <= len(ids) <= 6
    assert CHAMP not in ids and "spy" not in ids
    assert {"cut60_soft", "trend_cut60"} <= set(ids)          # the best of each kind is always picked
    assert set(ids) <= {"cut60_soft", "v9", "trend_cut60", "v8"}
    assert len([e for e in data["results"] if e.get("is_champion")]) == 1
    assert len(data["results"]) == len(ids) + 1


def test_picked_for_says_which_kinds(tmp_path, monkeypatch):
    data, _, _ = _run(tmp_path, monkeypatch)
    cs = _entry(data, "cut60_soft")
    assert "smooth" in cs["picked_for"] and "flat" in cs["picked_for"]     # top of two kinds, still one entry
    assert "jumpy" in _entry(data, "trend_cut60")["picked_for"]
    for e in _techniques(data):
        assert e["picked_for"] and set(e["picked_for"]) <= {"smooth", "flat", "jumpy"}


def test_top_one_picks_fewer(tmp_path, monkeypatch):
    data, _, _ = _run(tmp_path, monkeypatch, extra=["--top", "1"])
    ids = {e["id"] for e in _techniques(data)}
    assert {"cut60_soft", "trend_cut60"} <= ids and len(ids) <= 3
    assert CHAMP not in ids


def test_five_rows_for_every_technique_and_the_champion(tmp_path, monkeypatch):
    data, fake, _ = _run(tmp_path, monkeypatch)
    assert data["start_dates"] == DATES
    for e in data["results"]:
        assert len(e["starts"]) == 5
        assert [r["return"] for r in e["starts"]] == pytest.approx(RETURNS[e["id"]])
    assert len(fake.calls) == 5 * len(data["results"])
    assert sum(1 for j, _ in fake.calls if j == CHAMP) == 5


def test_champion_entry_is_the_current_version(tmp_path, monkeypatch):
    data, _, _ = _run(tmp_path, monkeypatch)
    champ = [e for e in data["results"] if e.get("is_champion")][0]
    assert champ["id"] == CHAMP


def test_later_start_means_shorter_replay(tmp_path, monkeypatch):
    _, fake, _ = _run(tmp_path, monkeypatch)
    years = [y for j, y in fake.calls if j == CHAMP]
    assert len(years) == 5 and all(a > b for a, b in zip(years, years[1:]))
    assert 0.03 < years[0] - years[-1] < 0.09


def test_row_fields(tmp_path, monkeypatch):
    data, _, _ = _run(tmp_path, monkeypatch)
    for e in data["results"]:
        for r in e["starts"]:
            assert not r.get("error")
            assert r["spy_return"] == pytest.approx(0.2)
            assert r["worst_dip"] == pytest.approx(-0.07)
            assert r["real_share"] == pytest.approx(1.0)
            assert isinstance(r["start"], str)


def test_beat_champion_counts(tmp_path, monkeypatch):
    data, _, _ = _run(tmp_path, monkeypatch)
    for e in _techniques(data):
        assert e["beat_champion"] == BEATS[e["id"]]


def test_report_says_how_many_of_5_beat_the_champion(tmp_path, monkeypatch):
    data, _, out = _run(tmp_path, monkeypatch)
    md = _md(out)
    for e in _techniques(data):
        assert f"{BEATS[e['id']]} of 5" in _about(md, e["name"]), e["id"]


def test_report_names_kinds(tmp_path, monkeypatch):
    data, _, out = _run(tmp_path, monkeypatch)
    md = _md(out)
    for kind in ("smooth", "flat", "jumpy"):
        assert kind in md.lower()
    assert "jumpy" in _about(md, _entry(data, "trend_cut60")["name"]).lower()
    assert "smooth" in _about(md, _entry(data, "cut60_soft")["name"]).lower()


def test_report_starts_with_two_sentence_beginner_summary(tmp_path, monkeypatch):
    _, _, out = _run(tmp_path, monkeypatch)
    paras = [p.strip() for p in _md(out).split("\n\n") if p.strip()]
    first = paras[0]
    assert first.startswith("#")
    summary = first.split("\n", 1)[1].strip() if "\n" in first else paras[1]
    assert not summary.startswith(("#", "|", "-", "*"))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", summary) if s.strip()]
    assert len(sentences) == 2, summary


def test_estimated_label_only_for_start_dates_under_90_percent(tmp_path, monkeypatch):
    data, _, out = _run(tmp_path / "a", monkeypatch, real_priced={"cut60_soft": [8, 10, 10, 10, 10]})
    rows = _entry(data, "cut60_soft")["starts"]
    assert [r["real_share"] for r in rows] == pytest.approx([0.8, 1, 1, 1, 1])
    _, _, clean_out = _run(tmp_path / "b", monkeypatch)
    assert _md(out).lower().count("estimated") > _md(clean_out).lower().count("estimated")
    assert "estimated" in _about(_md(out), _entry(data, "cut60_soft")["name"]).lower()


def test_exactly_90_percent_is_not_estimated(tmp_path, monkeypatch):
    _, _, out = _run(tmp_path / "a", monkeypatch, real_priced={j: [9] * 5 for j in RETURNS})
    _, _, clean_out = _run(tmp_path / "b", monkeypatch)
    assert _md(out).lower().count("estimated") == _md(clean_out).lower().count("estimated")


def test_all_estimated_prices_are_labelled(tmp_path, monkeypatch):
    data, _, out = _run(tmp_path, monkeypatch, option_prices="estimated")
    for e in data["results"]:
        assert all(r["real_share"] is None and r["return"] is not None for r in e["starts"])
    assert _md(out).lower().count("estimated") >= 5 * len(data["results"])


def test_failed_technique_gets_plain_error_rows_and_study_continues(tmp_path, monkeypatch):
    data, _, out = _run(tmp_path, monkeypatch, fail=["cut60_soft"])
    bad = _entry(data, "cut60_soft")
    assert len(bad["starts"]) == 5
    for r in bad["starts"]:
        assert isinstance(r["error"], str) and r["error"].strip()
        assert "Traceback" not in r["error"]
        assert r["return"] is None
    other = _entry(data, "trend_cut60")
    assert len(other["starts"]) == 5 and not any(r["error"] for r in other["starts"])
    md = _md(out)
    assert "Traceback" not in md
    assert "failed" in _about(md, bad["name"]).lower()


def test_timeout_is_an_error_row(tmp_path, monkeypatch):
    data, _, _ = _run(tmp_path, monkeypatch, timeout=["trend_cut60"])
    assert all(isinstance(r["error"], str) and r["error"] for r in _entry(data, "trend_cut60")["starts"])
    assert not any(r["error"] for r in _entry(data, "cut60_soft")["starts"])


def test_results_saved_after_each_technique(tmp_path, monkeypatch):
    data, fake, _ = _run(tmp_path, monkeypatch)
    total = len(data["results"])
    counts = [len(s["results"]) if s else 0 for s in fake.seen]
    assert max(counts) == total - 1           # the file holds every finished technique when the next starts
    assert sorted(set(counts)) == list(range(total))
    for s in fake.seen:
        if s:
            assert all(len(e["starts"]) == 5 for e in s["results"])


def test_nothing_to_pick_does_not_crash(tmp_path, monkeypatch):
    out = tmp_path / "x.json"
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"quarters": [], "tables": {"smooth": [], "flat": [], "jumpy": []}}))
    monkeypatch.setattr(bbt, "MARKET_TYPES", empty)
    fake = FakeChild(out)
    monkeypatch.setattr(subprocess, "run", fake)
    bbt.main(["--source", "synthetic", "--years", "0.5", "--out", str(out)])
    # With no table, the champion comes from scores/champion.json, which the improvement loop can change
    # (v11 -> v12 on 30 Nov), so compare with whatever it names today instead of a fixed version.
    live_champ = bbt._champion({})[0]
    assert all(j == live_champ for j, _ in fake.calls)  # nothing picked, so at most the champion runs
    assert out.with_suffix(".md").exists()
