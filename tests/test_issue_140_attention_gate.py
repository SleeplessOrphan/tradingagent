"""Task 140: run the Wikipedia page-view rule through the official promotion check (nothing is promoted).

Expected module: research/attention_gate.py (run as `python -m research.attention_gate`) with
  OUT_DIR          Path of the results folder (research/results). The candidate file is written to
                   OUT_DIR / "attention_gate_candidate.py" and the report to OUT_DIR / "attention_gate.md".
  INPUT            Path of the page-views table (research/results/crowd_attention.csv).
  CHAMPION_JSON    Path of scores/champion.json (its "model_key" names the champion).
  CHALLENGER_DIR   Folder holding the champion's model file `<model_key>.py` (agent/models/challengers). Read only.
                   Tests point all four at a temporary folder (a stub champion, see
                   tests/fixtures/issue_140/champion_stub.py; kept under tests/fixtures/issue_140/).
  main(argv=None)  argv: --source (default "auto"), --build-only.
    * Reads the page-views table; a row is a spike when spike >= 2.0 (exactly 2.0 counts, 1.99 and blank do not).
      Tickers are matched upper-case. Each spike's public date is its `available` column (never the view day).
    * Writes the candidate: the champion's code with its `Challenger` class renamed, plus a new top-level
      `Challenger` subclass whose forecast and predict_proba return p_up 0.5 for a stock on the 3 trading days
      (Monday to Friday) AFTER the spike's public date: public date + 1, +2 and +3 trading days. The public date
      itself and every other day give the champion's own answer, and so does every other stock.
      The rows passed in have columns `symbol` and `date`.
      The spike dates are a plain list in the file. It passes agent.improve.guards.static_check.
    * --build-only: write the candidate file and stop (gate_check.check is NOT called, no report).
    * Otherwise calls `gate_check.check(candidate_path, source)` (looked up at call time as
      `research.gate_check.check`) and writes OUT_DIR / "attention_gate.md" from the dict it returns
      (the same shape gate_check.check returns: challenger, champion, verdict, starts).
    * Missing or empty page-views file: plain message mentioning research.crowd_attention (printed or in the
      report), return 0, no crash, no gate check.
    * Never writes to scores/ or agent/models/challengers/.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from agent.improve.guards import static_check
from research import attention_gate as ag     # expected module: research/attention_gate.py
from research import gate_check

FIX = Path(__file__).parent / "fixtures" / "issue_140"


@pytest.fixture
def env(tmp_path, monkeypatch):
    res = tmp_path / "results"
    res.mkdir()
    chal = tmp_path / "challengers"
    chal.mkdir()
    shutil.copy(FIX / "champion_stub.py", chal / "c001_stub.py")
    cj = tmp_path / "champion.json"
    cj.write_text(json.dumps({"model_key": "c001_stub"}))
    inp = res / "crowd_attention.csv"
    shutil.copy(FIX / "crowd_attention.csv", inp)
    monkeypatch.setattr(ag, "OUT_DIR", res)
    monkeypatch.setattr(ag, "INPUT", inp)
    monkeypatch.setattr(ag, "CHAMPION_JSON", cj)
    monkeypatch.setattr(ag, "CHALLENGER_DIR", chal)

    def no_check(*a, **k):
        raise AssertionError("gate_check.check must not run here")
    monkeypatch.setattr(gate_check, "check", no_check)
    return {"res": res, "chal": chal, "cj": cj, "inp": inp}


def build(env):
    assert ag.main(["--build-only"]) == 0
    return env["res"] / "attention_gate_candidate.py"


def load(path: Path):
    spec = importlib.util.spec_from_file_location("cand_140", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Challenger()


def probs(model, symbol_dates):
    r = pd.DataFrame({"symbol": [s for s, _ in symbol_dates],
                      "date": [pd.Timestamp(d) for _, d in symbol_dates]})
    via_proba = [float(x) for x in model.predict_proba(r)]
    via_fc = [f.p_up for f in model.forecast(r)]
    assert via_proba == via_fc
    return via_proba


# ---------- build-only ----------

def test_build_only_writes_candidate_that_passes_static_check(env):
    before = sorted(p.name for p in env["chal"].iterdir())
    cj_before = env["cj"].read_text()
    path = build(env)
    assert path.exists()
    assert static_check(path.read_text()) == []
    assert sorted(p.name for p in env["chal"].iterdir()) == before       # champion folder untouched
    assert env["cj"].read_text() == cj_before
    assert not (env["res"] / "attention_gate.md").exists()               # build-only: no report
    assert not list(env["res"].glob("gate_check_*.json"))


def test_candidate_contains_spike_dates_and_not_the_non_spikes(env):
    code = build(env).read_text()
    for public in ("2024-03-05", "2024-11-15", "2024-12-09", "2025-01-09"):
        assert public in code
    for not_spike in ("2024-06-13", "2024-08-06", "2024-03-06", "2024-06-14"):
        assert not_spike not in code


def test_candidate_renames_champion_class_and_subclasses_it(env):
    code = build(env).read_text()
    classes = [n for n in ast.parse(code).body if isinstance(n, ast.ClassDef)]
    assert sum(1 for c in classes if c.name == "Challenger") == 1
    assert len(classes) >= 2
    top = [c for c in classes if c.name == "Challenger"][0]
    assert top.bases, "the new Challenger must subclass the renamed champion class"
    assert "stub_champion" in code                                       # the champion's own code is kept


def test_candidate_reads_no_files(env):
    code = build(env).read_text()
    for bad in ("read_csv", "open(", "crowd_attention.csv", "import research"):
        assert bad not in code


def test_missing_champion_file_raises(env):
    (env["chal"] / "c001_stub.py").unlink()
    with pytest.raises(Exception):
        ag.main(["--build-only"])


# ---------- behaviour of the candidate ----------

def test_coin_flip_on_the_three_trading_days_after_public_date(env):
    m = load(build(env))
    # NVDA spike public Tue 2024-03-05 -> coin flip Wed 6th, Thu 7th, Fri 8th
    assert probs(m, [("NVDA", "2024-03-06"), ("NVDA", "2024-03-07"), ("NVDA", "2024-03-08")]) == [0.5, 0.5, 0.5]


def test_champion_answer_before_public_on_public_day_and_after_window(env):
    m = load(build(env))
    got = probs(m, [("NVDA", "2024-03-01"), ("NVDA", "2024-03-04"), ("NVDA", "2024-03-05"),
                    ("NVDA", "2024-03-11"), ("NVDA", "2024-03-12")])
    assert got == [0.7] * 5


def test_other_stocks_keep_the_champion_answer(env):
    m = load(build(env))
    assert probs(m, [("AAPL", "2024-03-06"), ("SPY", "2024-03-07"), ("QQQ", "2024-03-08")]) == [0.7] * 3


def test_mixed_batch_in_any_order(env):
    m = load(build(env))
    got = probs(m, [("AAPL", "2024-03-07"), ("NVDA", "2024-03-07"), ("NVDA", "2024-03-12"), ("NVDA", "2024-03-06")])
    assert got == [0.7, 0.5, 0.7, 0.5]


def test_window_skips_weekends(env):
    m = load(build(env))
    # MSFT spike public Fri 2024-11-15 -> Mon 18th, Tue 19th, Wed 20th are paused; Thu 21st is not
    assert probs(m, [("MSFT", "2024-11-18"), ("MSFT", "2024-11-19"), ("MSFT", "2024-11-20")]) == [0.5] * 3
    assert probs(m, [("MSFT", "2024-11-21"), ("MSFT", "2024-11-16"), ("MSFT", "2024-11-15")]) == [0.7] * 3


def test_threshold_is_2x_inclusive_and_blank_or_below_never_counts(env):
    m = load(build(env))
    assert probs(m, [("NVDA", "2024-03-06")]) == [0.5]                    # exactly 2.0
    assert probs(m, [("AAPL", "2024-06-14"), ("AAPL", "2024-06-17"), ("AAPL", "2024-06-18")]) == [0.7] * 3   # 1.99
    assert probs(m, [("SPY", "2024-08-07"), ("SPY", "2024-08-08")]) == [0.7] * 2                              # 1.9


def test_lower_case_ticker_in_table_is_matched(env):
    m = load(build(env))
    assert probs(m, [("MSFT", "2024-12-10"), ("MSFT", "2024-12-11")]) == [0.5, 0.5]


def test_late_published_spike_counts_only_from_its_public_date(env):
    # QQQ: views day Mon 2025-01-06 but only public Thu 2025-01-09 -> window is Fri 10th, Mon 13th, Tue 14th.
    m = load(build(env))
    assert probs(m, [("QQQ", "2025-01-07"), ("QQQ", "2025-01-08"), ("QQQ", "2025-01-09")]) == [0.7] * 3
    assert probs(m, [("QQQ", "2025-01-10"), ("QQQ", "2025-01-13"), ("QQQ", "2025-01-14")]) == [0.5] * 3
    assert probs(m, [("QQQ", "2025-01-15")]) == [0.7]


def test_duplicate_spike_rows_change_nothing(env):
    m = load(build(env))          # NVDA 2024-03-04 is listed twice in the sample
    assert probs(m, [("NVDA", "2024-03-06"), ("NVDA", "2024-03-08"), ("NVDA", "2024-03-11")]) == [0.5, 0.5, 0.7]


def test_table_with_no_spikes_still_builds_a_valid_candidate(env):
    env["inp"].write_text("ticker,day,views,spike,available\nNVDA,2024-03-04,100,1.2,2024-03-05\n")
    path = build(env)
    assert static_check(path.read_text()) == []
    assert probs(load(path), [("NVDA", "2024-03-06")]) == [0.7]


def test_single_row_table(env):
    env["inp"].write_text("ticker,day,views,spike,available\nAAPL,2024-03-04,100,9.0,2024-03-05\n")
    m = load(build(env))
    assert probs(m, [("AAPL", "2024-03-06"), ("NVDA", "2024-03-06")]) == [0.5, 0.7]


# ---------- missing / empty input ----------

def test_missing_page_views_file_gives_plain_message(env, capsys):
    env["inp"].unlink()
    assert ag.main(["--build-only"]) == 0
    assert ag.main([]) == 0
    text = capsys.readouterr().out
    rep = env["res"] / "attention_gate.md"
    if rep.exists():
        text += rep.read_text()
    assert "crowd_attention" in text
    assert "Traceback" not in text
    assert not (env["res"] / "attention_gate_candidate.py").exists()


def test_empty_page_views_file_gives_plain_message(env, capsys):
    env["inp"].write_text("ticker,day,views,spike,available\n")
    assert ag.main([]) == 0
    text = capsys.readouterr().out
    rep = env["res"] / "attention_gate.md"
    if rep.exists():
        text += rep.read_text()
    assert "crowd_attention" in text


# ---------- report ----------

STARTS = [(0, "2024-01-03"), (2, "2024-01-05"), (5, "2024-01-10"), (10, "2024-01-17"), (15, "2024-01-24")]


def start(offset, date, passed, champ_ret, cand_ret, champ_dd, cand_dd, champ_real, cand_real, failed=()):
    def pricing(share):
        return {"option_prices": "real", "trades_in_real_period": 100, "trades_real_priced": share, "trades": 100}
    return {"offset": offset, "years": 2.5, "passed": passed, "delta": 0.01 if passed else -0.01,
            "failed": list(failed), "period": [date, "2026-11-30"],
            "challenger": {"total_return": cand_ret, "max_drawdown": cand_dd, "trades": 90, "win_rate": 0.5},
            "champion": {"total_return": champ_ret, "max_drawdown": champ_dd, "trades": 100, "win_rate": 0.5},
            "challenger_pricing": pricing(cand_real), "champion_pricing": pricing(champ_real),
            "checks": {}}


def fake_result(n_pass):
    starts = []
    for i, (off, date) in enumerate(STARTS):
        ok = i < n_pass
        starts.append(start(off, date, ok, 0.4123 + i * 0.01, 0.5234 + i * 0.01, -0.1234, -0.0876, 100, 96 - i,
                            failed=() if ok else ("challenger_real_prices", "no_window_much_worse")))
    return {"challenger": "attention_gate_candidate", "champion": "c001_stub",
            "verdict": {"starts": 5, "passed_starts": n_pass, "avg_delta": 0.003, "min_pass": 3,
                        "passed": n_pass >= 3},
            "starts": starts}


def run_report(env, monkeypatch, result):
    seen = {}

    def fake_check(code_file, source="auto"):
        seen["file"] = Path(code_file)
        seen["source"] = source
        seen["code"] = Path(code_file).read_text()
        return result
    monkeypatch.setattr(gate_check, "check", fake_check)
    assert ag.main(["--source", "synthetic"]) == 0
    return (env["res"] / "attention_gate.md").read_text(), seen


def test_gate_check_called_on_the_saved_candidate(env, monkeypatch):
    _, seen = run_report(env, monkeypatch, fake_result(4))
    assert seen["file"] == env["res"] / "attention_gate_candidate.py"
    assert seen["source"] == "synthetic"
    assert static_check(seen["code"]) == []


def test_report_passed_summary_and_one_row_per_start(env, monkeypatch):
    rep, _ = run_report(env, monkeypatch, fake_result(4))
    body = [ln for ln in rep.splitlines() if ln.strip()]
    assert body[0].startswith("#")
    summary = body[1]
    assert len(re.findall(r"[.!?](?:\s|$)", summary)) == 2, summary
    assert "passed" in summary.lower() and "failed" not in summary.lower()
    assert re.search(r"\b4 of (the )?5\b", summary)
    for _, date in STARTS:
        assert len([ln for ln in rep.splitlines() if ln.startswith(f"| {date}")]) == 1
    assert "not promoted" in rep.lower() or "nothing was promoted" in rep.lower()
    assert "Kirsten" in rep


def test_report_failed_summary_and_everyday_failure_words(env, monkeypatch):
    rep, _ = run_report(env, monkeypatch, fake_result(2))
    body = [ln for ln in rep.splitlines() if ln.strip()]
    summary = body[1]
    assert len(re.findall(r"[.!?](?:\s|$)", summary)) == 2, summary
    assert "failed" in summary.lower()
    assert re.search(r"\b2 of (the )?5\b", summary)
    assert "challenger_real_prices" not in rep and "no_window_much_worse" not in rep
    assert re.search(r"real option prices|real-priced|real prices", rep, re.I)
    assert "nothing was promoted" in rep.lower() or "not promoted" in rep.lower()


def test_report_rows_show_returns_dips_and_real_share(env, monkeypatch):
    rep, _ = run_report(env, monkeypatch, fake_result(3))
    row = next(ln for ln in rep.splitlines() if ln.startswith("| 2024-01-03"))
    for token in ("41.2%", "52.3%", "12.3%", "8.8%", "100.0%", "96.0%"):
        assert token in row, (token, row)
    row2 = next(ln for ln in rep.splitlines() if ln.startswith("| 2024-01-24"))
    assert "45.2%" in row2 and "56.3%" in row2 and "92.0%" in row2


def test_report_survives_a_start_that_errored(env, monkeypatch):
    res = fake_result(0)
    res["starts"][1] = {"offset": 2, "passed": False, "delta": 0.0, "error": "boom happened"}
    rep, _ = run_report(env, monkeypatch, res)
    assert "failed" in rep.lower()
    assert "boom happened" in rep or "could not" in rep.lower()


def test_report_never_writes_protected_places(env, monkeypatch):
    before = sorted(p.name for p in env["chal"].iterdir())
    cj = env["cj"].read_text()
    run_report(env, monkeypatch, fake_result(5))
    assert sorted(p.name for p in env["chal"].iterdir()) == before
    assert env["cj"].read_text() == cj
