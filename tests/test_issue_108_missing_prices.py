"""Task 108: research/missing_prices.py lists trades priced from estimates instead of real option prices.

Expected module: research.missing_prices with main(argv) taking --source/--years/--only/--out.
--out is the CSV path (e.g. tmp/missing_prices.csv); the report is the same path with .md (as research.best_by_type does).
The keyless child process (python -m agent.regimes --worker ...) is faked by patching subprocess.run; the fake writes
a run_one-style result whose "trades" list has dicts: date, symbol, kind, exit_date, and (as the task says "as far as the
trade list gives them") occ, strike, expiry, style. Column names in the CSV are not pinned: tests look for values.
"""
import csv
import json
import re
import subprocess
from pathlib import Path

from agent import regimes
from research import missing_prices as mp


def _t(date, symbol, occ="", kind="call", strike=100.0, expiry="2024-03-15", style="single", exit_date="2024-02-20"):
    return {"date": date, "symbol": symbol, "kind": kind, "price": 1.0, "qty": 1, "exit_date": exit_date,
            "reason": "x", "exit_price": 1.1, "pnl": 1.0, "occ": occ, "strike": strike, "expiry": expiry, "style": style}


TRADES = {
    "v5": [
        _t("2023-12-20", "SPY"),                                             # before first real day: ignored
        _t("2024-01-02", "SPY", occ="SPY240315C00100000"),                   # real, on the boundary day
        _t("2024-01-03", "AAPL", kind="put", strike=190.0, expiry="2024-02-16", exit_date="2024-01-30"),   # estimated
        _t("2024-01-04", "AAPL", kind="put", strike=190.0, expiry="2024-02-16", exit_date="2024-01-31"),   # same contract
        _t("2024-01-05", "NVDA", style="spread", strike=500.0, expiry="2024-02-16", exit_date="2024-01-25"),
        _t("2024-01-08", "MSFT", occ="MSFT240315C00400000"),
    ],
    "v6": [
        _t("2024-01-02", "QQQ", style="spread", strike=400.0, expiry="2024-03-15", exit_date="2024-01-22"),
        _t("2024-01-09", "QQQ", occ="QQQ240315C00400000"),
    ],
}


class Fake:
    def __init__(self, trades=TRADES, fail=()):
        self.trades, self.fail, self.jobs, self.seen = trades, set(fail), regimes.jobs(), []

    def __call__(self, cmd, *a, **kw):
        cmd = [str(c) for c in cmd]
        if "--worker" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        job = json.loads(Path(cmd[cmd.index("--job") + 1]).read_text())
        jid = [k for k, v in self.jobs.items() if {**v, "keep_trades": job.get("keep_trades")} == job or v == job][0]
        self.seen.append((jid, job.get("keep_trades"), float(cmd[cmd.index("--years") + 1])))
        o = Path(cmd[cmd.index("--out") + 1])
        if jid in self.fail:
            o.write_text(json.dumps({"error": "ValueError: boom", "traceback": "Traceback (most recent call last) ..."}))
        else:
            o.write_text(json.dumps({"full": {"total_return": 0.1, "trades": 5}, "pricing": None,
                                     "period": ["2024-01-02", "2025-01-02"], "curve": [],
                                     "trades": self.trades.get(jid, []), "forecasts": []}))
        return subprocess.CompletedProcess(cmd, 0, "", "")


def _run(tmp_path, monkeypatch, only="v5,v6", **kw):
    out = tmp_path / "missing_prices.csv"
    fake = Fake(**kw)
    monkeypatch.setattr(subprocess, "run", fake)
    assert mp.main(["--source", "synthetic", "--years", "0.5", "--only", only, "--out", str(out)]) in (0, None)
    rows = list(csv.DictReader(out.open()))
    return rows, out.with_suffix(".md").read_text(), fake


def _vals(row):
    return {str(v).strip() for v in row.values()}


def test_csv_lists_exactly_the_trades_without_a_contract_code(tmp_path, monkeypatch):
    rows, _, _ = _run(tmp_path, monkeypatch)
    assert len(rows) == 4  # v5: AAPL x2, NVDA; v6: QQQ spread
    v5 = [r for r in rows if "v5" in _vals(r)]
    v6 = [r for r in rows if "v6" in _vals(r)]
    assert sorted(next(v for v in _vals(r) if v in ("AAPL", "NVDA")) for r in v5) == ["AAPL", "AAPL", "NVDA"]
    assert len(v6) == 1 and "QQQ" in _vals(v6[0])
    nvda = next(r for r in v5 if "NVDA" in _vals(r))
    v = _vals(nvda)
    assert {"2024-01-05", "2024-01-25", "2024-02-16", "spread", "call"} <= v
    assert any(x in ("500", "500.0") for x in v)
    aapl = next(r for r in v5 if "2024-01-03" in _vals(r))
    assert {"put", "2024-01-30", "single", "2024-02-16"} <= _vals(aapl)


def test_real_priced_trades_not_listed(tmp_path, monkeypatch):
    rows, _, _ = _run(tmp_path, monkeypatch)
    text = json.dumps(rows)
    assert "MSFT" not in text and "SPY" not in text


def test_trades_before_first_real_day_not_counted(tmp_path, monkeypatch):
    trades = {"v5": [_t("2023-12-29", "TSLA"), _t("2024-01-01", "TSLA"), _t("2024-01-02", "AMD")]}
    rows, md, _ = _run(tmp_path, monkeypatch, only="v5", trades=trades)
    assert [r for r in rows if "TSLA" in _vals(r)] == []
    assert len([r for r in rows if "AMD" in _vals(r)]) == 1
    assert "TSLA" not in md


def test_replay_uses_keep_trades_once(tmp_path, monkeypatch):
    _, _, fake = _run(tmp_path, monkeypatch)
    assert sorted(j for j, _, _ in fake.seen) == ["v5", "v6"]   # one replay each, not five
    assert all(k is True for _, k, _ in fake.seen)


def _section(md, jid):
    parts = re.split(r"(?m)^#+ ", md)
    hits = [p for p in parts if re.match(rf"\W*{jid}\b", p)]
    assert hits, f"no section for {jid}"
    return hits[0]


def test_report_counts_per_technique(tmp_path, monkeypatch):
    _, md, _ = _run(tmp_path, monkeypatch)
    s5 = _section(md, "v5")
    # real period: 5 trades (the 2023 one is dropped): 2 real, 3 estimated, 2 distinct missing contracts
    nums = re.findall(r"\d+", s5)
    for n in ("5", "2", "3"):
        assert n in nums
    assert re.search(r"(?i)\b2\b[^\n]*contract|contract[^\n]*\b2\b", s5)
    assert "AAPL" in s5 and "NVDA" in s5 and "spread" in s5.lower()
    s6 = _section(md, "v6")
    assert re.search(r"(?i)\b1\b[^\n]*contract|contract[^\n]*\b1\b", s6)
    assert "QQQ" in s6


def test_failed_replay_gives_plain_error_line(tmp_path, monkeypatch):
    rows, md, _ = _run(tmp_path, monkeypatch, fail=("v5",))
    assert "Traceback" not in md
    s5 = _section(md, "v5")
    assert "boom" in s5 and re.search(r"(?i)fail|could not|error", s5)
    assert any("v6" in _vals(r) for r in rows)   # the study carried on
    assert not any("v5" in _vals(r) for r in rows)


def test_all_replays_failing_does_not_crash(tmp_path, monkeypatch):
    rows, md, _ = _run(tmp_path, monkeypatch, fail=("v5", "v6"))
    assert rows == [] and md.strip()


def test_replay_that_raises_is_caught(tmp_path, monkeypatch):
    def boom(cmd, *a, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)
    out = tmp_path / "m.csv"
    monkeypatch.setattr(subprocess, "run", boom)
    assert mp.main(["--source", "synthetic", "--years", "0.5", "--only", "v5", "--out", str(out)]) in (0, None)
    assert "v5" in out.with_suffix(".md").read_text()


def test_report_opens_with_two_sentence_summary(tmp_path, monkeypatch):
    _, md, _ = _run(tmp_path, monkeypatch)
    body = [ln for ln in md.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    first = body[0]
    assert len(re.findall(r"[.!?](?:\s|$)", first)) == 2, first
    assert "4" in first
    assert re.search(r"(?i)spread", first)


def test_no_estimated_trades_gives_header_only_csv(tmp_path, monkeypatch):
    trades = {"v5": [_t("2024-01-03", "SPY", occ="SPY240315C00100000")]}
    rows, md, _ = _run(tmp_path, monkeypatch, only="v5", trades=trades)
    assert rows == [] and "v5" in md


def test_empty_trade_list(tmp_path, monkeypatch):
    rows, md, _ = _run(tmp_path, monkeypatch, only="v5", trades={"v5": []})
    assert rows == [] and "v5" in md


def test_duplicate_rows_each_listed_but_contract_counted_once(tmp_path, monkeypatch):
    t = _t("2024-01-03", "AAPL")
    rows, md, _ = _run(tmp_path, monkeypatch, only="v5", trades={"v5": [t, dict(t)]})
    assert len(rows) == 2
    assert re.search(r"(?i)\b1\b[^\n]*contract|contract[^\n]*\b1\b", _section(md, "v5"))
