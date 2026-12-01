"""Tests for research/idle_money.py (task #137). Expected module: research.idle_money.

Assumed JSON layout of idle_money.json (see .pipeline/questions.md):
  {"overall": {"days", "share_days_no_trade", "avg_open_trades", "avg_share_tied_up",
               "busiest_day": {"date", "open_trades"}},
   "quarters": [{"quarter": "2024 Q1", "trades_opened", "avg_open_trades", "avg_share_tied_up", "pnl", ...}, ...]}
Shares are fractions (0.05 = 5%). --out is a folder that receives idle_money.json and idle_money.md.
"""
import csv
import json
import re

import pytest

from research import idle_money

HEADER = ["symbol", "kind", "long_k", "short_k", "expiry", "qty", "entry_date", "entry_idx", "entry_price", "p_up",
          "structure", "style", "exit_idx", "exit_date", "exit_price", "reason", "occ", "real_ratio", "pnl"]


def _trade(entry, exit_, qty, price, pnl):
    row = dict.fromkeys(HEADER, "")
    row.update(symbol="AAPL", kind="call", long_k=100, short_k=100, expiry="2024-12-20", qty=qty, entry_date=entry,
               entry_price=price, p_up=0.6, structure="single", exit_date=exit_, exit_price=price, reason="x",
               real_ratio=1.0, pnl=pnl)
    return row


def _write(folder, trades, equity):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "trades.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(trades)
    with open(folder / "equity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "equity"])
        w.writerows(equity)


TRADES = [
    _trade("2024-01-03", "2024-01-08", 2, 1.0, 100.0),    # A: open 01-03, 01-04, 01-05; cost 200
    _trade("2024-01-04", "2024-01-09", 1, 5.0, -50.0),    # B: open 01-04, 01-05, 01-08; cost 500
    _trade("2024-01-05", "2024-01-08", 1, 1.0, 10.0),     # D: open 01-05 only; cost 100
    _trade("2024-04-01", "2024-04-03", 1, 10.0, 300.0),   # C: open 04-01, 04-02; cost 1000
]
EQ_Q1 = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10"]
EQUITY = ([(d, 10000.0) for d in EQ_Q1]
          + [(d, 20000.0) for d in ["2024-04-01", "2024-04-02", "2024-04-03"]]
          + [(d, 10000.0) for d in ["2024-07-01", "2024-07-02"]])


@pytest.fixture
def report(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    _write(src, TRADES, EQUITY)
    idle_money.main(["--dir", str(src), "--out", str(out)])
    data = json.loads((out / "idle_money.json").read_text())
    md = (out / "idle_money.md").read_text()
    return data, md


def test_overall_numbers(report):
    o = report[0]["overall"]
    # open trades per day: 0,1,2,3,1,0,0 | 1,1,0 | 0,0  -> 9 trade-days over 12 days, 6 empty days
    assert o["share_days_no_trade"] == pytest.approx(6 / 12)
    assert o["avg_open_trades"] == pytest.approx(9 / 12)
    # tied-up money / equity: Q1 (200+700+800+500)/10000, Q2 (1000+1000)/20000
    assert o["avg_share_tied_up"] == pytest.approx((0.22 + 0.10) / 12)
    assert o["busiest_day"]["date"] == "2024-01-05"
    assert o["busiest_day"]["open_trades"] == 3


def test_quarter_rows(report):
    rows = {r["quarter"]: r for r in report[0]["quarters"]}
    assert list(rows) == ["2024 Q1", "2024 Q2", "2024 Q3"]
    q1, q2, q3 = rows["2024 Q1"], rows["2024 Q2"], rows["2024 Q3"]
    assert q1["trades_opened"] == 3 and q2["trades_opened"] == 1 and q3["trades_opened"] == 0
    assert q1["avg_open_trades"] == pytest.approx(7 / 7)
    assert q2["avg_open_trades"] == pytest.approx(2 / 3)
    assert q3["avg_open_trades"] == 0
    assert q1["avg_share_tied_up"] == pytest.approx(0.22 / 7)
    assert q2["avg_share_tied_up"] == pytest.approx(0.10 / 3)
    assert q3["avg_share_tied_up"] == 0
    assert q1["pnl"] == pytest.approx(60.0)
    assert q2["pnl"] == pytest.approx(300.0)
    assert q3["pnl"] == 0


def test_markdown_has_quarter_rows_and_sections(report):
    md = report[1]
    for q in ("2024 Q1", "2024 Q2", "2024 Q3"):
        assert md.count(q) >= 1
    low = md.lower()
    assert "what this means" in low
    assert "tied up" in low and "open trade" in low
    assert "2024-01-05" in md  # busiest day is shown


def test_starts_with_two_sentence_summary(report):
    paras = [p.strip() for p in report[1].split("\n\n")]
    paras = [p for p in paras if p and not p.lstrip().startswith("#")]
    first = paras[0]
    assert not first.startswith("|")
    sentences = re.findall(r"[^.!?]+[.!?](?=\s|$)", first.replace("\n", " "))
    assert len(sentences) == 2


def test_exit_day_not_counted_and_same_day_trade_never_open(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    _write(src, [_trade("2024-02-05", "2024-02-05", 1, 1.0, 0.0)],
           [("2024-02-05", 1000.0), ("2024-02-06", 1000.0)])
    idle_money.main(["--dir", str(src), "--out", str(out)])
    d = json.loads((out / "idle_money.json").read_text())
    assert d["overall"]["share_days_no_trade"] == 1.0
    assert d["overall"]["avg_open_trades"] == 0
    assert d["quarters"][0]["trades_opened"] == 1


def test_duplicate_rows_are_two_trades_and_weekends_are_skipped(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    t = _trade("2024-02-02", "2024-02-06", 1, 2.0, 5.0)   # Fri -> Tue, a weekend between
    _write(src, [t, dict(t)],
           [("2024-02-02", 1000.0), ("2024-02-05", 1000.0), ("2024-02-06", 1000.0)])
    idle_money.main(["--dir", str(src), "--out", str(out)])
    d = json.loads((out / "idle_money.json").read_text())
    assert d["overall"]["avg_open_trades"] == pytest.approx(4 / 3)       # 2 trades on 2 of 3 days
    assert d["overall"]["share_days_no_trade"] == pytest.approx(1 / 3)
    assert d["overall"]["avg_share_tied_up"] == pytest.approx((0.4 + 0.4) / 3)  # 2*2*1*100 = 400 per day
    assert d["quarters"][0]["trades_opened"] == 2


def test_trade_still_open_after_last_equity_day(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    _write(src, [_trade("2024-02-05", "2024-03-01", 1, 1.0, 0.0)],
           [("2024-02-05", 1000.0), ("2024-02-06", 1000.0)])
    idle_money.main(["--dir", str(src), "--out", str(out)])
    o = json.loads((out / "idle_money.json").read_text())["overall"]
    assert o["share_days_no_trade"] == 0.0
    assert o["avg_open_trades"] == pytest.approx(1.0)


def test_no_trades_at_all(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    _write(src, [], [("2024-02-05", 1000.0), ("2024-02-06", 1000.0)])
    idle_money.main(["--dir", str(src), "--out", str(out)])
    d = json.loads((out / "idle_money.json").read_text())
    assert d["overall"]["share_days_no_trade"] == 1.0
    assert d["quarters"][0]["trades_opened"] == 0


@pytest.mark.parametrize("missing", ["both", "trades.csv", "equity.csv"])
def test_missing_files_give_plain_message(tmp_path, capsys, missing):
    src, out = tmp_path / "in", tmp_path / "out"
    _write(src, TRADES, EQUITY)
    for name in ("trades.csv", "equity.csv"):
        if missing in ("both", name):
            (src / name).unlink()
    idle_money.main(["--dir", str(src), "--out", str(out)])  # must not raise
    c = capsys.readouterr()
    text = c.out + c.err
    assert text.strip()
    assert "Traceback" not in text
    names = ["trades.csv", "equity.csv"] if missing == "both" else [missing]
    assert any(n in text for n in names)


def test_missing_folder_does_not_crash(tmp_path, capsys):
    idle_money.main(["--dir", str(tmp_path / "nope"), "--out", str(tmp_path / "out")])
    c = capsys.readouterr()
    assert (c.out + c.err).strip()
