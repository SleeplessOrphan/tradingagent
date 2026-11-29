import json

import numpy as np
import pandas as pd

from agent import quarter_blocks as qb


def _write(d, days, spy, eq):
    (d / "champion_backtest").mkdir()
    pd.DataFrame({"date": days, "spy_buy_and_hold": spy, "cash": 100000.0}).to_csv(d / "champion_backtest" / "benchmark.csv", index=False)
    pd.DataFrame({"date": days, "equity": eq}).to_csv(d / "champion_backtest" / "equity.csv", index=False)
    (d / "champion.json").write_text(json.dumps({"champion": "v9", "pricing": {"option_prices": "real", "trades_real_priced": 5}}))


def test_blocks_are_independent_and_kinds_follow_spy(tmp_path):
    days = pd.bdate_range("2023-12-01", "2024-06-28")
    n = len(days)
    spy = np.where(days < "2024-04-01", 100000 * (1 + 0.0008) ** np.arange(n), 0)   # calm climb in Q1
    q2 = days >= "2024-04-01"
    spy[q2] = spy[~q2][-1] * (1 + 0.025 * np.sin(np.arange(q2.sum())))               # wild in Q2
    eq = np.linspace(100000, 110000, n)
    _write(tmp_path, days, spy, eq)
    d = qb.build(tmp_path)
    kinds = {q["quarter"]: q["kind"] for q in d["quarters"]}
    assert kinds == {"2024Q1": "smooth", "2024Q2": "jumpy"}
    v9 = next(l for l in d["lines"] if l["id"] == "v9")
    assert v9["real"] is True
    b1, b2 = v9["blocks"]
    assert b1["end"] == b2["start"]                       # each block starts where the last one ended
    assert abs(b1["change"] - (b1["end"] - b1["start"])) < 0.01
    assert abs(b1["pct"] - (b1["end"] / b1["start"] - 1)) < 1e-4
    assert v9["by_kind"]["smooth"]["blocks"] == 1 and v9["by_kind"]["flat"]["blocks"] == 0


def test_flat_when_spy_barely_moves(tmp_path):
    days = pd.bdate_range("2023-12-01", "2024-03-29")
    spy = 100000 * (1 + 0.0001 * np.sin(np.arange(len(days)) / 5))
    _write(tmp_path, days, spy, np.full(len(days), 100000.0))
    assert qb.build(tmp_path)["quarters"][0]["kind"] == "flat"


def test_missing_files_give_empty(tmp_path):
    assert qb.build(tmp_path) == {}
