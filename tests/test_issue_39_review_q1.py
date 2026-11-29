"""Review: 2024Q1 must be listed even when the saved S&P record starts on 2024-01-02 (as the real one does)."""
import numpy as np
import pandas as pd

from research import market_types as mt


def test_2024q1_listed_when_benchmark_starts_in_january(tmp_path):
    d = tmp_path / "scores"
    (d / "champion_backtest").mkdir(parents=True)
    days = pd.bdate_range("2024-01-02", "2024-09-30")
    spy = 100000 * (1.0005) ** np.arange(len(days))
    pd.DataFrame({"date": days, "spy_buy_and_hold": spy, "cash": 100000.0}).to_csv(
        d / "champion_backtest" / "benchmark.csv", index=False)
    data = mt.build(d, tmp_path / "a.md", tmp_path / "a.json")
    assert "2024Q1" in [q["quarter"] for q in data["quarters"]]
