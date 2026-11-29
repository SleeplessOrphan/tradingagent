"""Review: a line whose record starts part-way through a quarter must not be scored for that quarter
(agent.quarter_blocks leaves it out); only the very first quarter of the S&P record is measured from its first close."""
import json

import numpy as np
import pandas as pd

from research import market_types as mt


def test_line_starting_mid_quarter_is_not_scored_for_that_quarter(tmp_path):
    d = tmp_path / "scores"
    (d / "champion_backtest").mkdir(parents=True)
    days = pd.bdate_range("2024-01-02", "2024-09-30")
    spy = 100000 * (1.0005) ** np.arange(len(days))
    pd.DataFrame({"date": days, "spy_buy_and_hold": spy, "cash": 100000.0}).to_csv(
        d / "champion_backtest" / "benchmark.csv", index=False)
    late = [[x.strftime("%Y-%m-%d"), 100000 + 10 * i]
            for i, x in enumerate(pd.bdate_range("2024-08-15", "2024-09-30"))]
    (d / "versions_packv9_3y.json").write_text(json.dumps(
        {"versions": [{"id": "late", "name": "Late", "curve": late}]}))
    (d / "regimes_packv9_3y.json").write_text(json.dumps(
        {"pricing": {"option_prices": "real", "trades_real_priced": 9}, "results": []}))
    data = mt.build(d, tmp_path / "a.md", tmp_path / "a.json")
    played = sum(r["quarters_played"] for rows in data["tables"].values() for r in rows if r["id"] == "late")
    assert played == 0
