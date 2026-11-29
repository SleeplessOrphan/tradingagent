import csv
import json

from agent import analysis
from agent.dashboard import describe_strategy


def test_single_option_strategy_is_described_as_buying_one_option():
    lines = describe_strategy({"structure": "single", "target_dte": 40, "risk_per_trade_pct": 0.023})
    text = " ".join(lines)
    assert "BUYS one option" in text and "SELLS" not in text
    assert "about 40 days out" in text and "2.3%" in text


def test_analysis_names_the_version_whose_run_it_is(tmp_path):
    (tmp_path / "champion.json").write_text(json.dumps({"champion": "v10", "model_key": "new_key",
                                                       "windows": [{"start": "2024-01-02", "end": "2024-06-28",
                                                                    "total_return": 0.5}]}))
    bt = tmp_path / "champion_backtest"
    bt.mkdir()
    with open(bt / "equity.csv", "w", newline="") as f:
        csv.writer(f).writerows([["date", "equity"], ["2024-01-02", 100000], ["2024-06-28", 110000]])
    with open(bt / "trades.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "kind", "entry_date", "exit_date", "pnl", "occ", "reason"])
        w.writerow(["SPY", "call", "2024-01-03", "2024-01-20", "1000", "SPY240216C00480000", "holding period over"])
    out = analysis.build(tmp_path, [], "title", backtest_key="old_key", backtest_version="v9")
    assert out["headline"].startswith("Note: this is still v9's") and "V9 (old_key)" in out["headline"]
    assert "Half-year by half-year" not in out["sections"]  # champion.json's windows belong to v10, not this run
    assert "100% of its trades" in out["note"]
