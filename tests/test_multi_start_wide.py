"""research/multi_start_wide.py: v9-v11 from every trading day 28 Dec 2023 to 29 Jan 2024 (offline checks)."""
import json

import pandas as pd

from research import multi_start_wide as w


def test_start_days_offsets_count_from_first_real_day():
    idx = pd.bdate_range("2023-12-20", "2024-02-05")
    prices = {"SPY": pd.DataFrame({"close": 1.0}, index=idx)}
    days = dict(w.start_days(prices, "2023-12-28", "2024-01-29"))
    assert min(days) == "2023-12-28" and max(days) == "2024-01-29"
    assert days["2024-01-02"] == 0 and days["2024-01-01"] == -1 and days["2023-12-29"] == -2
    assert days["2024-01-04"] == 2


def _row(start, ret, spy, share):
    return {"start": start, "planned_start": start, "end": "2026-11-27", "return": ret, "spy_return": spy,
            "worst_dip": -0.1, "trades": 10, "real_share": share, "error": None}


def test_summary_skips_starts_below_90pct_real_and_counts_head_to_head(tmp_path):
    res = [{"id": "v9", "name": "v9", "starts": [_row("2023-12-28", 0.5, 0.6, 0.85), _row("2024-01-02", 0.2, 0.6, 0.95),
                                                  _row("2024-01-03", 0.3, 0.6, 0.95)]},
           {"id": "v10", "name": "v10", "starts": [_row("2023-12-28", 0.9, 0.6, 0.95), _row("2024-01-02", 0.4, 0.6, 0.95),
                                                    _row("2024-01-03", 0.1, 0.6, None)]}]
    s = w.summarise(res)
    assert s["v9"]["starts_real"] == 2 and abs(s["v9"]["average"] - 0.25) < 1e-9
    assert s["v10"]["starts_real"] == 2
    assert s["head_to_head"]["v10_vs_v9"] == {"wins": 1, "of": 1, "avg_gap": 0.2}
    out = tmp_path / "x.json"
    w._save(out, res, "test", 2.9, [("2023-12-28", -2)])
    assert json.loads(out.read_text())["summary"]["v9"]["starts_run"] == 3
    md = out.with_suffix(".md").read_text()
    assert "only 85% real" in md and "S&P" in md
