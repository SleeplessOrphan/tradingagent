"""Practice-week scorecard: health, orders and live-vs-simulation checks from the logs."""
from datetime import date

from agent import scorecard


def test_scorecard_spots_missing_runs_and_matches_the_simulation(tmp_path):
    d = tmp_path / "logs"
    d.mkdir()
    (d / "events.csv").write_text("run_at,level,message\n"
                                  "2026-11-30T14:46:00+00:00,info,run finished (trade)\n"
                                  "2026-12-01T14:46:00+00:00,error,run failed: boom\n")
    (d / "trades.csv").write_text("run_at,action,symbol,price\n2026-11-30T14:46:00+00:00,open,AAPL,5.0\n"
                                  "2026-11-30T15:50:00+00:00,filled,AAPL,5.0\n")
    (d / "forecasts.csv").write_text("run_at,date,symbol,p_up\nx,2026-11-27,AAPL,0.62\nx,2026-11-27,MSFT,0.40\n")
    h = scorecard.health(d, "2026-11-30", date(2026, 12, 1))
    assert h["status"] == "problem" and h["missing_days"] == ["2026-12-01"] and h["errors"] == 1
    o = scorecard.orders(d, "2026-11-30")
    assert o["entries_sent"] == 1 and o["filled"] == 1
    sim = {"forecasts": [{"date": "2026-11-27", "symbol": "AAPL", "p_up": 0.61}, {"date": "2026-11-27", "symbol": "MSFT", "p_up": 0.41}],
           "entries": [{"date": "2026-11-30", "symbol": "AAPL", "price": 4.8}]}
    s = scorecard.signals(d, sim, "2026-11-27")
    assert s["matched"] == 2 and s["same_direction"] == 1.0 and s["status"] == "ok"
    e = scorecard.entries(d, sim, "2026-11-30")
    assert e["same_day_and_stock"] == 1 and abs(e["live_price_vs_simulated"] - 5.0 / 4.8) < 0.01
