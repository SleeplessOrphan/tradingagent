"""v11's sit-out days are written to the run log, and the practice track is scored only on those days."""
import csv
from datetime import date

import pandas as pd

from agent import log, run_daily, shadow
from agent.model import Forecast


class FakeV11:
    CRASH_COL, CRASH_X = "ev_crash_search", 2.0

    def forecast(self, rows):
        crash = rows[self.CRASH_COL] if self.CRASH_COL in rows else pd.Series([float("nan")] * len(rows))
        return [Forecast(s, d, 0.5 if c >= 2.0 else 0.7) for s, d, c in zip(rows["symbol"], rows["date"], crash)]


def _latest(reading):
    return pd.DataFrame({"symbol": ["AAPL", "MSFT"], "date": [pd.Timestamp("2026-11-27")] * 2,
                         "ev_crash_search": [reading, reading]})


def _rows(kind):
    f = log.DIR / f"{kind}.csv"
    return list(csv.DictReader(f.open())) if f.exists() else []


def test_stand_aside_is_logged_with_the_reason():
    m, latest = FakeV11(), _latest(2.92)
    fcs = m.forecast(latest)
    run_daily.note_stand_aside(m, latest, fcs, "c900")
    assert set(run_daily.STOOD_ASIDE) == {"AAPL", "MSFT"}
    r = _rows("stand_aside")[0]
    assert r["reading"] == "2.92" and r["symbols"] == "AAPL MSFT" and "AAPL:0.700" in r["would_have_p_up"]
    assert any("standing aside" in e["message"] for e in _rows("events"))
    # the skip log says it was a choice, not "not sure enough"
    run_daily._open_one(None, [], None, fcs[0], {"AAPL": 500.0}, run_daily.STRATEGY, "c900", True, date.today(),
                        {"opened": 0})
    assert "stood aside on purpose" in _rows("skips")[-1]["reason"]


def test_normal_day_logs_no_stand_aside():
    m, latest = FakeV11(), _latest(1.69)
    run_daily.note_stand_aside(m, latest, m.forecast(latest), "c900")
    assert run_daily.STOOD_ASIDE == {} and _rows("stand_aside") == []
    assert any("trading as normal" in e["message"] for e in _rows("events"))


def test_models_without_the_rule_are_untouched():
    run_daily.note_stand_aside(object(), _latest(3.0), [], "c258")
    assert run_daily.STOOD_ASIDE == {} and _rows("events") == []


def test_sitout_report_counts_only_sitout_days(tmp_path):
    f = tmp_path / "stand_aside.csv"
    f.write_text("run_at,date\n2026-11-30T14:46:01+00:00,2026-11-27\n")
    days = shadow.sitout_days(f)
    assert days == ["2026-11-30"]
    entries = [{"date": "2026-11-30", "symbol": "NVDA", "pnl": 120.0}, {"date": "2026-12-01", "symbol": "AAPL", "pnl": -500.0}]
    r = shadow.sitout_report(entries, days)
    assert r["total_pnl"] == 120.0 and r["verdict"] == "would have made a profit" and len(r["trades"]) == 1
    assert shadow.sitout_report([], days)["verdict"] == "no practice trades on those days"
    assert shadow.sitout_report(entries, [])["verdict"] == "no stand-aside days yet"
