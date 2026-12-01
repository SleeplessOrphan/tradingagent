"""Account 3 trades the champion at 5% per trade with no brakes (Kirsten, 1 Dec 2026); accounts 1 and 2 keep them."""
from datetime import date

from agent import config, guard, run_daily
from agent.config import StrategyParams


def test_no_brakes_settings_only_change_size_and_the_drawdown_brake():
    p = StrategyParams(risk_per_trade_pct=0.0218, dd_brake_pct=0.08, up_threshold=0.505)
    q = run_daily.no_brakes(p)
    assert q.risk_per_trade_pct == 0.05 and q.dd_brake_pct is None
    assert q.up_threshold == 0.505 and q.structure == p.structure     # same version otherwise
    assert run_daily.NO_BRAKES_RISK <= config.RISK.max_risk_per_trade_pct


def test_account_3_runs_without_brakes_and_its_own_files(monkeypatch, isolated_files):
    for name in ("JUDGE", "DEBATE", "NO_BRAKES"):
        monkeypatch.setattr(run_daily, name, False)
    monkeypatch.setattr(config, "GUARD", config.GUARD)        # restored after the test
    monkeypatch.setattr(run_daily, "LOG_DIR", isolated_files / "logs")
    monkeypatch.setattr(run_daily, "STATE_DIR", isolated_files / "state")
    monkeypatch.delenv("ALPACA_API_KEY_3", raising=False)
    seen = {}
    real = run_daily.for_model

    def spy(cls):
        seen["params"] = real(cls)
        return seen["params"]
    monkeypatch.setattr(run_daily, "for_model", spy)
    real_nb = run_daily.no_brakes
    monkeypatch.setattr(run_daily, "no_brakes", lambda p: seen.setdefault("used", real_nb(p)))
    assert run_daily.main(["--account", "3", "--dry-run", "--source", "synthetic"]) == 0
    assert run_daily.NO_BRAKES is True and run_daily.DEBATE is False and run_daily.JUDGE is False
    assert seen["used"].risk_per_trade_pct == 0.05 and seen["used"].dd_brake_pct is None
    assert config.GUARD.stop_pct >= 1.0                       # no -4% close-all in this run
    assert run_daily.portfolio.PATH == isolated_files / "state" / "account3" / "positions.json"
    assert (isolated_files / "logs" / "account3" / "forecasts.csv").exists()
    assert "no brakes" in (isolated_files / "logs" / "account3" / "events.csv").read_text()
    # account 3 must never write the plan that account 2 copies
    assert not any((isolated_files / "state").glob("plans/*"))


def test_15_minute_guard_leaves_only_account_3_alone(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY_3", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY_3", "s")
    assert guard.NO_GUARD == {3}
    assert "no brakes" in guard.check_account(3, date.today())["skipped"]
    assert config.GuardLimits().stop_pct == 0.04              # accounts 1 and 2 keep the 4% guard
