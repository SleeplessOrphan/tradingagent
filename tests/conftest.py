import pytest

from agent import log as logmod
from agent import portfolio
from agent.data import synthetic_prices


@pytest.fixture
def prices():
    return synthetic_prices(["SPY", "QQQ", "AAPL"], years=3)


@pytest.fixture(autouse=True)
def isolated_files(tmp_path, monkeypatch):
    """Keep tests from touching the real logs/ and state/."""
    # synthetic prices: real option bars (data/real_options/) would not match them, so tests price with the estimate
    monkeypatch.setenv("AGENT_OPTION_PRICES", "model")
    monkeypatch.setattr(logmod, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(logmod, "DIR", tmp_path / "logs")
    from agent import config
    monkeypatch.setattr(config, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(portfolio, "PATH", tmp_path / "state" / "positions.json")
    from agent import health
    health.reset()   # problems noted by one test's reconcile must not block the next test's entries
    return tmp_path
