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
    monkeypatch.setattr(logmod, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(logmod.append, "__defaults__", (tmp_path / "logs",))
    monkeypatch.setattr(logmod.event, "__defaults__", ("info", tmp_path / "logs"))
    from agent import config
    monkeypatch.setattr(config, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(portfolio, "PATH", tmp_path / "state" / "positions.json")
    monkeypatch.setattr(portfolio.load, "__defaults__", (tmp_path / "state" / "positions.json",))
    monkeypatch.setattr(portfolio.save, "__defaults__", (tmp_path / "state" / "positions.json",))
    return tmp_path
