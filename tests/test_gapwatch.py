"""Watch-only gap check: logs, judges 'unusually wide', never raises."""
from types import SimpleNamespace

from agent import gapwatch, log


def q(mid, natural, sym="MSFT261231C00505000"):
    return SimpleNamespace(mid=mid, natural=natural, long_symbol=sym, structure="single")


def test_gap_and_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(log, "DIR", tmp_path)
    assert abs(gapwatch.gap_of(10.0, 10.5) - 0.10) < 1e-9
    assert gapwatch.gap_of(0, 1) is None
    # NVDA's starting normal gap is 2%: a 10% gap is 5x normal but under the 15% floor -> no skip
    assert gapwatch.record(q(10.0, 10.5), "NVDA", "2026-11-30") is False
    # MSFT normal 12.4%: 30% gap is over 2x and over 15% -> would skip
    assert gapwatch.record(q(10.0, 11.5), "MSFT", "2026-11-30") is True
    rows = (tmp_path / "gapwatch.csv").read_text().splitlines()
    assert len(rows) == 3 and rows[0].startswith("run_at,date,symbol")
    s = gapwatch.summary(tmp_path)
    assert s["looked_up"] == 2 and s["would_skip"] == 1


def test_normal_gap_learns_from_own_history(tmp_path, monkeypatch):
    monkeypatch.setattr(log, "DIR", tmp_path)
    for _ in range(gapwatch.MIN_HISTORY):
        gapwatch.record(q(10.0, 10.25), "QQQ", "2026-11-30")      # 5% gaps
    normal, n = gapwatch.normal_gap("QQQ")
    assert n == gapwatch.MIN_HISTORY and abs(normal - 0.05) < 1e-9


def test_never_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(log, "DIR", tmp_path)
    assert gapwatch.record(None, "AAPL", "2026-11-30") is None
