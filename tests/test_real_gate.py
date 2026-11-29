"""Kirsten, 2026-11-29: "No model will be promoted on estimated prices ever"."""
from types import SimpleNamespace

import pandas as pd

from agent import scoring
from agent.improve import loop
from agent.real_options import OptionBook


def _res(score, real=None, trades=10):
    w = [{"score": score} for _ in range(6)]
    r = {"windows": w, "full": {"max_drawdown": -0.1, "trades": trades}}
    if real is not None:
        r["pricing"] = {"option_prices": "real", "trades": trades, "trades_real_priced": real}
    return r


def test_gate_refuses_estimated_prices():
    champ = _res(0.01, real=10)
    better_but_estimated = _res(0.05, real=0)
    g = scoring.gate(better_but_estimated, champ, 0.002, 3, 0.01, 0.05, 0.03, None, 0.9)
    assert not g["passed"] and not g["checks"]["challenger_real_prices"] and g["checks"]["champion_real_prices"]
    assert g["challenger_real_share"] == 0.0
    assert scoring.gate(_res(0.05, real=10), champ, 0.002, 3, 0.01, 0.05, 0.03, None, 0.9)["passed"]
    # a champion scored on estimates cannot be beaten "fairly" either: nothing is promoted until both are real
    assert not scoring.gate(_res(0.05, real=10), _res(0.01), 0.002, 3, 0.01, 0.05, 0.03, None, 0.9)["passed"]
    # 9 of 10 real is enough, 8 is not
    assert scoring.gate(_res(0.05, real=9), champ, 0.002, 3, 0.01, 0.05, 0.03, None, 0.9)["checks"]["challenger_real_prices"]
    assert not scoring.gate(_res(0.05, real=8), champ, 0.002, 3, 0.01, 0.05, 0.03, None, 0.9)["checks"]["challenger_real_prices"]
    # old callers without the rule are unchanged
    assert "challenger_real_prices" not in scoring.gate(_res(0.05), champ, 0.002, 3, 0.01, 0.05)["checks"]


def test_real_years_starts_the_replay_on_the_first_real_day():
    idx = pd.bdate_range("2022-01-03", "2026-11-27")
    prices = {"SPY": pd.DataFrame({"close": 1.0}, index=idx)}
    y = loop.real_years(prices)
    n = int((idx >= pd.Timestamp("2024-01-02")).sum())
    assert int(252 * y) == n and idx[-int(252 * y)] == pd.Timestamp("2024-01-02")
    assert loop.real_years({"SPY": pd.DataFrame({"close": 1.0}, index=pd.bdate_range("2026-06-01", periods=50))}) is None


def test_keyless_book_lists_what_it_could_not_look_up(tmp_path):
    book = OptionBook({}, client=None, cache_dir=tmp_path, start="2024-01-02")
    sp = SimpleNamespace(min_dte=28, max_dte=55, target_dte=40)
    idea = SimpleNamespace(kind="call", long_strike_target=500.0)
    assert book.entry("SPY", idea, 500.0, pd.Timestamp("2024-03-04"), sp) is None
    assert book.entry("SPY", idea, 500.0, pd.Timestamp("2024-03-04"), sp) is None
    w = book.wanted_unique()
    assert w == [{"what": "entry", "symbol": "SPY", "kind": "call", "target": 500.0, "day": "2024-03-04",
                  "min_dte": 28, "max_dte": 55, "target_dte": 40}]
    # a contract already in the cache but without bars for the hold: asked once, through expiry
    t = SimpleNamespace(symbol="SPY", occ="SPY240419C00500000", expiry=pd.Timestamp("2024-04-19"), real_ratio=1.0)
    book.value(t, pd.Timestamp("2024-03-05"), "c", 1.0, 500.0, 0.2)
    book.value(t, pd.Timestamp("2024-03-06"), "c", 1.0, 500.0, 0.2)
    bars = [x for x in book.wanted if x["what"] == "bars"]
    assert bars == [{"what": "bars", "occ": "SPY240419C00500000", "date": "2024-03-05", "end": "2024-04-19"}]
    # before the real-price record nothing is asked
    book.entry("SPY", idea, 500.0, pd.Timestamp("2023-06-01"), sp)
    assert len(book.wanted_unique()) == 2


def test_fill_wanted_needs_keys(monkeypatch, tmp_path):
    from agent.real_options import fill_wanted
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    assert fill_wanted([{"what": "bars", "occ": "X", "date": "2024-03-05", "end": "2024-04-19"}], cache_dir=tmp_path)["error"]
    assert fill_wanted([], cache_dir=tmp_path) == {"asked": 0}


def test_one_weak_window_is_flagged_not_blocking():
    champ = _res(0.02, real=10)
    weak = _res(0.06, real=10)
    weak["windows"][2] = {"score": -0.05}           # far worse in one half-year, much better overall
    strict = scoring.gate(weak, champ, 0.002, 3, 0.01, 0.05, 0.03, None, 0.9)
    assert not strict["passed"] and not strict["checks"]["no_window_much_worse"]
    soft = scoring.gate(weak, champ, 0.002, 3, 0.01, 0.05, 0.03, None, 0.9, ("no_window_much_worse",))
    assert soft["passed"] and soft["flags"] == ["no_window_much_worse"]
    # advisory never rescues a version that is worse overall
    worse = _res(0.01, real=10)
    assert not scoring.gate(worse, champ, 0.002, 3, 0.01, 0.05, 0.03, None, 0.9, ("no_window_much_worse",))["passed"]


def test_cache_only_never_downloads(monkeypatch, tmp_path):
    """AGENT_OPTION_CACHE_ONLY=1: the shared book has no download client even when Alpaca keys are set."""
    from agent import real_options

    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "s")
    monkeypatch.setenv("AGENT_OPTION_CACHE_ONLY", "1")
    monkeypatch.delenv("AGENT_OPTION_PRICES", raising=False)
    monkeypatch.setattr(real_options, "_SHARED", {})
    (tmp_path / "bars.csv.gz").write_bytes(__import__("gzip").compress(b"occ,date\n"))
    book = real_options.shared_book(cache_dir=tmp_path)
    assert book is not None and book.client is None
