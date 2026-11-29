"""Real option prices (agent/real_options.py): the backtest takes real contract prices when it has them."""
from dataclasses import replace

import numpy as np
import pandas as pd

from agent import real_options as ro
from agent.backtest import run_backtest
from agent.config import BACKTEST
from agent.pricing import bs_price


class FakeAlpaca:
    """Lists Friday contracts at $1 strikes and prices them at Black-Scholes x `markup`, so we know the answer."""

    def __init__(self, prices, markup=1.3, vol=0.3):
        self.prices, self.markup, self.vol, self.calls = prices, markup, vol, 0

    def contracts(self, u, kind, lo, hi, k_lo, k_hi):
        self.calls += 1
        out, d = [], pd.Timestamp(lo)
        while d <= pd.Timestamp(hi):
            if d.weekday() == 4:
                for k in np.arange(np.ceil(k_lo), k_hi, 1.0):
                    out.append({"symbol": f"{u}{d:%y%m%d}{kind[0].upper()}{int(k * 1000):08d}",
                                "expiry": f"{d:%Y-%m-%d}", "strike": float(k)})
            d += pd.Timedelta(days=1)
        return out

    def bars(self, symbols, start, end):
        self.calls += 1
        out = {}
        for s in symbols:
            u, exp, kind, k = s[:-15], pd.Timestamp("20" + s[-15:-9]), "call" if s[-9] == "C" else "put", int(s[-8:]) / 1000
            rows = []
            for d, r in self.prices[u].loc[start:end].iterrows():
                p = bs_price(float(r["close"]), k, max((exp - d).days, 0) / 365, 0.04, self.vol, kind) * self.markup
                if p > 0.01:
                    rows.append({"t": f"{d:%Y-%m-%d}T05:00:00Z", "o": p, "h": p, "l": p, "c": p, "v": 50, "vw": p, "n": 5})
            if rows:
                out[s] = rows
        return out


def test_book_prices_trades_from_real_contracts(prices, tmp_path):
    from agent.strategy import StrategyParams

    sp = StrategyParams(structure="single", hold_days=10, stop_loss_pct=0.5, target_dte=35, min_dte=25, max_dte=50,
                        strike_offset_pct=0.02)
    bt = replace(BACKTEST, years=1.0)
    start = str(list(prices.values())[0].index[-252].date())
    fake = FakeAlpaca(prices)
    book = ro.OptionBook({}, client=fake, cache_dir=tmp_path, bt=bt, start=start)
    res = run_backtest(prices, strategy=sp, bt=bt, book=book)
    t = res["_trades"]
    assert book.stats["entries_real"] > 0 and fake.calls > 0
    real = t[t["occ"].astype(str).str.len() > 0]
    assert len(real) > 0
    # real contracts expire on a listed Friday and use a listed strike
    assert all(pd.Timestamp(e).weekday() == 4 for e in real["expiry"])
    assert all(float(k).is_integer() for k in real["long_k"])
    # prices recorded next to the model's: the fake market is 30% above Black-Scholes at 30% vol
    pairs = pd.DataFrame(book.pairs)
    assert len(pairs) and (pairs["real"] > 0).all()
    # cache round-trip: a second book reads the downloads without calling the API
    book.save()
    again = ro.OptionBook({}, client=None, cache_dir=tmp_path, bt=bt, start=start)
    res2 = run_backtest(prices, strategy=sp, bt=bt, book=again)
    assert again.stats["entries_real"] == book.stats["entries_real"]
    assert np.isclose(res2["_curve"].iloc[-1], res["_curve"].iloc[-1])


def test_no_book_means_no_change(prices):
    bt = replace(BACKTEST, years=1.0)
    a = run_backtest(prices, bt=bt)
    b = run_backtest(prices, bt=bt, book=None)
    assert np.isclose(a["_curve"].iloc[-1], b["_curve"].iloc[-1])


def test_price_error_and_calibration_summaries():
    rows = [{"date": "2025-07-01", "symbol": "AAPL", "occ": "X", "kind": "call", "field": "vw", "spot": 100.0,
             "strike": 102.0, "dte": 30, "iv_used": 0.23, "vol20": 0.2,
             "real": bs_price(100, 102, 30 / 365, 0.04, 0.26, "call"),
             "model": bs_price(100, 102, 30 / 365, 0.04, 0.23, "call"), "volume": 10}]
    p = pd.DataFrame(rows * 3)
    err = ro.price_error_summary(p)
    assert err["all"]["median_error_pct"] < 0          # model too cheap
    assert err["box2"]["n"] == 3
    cal = ro.calibrate(p, BACKTEST)
    assert abs(cal["implied_multiplier_median"] - 1.3) < 0.01


def test_default_real_pricing_uses_shared_book_and_reports_it(prices, tmp_path, monkeypatch):
    from agent.strategy import StrategyParams

    assert BACKTEST.option_prices == "real"
    sp = StrategyParams(structure="single", hold_days=10, stop_loss_pct=0.5, target_dte=35, min_dte=25, max_dte=50,
                        strike_offset_pct=0.02)
    bt = replace(BACKTEST, years=1.0, real_prices_from=str(list(prices.values())[0].index[-252].date()))
    # tests run with AGENT_OPTION_PRICES=model: no book, estimated prices, labelled as such
    res = run_backtest(prices, strategy=sp, bt=bt)
    assert res["pricing"]["option_prices"] == "model" and res["spy_return"] is not None
    # switched on, with a cache built by a fake market, the shared book is used and the share is reported
    fake = FakeAlpaca(prices)
    seed = ro.OptionBook({}, client=fake, cache_dir=tmp_path, bt=bt, start=bt.real_prices_from)
    run_backtest(prices, strategy=sp, bt=bt, book=seed)
    seed.save()
    monkeypatch.setenv("AGENT_OPTION_PRICES", "")
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.setattr(ro, "_SHARED", {})
    monkeypatch.setattr(ro, "BAR_CACHE", tmp_path)
    book = ro.shared_book(bt, cache_dir=tmp_path)
    assert book is not None and book.client is None
    res = run_backtest(prices, strategy=sp, bt=bt, book=book)
    assert res["pricing"]["option_prices"] == "real" and res["pricing"]["entries_real"] > 0
    monkeypatch.setenv("AGENT_OPTION_PRICES", "model")
    assert ro.shared_book(bt, cache_dir=tmp_path) is None
