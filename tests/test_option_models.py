"""Real-option-market forecasters (agent/option_surface.py, agent/option_models.py): data built correctly, no
look-ahead, and v9 is unchanged where there is no option data."""
from dataclasses import replace

import numpy as np
import pandas as pd

from agent import option_models as om
from agent import option_surface as osf
from agent.backtest import run_backtest
from agent.config import BACKTEST
from agent.model import Forecast, build_dataset
from tests.test_real_options import FakeAlpaca


def _book(prices, tmp_path, start):
    return osf.OptionBook({}, client=FakeAlpaca(prices, markup=1.3, vol=0.3), cache_dir=tmp_path, bt=BACKTEST,
                          start=start)


def test_implied_vol_round_trip():
    from agent.pricing import bs_price
    p = bs_price(100, 102, 30 / 365, 0.04, 0.27, "call")
    assert abs(osf.implied_vol(p, 100, 102, 30, "call") - 0.27) < 1e-3
    assert np.isnan(osf.implied_vol(0.0, 100, 102, 30, "call"))


def test_surface_and_outcomes_from_fake_market(prices, tmp_path):
    syms = ["AAPL"]
    start = str(prices["AAPL"].index[-60].date())
    book = _book(prices, tmp_path, start)
    osf.collect(book, prices, start, syms)
    book.client = None
    s = osf.build_surface(book, prices, start, syms)
    assert len(s) == 60
    # the fake market prices every option at Black-Scholes(30% vol) x 1.3, so implied vol is above 30%
    assert (s["iv30"].dropna() > 0.3).all()
    assert s["iv_rv"].notna().any()
    o = osf.build_outcomes(book, prices, start, syms)
    assert set(o["choice"]) <= set(osf.CHOICES) and len(o)
    # results are only known after the trade: exit after entry after signal
    assert (o["entry_date"] > o["date"]).all() and (o["exit_date"] > o["entry_date"]).all()
    assert (o["ret"] >= -1).all()


def test_outcome_model_only_learns_known_results(prices, monkeypatch):
    data = build_dataset(prices, 5)
    dates = sorted(data["date"].unique())
    as_of = pd.Timestamp(dates[-100])
    syms = list(prices)
    rows = []
    for d in dates[-400:]:
        for s in syms:
            rows.append({"symbol": s, "date": pd.Timestamp(d), "choice": "call_otm2",
                         "exit_date": pd.Timestamp(d) + pd.Timedelta(days=21), "ret": 0.1})
    out = pd.DataFrame(rows)
    surf = pd.DataFrame([{"symbol": s, "date": pd.Timestamp(d), **{c: 0.3 for c in osf.SURFACE_COLS}}
                         for d in dates[-400:] for s in syms]).set_index(["symbol", "date"])
    monkeypatch.setattr(om._Base, "surface", surf)
    monkeypatch.setattr(om._Base, "outcomes", out)
    seen = {}
    real_fit = om.LGBMRegressor.fit

    def spy_fit(self, X, y, **kw):
        seen["n"] = len(X)
        return real_fit(self, X, y, **kw)

    monkeypatch.setattr(om.LGBMRegressor, "fit", spy_fit)
    om.RealCostBoth().fit(data, as_of=as_of)
    known = int((out["exit_date"] <= as_of).sum())
    assert known - 5 <= seen["n"] <= known      # nothing finishing after as_of (a few rows lack price features)


def test_no_option_data_means_plain_v9(prices, monkeypatch):
    monkeypatch.setattr(om._Base, "surface", pd.DataFrame(columns=osf.SURFACE_COLS,
                                                           index=pd.MultiIndex.from_arrays([[], []])))
    monkeypatch.setattr(om._Base, "outcomes", pd.DataFrame(columns=["symbol", "date", "choice", "exit_date", "ret"]))
    bt = replace(BACKTEST, years=1.0)
    a = run_backtest(prices, model_factory=om.V9, bt=bt)
    b = run_backtest(prices, model_factory=om.RealCostBoth, bt=bt)
    assert np.isclose(a["_curve"].iloc[-1], b["_curve"].iloc[-1])


def test_per_trade_strike_override(prices):
    """A forecast may carry settings for its own trade; they are clamped like any strategy."""
    from agent.strategy import StrategyParams

    class ITM:
        strategy = {"structure": "single", "hold_days": 5}
        name, version, retrain_every, key = "itm", "v1", 21, "itm"

        def fit(self, data, as_of=None):
            return self

        def forecast(self, rows):
            return [Forecast(s, d, 0.9, overrides={"strike_offset_pct": -0.5, "max_premium_pct": 0.15})
                    for s, d in zip(rows["symbol"], rows["date"])]

    bt = replace(BACKTEST, years=1.0)
    t = run_backtest(prices, model_factory=ITM, bt=bt)["_trades"]
    assert len(t)
    # -0.5 is clamped to the -10% bound: every call strike is in the money at entry
    p = prices
    for _, r in t.head(10).iterrows():
        spot = float(p[r["symbol"]].loc[pd.Timestamp(r["entry_date"]), "open"])
        assert r["long_k"] < spot
    assert StrategyParams().strike_offset_pct == 0.0
