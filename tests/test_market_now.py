import numpy as np
import pandas as pd

from agent.market_now import build, kind_of, readings, words


def _prices(vol=0.005, drift=0.0005, n=300, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n)
    common = rng.normal(drift, vol, n)
    out = {}
    for i, s in enumerate(["SPY", "QQQ", "AAPL", "MSFT", "XLK", "XLY"]):
        r = common + rng.normal(0, vol / 2, n) + (0.0005 if s == "QQQ" else 0)
        out[s] = pd.DataFrame({"close": 100 * np.cumprod(1 + r)}, index=idx)
    return out


def test_calm_climb_is_smooth_up_and_tech_leads():
    p = build(_prices(vol=0.004, drift=0.002), market=pd.DataFrame())
    r = p["readings"]
    assert r["q_kind"] == "smooth_up" and p["headline"] == "Steady climb"
    assert r["qqq_vs_spy"] > 0 and r["vs_200"] > 0
    assert any(l["lens"] == "Tech" and "leading" in l["text"] for l in p["lines"])
    assert "Main system: its best market" in p["suits"][0]


def test_jumpy_fall_and_crash_pause_note():
    pr = _prices(vol=0.02, drift=-0.002)
    closes = pd.DataFrame({s: d["close"] for s, d in pr.items()})
    vix = pd.DataFrame({"vix": np.linspace(15, 25, len(closes))}, index=closes.index)
    r = readings(closes, vix, crash=3.3)
    assert r["q_kind"] == "jumpy" and r["vix"] == 25 and r["vix_change"] > 0
    w = words(r)
    assert w["suits"][0].startswith("Crash searches are at 3.3x usual")
    assert any("(the pause level is 2x)" in l["text"] for l in w["lines"])


def test_flat_label():
    s = pd.Series(100 + np.tile([0.1, -0.1], 40), index=pd.bdate_range("2025-01-01", periods=80))
    assert kind_of(s)["kind"] == "flat"
