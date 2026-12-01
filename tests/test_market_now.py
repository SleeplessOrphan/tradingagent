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


def test_equal_weight_small_caps_and_world_lines():
    pr = _prices(vol=0.004, drift=0.001)
    idx = pr["SPY"].index
    spy = pr["SPY"]["close"]
    pr["IWM"] = pd.DataFrame({"close": spy * np.geomspace(1, 2.0, len(idx))}, index=idx)     # small caps ahead
    extra = {"RSP": pd.DataFrame({"close": spy * np.geomspace(1, 0.5, len(idx))}, index=idx)}  # giants carry it
    widx = pd.bdate_range("2025-01-02", periods=300)
    world = {"^N225": pd.Series(np.linspace(100, 120, 300), index=widx),
             "^FTSE": pd.Series(np.linspace(100, 90, 300), index=widx)}
    p = build(pr, market=pd.DataFrame(), extra=extra, world=world)
    r = p["readings"]
    assert r["rsp_vs_spy"] < 0 < r["iwm_vs_spy"]
    broad = next(l["text"] for l in p["lines"] if l["lens"] == "Big or broad")
    assert "a few giants are doing the lifting" in broad and "a sign of confidence" in broad
    names = [w["name"] for w in r["world"]]
    assert names == ["Japan (Nikkei 225)", "UK (FTSE 100)"]
    assert r["world"][0]["month"] > 0 > r["world"][1]["month"]
    world_line = next(l["text"] for l in p["lines"] if l["lens"] == "World markets")
    assert "Japan (Nikkei 225)" in world_line and "context only" in world_line


def test_extra_funds_stay_out_of_the_23_name_readings():
    pr = _prices()
    base = build(pr, market=pd.DataFrame())["readings"]
    idx = pr["SPY"].index
    extra = {"RSP": pd.DataFrame({"close": np.linspace(100, 50, len(idx))}, index=idx)}
    with_rsp = build(pr, market=pd.DataFrame(), extra=extra)["readings"]
    assert with_rsp["breadth"] == base["breadth"] and with_rsp["corr20"] == base["corr20"]


def test_no_world_data_means_no_world_line():
    p = build(_prices(), market=pd.DataFrame(), world={})
    assert p["readings"]["world"] == [] and not any(l["lens"] == "World markets" for l in p["lines"])
