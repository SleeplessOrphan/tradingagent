import numpy as np
import pandas as pd

from research import world_markets as wm


def _px(seed=3, n=700):
    rng = np.random.default_rng(seed)
    us_days = pd.bdate_range("2023-01-02", periods=n)
    spy_c = 400 * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
    out = {}
    for s, k in (("SPY", 1.0), ("QQQ", 1.2)):
        c = 100 * spy_c / spy_c[0] * k
        o = c * (1 + rng.normal(0, 0.002, n))
        out[s] = pd.DataFrame({"open": o, "close": c}, index=us_days)
    # Asia copies the previous US day plus noise (so the "surprise" should carry nothing)
    us_ret = pd.Series(spy_c, index=us_days).pct_change().shift(1).fillna(0).values
    for s in wm.ASIA:
        c = 100 * np.cumprod(1 + 0.5 * us_ret + rng.normal(0, 0.008, n))
        out[s] = pd.DataFrame({"open": c, "close": c}, index=us_days)
    for s in wm.EUROPE:
        c = 100 * np.cumprod(1 + rng.normal(0, 0.008, n))
        out[s] = pd.DataFrame({"open": c * (1 + rng.normal(0, 0.003, n)), "close": c}, index=us_days)
    return out


def test_table_uses_only_known_information_and_finds_asia_follows_us():
    t = wm.build_table(_px())
    later = t[t.index >= wm.FIRST_DAY]
    assert later["asia_beta"].notna().all() and 0.3 < later["asia_beta"].median() < 0.7
    # the outcome columns are from day t onwards, the signal ends before the US open
    assert later["SPY_oc"].notna().sum() > 300 and later["SPY_5d"].iloc[-4:].isna().all()
    tests = wm.signal_tests(t)
    assert set(tests) >= {"asia", "asia_surprise", "europe_gap"}
    assert abs(tests["asia_surprise"]["SPY_oc"]["t"]) < 3
    assert [b["bucket"] for b in tests["asia"]["buckets_SPY_oc"]][0] == "big fall (1.5%+)"


def test_markdown_and_verdict_without_v14_or_costs():
    t = wm.build_table(_px())
    tests = wm.signal_tests(t)
    res = {"run_at": "now", "tests": tests, "v14": {}, "option_costs": [{"symbol": "EWJ", "what": "Japan", "error": "x"}]}
    res["verdict"] = wm.verdict(tests, {}, res["option_costs"])
    md = wm.markdown(res)
    assert "World markets before the US opens" in md and "| EWJ | Japan |" in md
    assert any("t of 2 or more" in x for x in res["verdict"])


def test_robustness_columns_present():
    tests = wm.signal_tests(wm.build_table(_px()))
    assert "us_gap_itself" in tests and tests["asia"]["beyond_us_gap"]["n"] > 300
    assert tests["asia"]["without_apr_2025"]["n"] < tests["asia"]["SPY_oc"]["n"]
    res = {"run_at": "now", "tests": tests, "v14": {}, "option_costs": []}
    res["verdict"] = wm.verdict(tests, {}, [])
    assert "## Robustness" in wm.markdown(res)
