"""agent/week_forecast.py: week labels, unfinished weeks left out, forecasts logged once, actuals filled in."""
import numpy as np
import pandas as pd

from agent import week_forecast as wf


def _prices(n=1500, seed=0, end="2026-11-27"):
    days = pd.bdate_range(end=end, periods=n)
    rng = np.random.default_rng(seed)
    spx = 4000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    vix = 15 + 5 * np.abs(rng.normal(size=n))
    return pd.DataFrame({"GSPC": spx, "VIX": vix, "VIX3M": vix + 1, "TNX": 4 + rng.normal(0, 0.05, n).cumsum() * 0.01},
                        index=days)


def test_label_rule():
    assert wf.label(pd.Series([100, 100.1, 100.2, 100.1, 100.3, 100.4]))["kind"] == "flat"
    assert wf.label(pd.Series([100, 100.5, 101.0, 101.4, 101.9, 102.3]))["kind"] == "calm"
    assert wf.label(pd.Series([100, 97, 99, 96, 98, 99]))["kind"] == "jumpy"


def test_unfinished_week_left_out():
    px = _prices(end="2026-12-01")   # Tuesday: that week is not over
    df = wf.weekly(px)
    assert df.index[-1].end_time.normalize() == pd.Timestamp("2026-11-27")


def test_forecast_logged_once_and_actual_filled():
    df = wf.weekly(_prices())
    fc = {"week_start": "2026-11-30", "week_end": "2026-12-04", "probs": {"calm": 0.2, "flat": 0.1, "jumpy": 0.7},
          "call": "jumpy", "based_on_week_ending": "2026-11-27", "made_on": "2026-11-28 07:15 UTC"}
    log = wf.update({}, df, fc)
    again = dict(fc, call="calm", made_on="2026-11-29 07:15 UTC")
    log = wf.update(log, df, again)
    assert len(log["weeks"]) == 1 and log["weeks"][0]["call"] == "jumpy" and not log["weeks"][0]["late"]
    # a finished week in the log gets its actual and counts in the live score
    past = {"week_start": "2026-11-23", "week_end": "2026-11-27", "probs": {"calm": 1, "flat": 0, "jumpy": 0},
            "call": "calm", "based_on_week_ending": "2026-11-20", "made_on": "2026-11-21 07:15 UTC"}
    log = wf.update(log, df, past)
    w = [x for x in log["weeks"] if x["week_start"] == "2026-11-23"][0]
    assert w["actual"] in wf.KINDS and w["right"] == (w["actual"] == "calm")
    assert log["live_score"]["weeks"] == 1


def test_forecast_runs_on_synthetic_prices():
    df = wf.weekly(_prices(n=2000))
    fc = wf.forecast(df)
    assert fc["week_start"] == "2026-11-30" and abs(sum(fc["probs"].values()) - 1) < 0.01
