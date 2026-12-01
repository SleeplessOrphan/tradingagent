"""Next week's market type: calm, flat or jumpy (Kirsten, 30 Nov / 1 Dec 2026). Dashboard only, never trades.

Every Saturday (.github/workflows/week-forecast.yml) this downloads S&P 500 index, VIX, VIX3M and 10-year yield
closes from 2004 (free, Yahoo), retrains a small LightGBM model on every finished week since 2005, and forecasts the
coming week. Each forecast is written into scores/week_forecast.json once and never changed afterwards; when the week
is over its actual kind is filled in beside it, so the dashboard can show forecast against actual.

Week labels are the dashboard's quarter rule scaled from a ~63-day quarter to a 5-day week:
  jumpy  daily moves add up to 15%/yr or more, or a fall of 2.25% or more from a high inside the week
  flat   not jumpy, and the week ended less than 0.85% up or down
  calm   not jumpy, a steadier move bigger than that

Why this model: research/week_forecast (branch research/week-forecast, 30 Nov 2026) scored forecasters on the 152
weeks Jan 2024-Nov 2026, learning only from earlier weeks. LightGBM on prices alone was right 55% of the time
(56% with calendar inputs: no real difference), a Temporal Fusion Transformer 50%, "next week = this week" 45%.
Fed/inflation/jobs days, option expiry, earnings season, big IPOs and elections did not help, so they are left out.
Run: python -m agent.week_forecast
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import SCORE_DIR

OUT = SCORE_DIR / "week_forecast.json"
KINDS = ["calm", "flat", "jumpy"]
JUMPY_VOL, WEEK_DIP, WEEK_FLAT = 0.15, 0.0225, 0.0085
TRAIN_FROM = pd.Timestamp("2005-01-01")
SEEDS = 5
TICKERS = {"GSPC": "^GSPC", "VIX": "^VIX", "VIX3M": "^VIX3M", "TNX": "^TNX"}
OBSERVED = ["ret_w", "vol_w", "dip_w", "lab_calm", "lab_flat", "lab_jumpy", "vol_20d", "vol_60d", "vix", "vix_chg_w",
            "vix_term", "tnx_chg_w", "dist_ma50", "dist_ma200", "dd_52w", "ret_4w", "jumpy_share_8w"]
LAGGED = ["ret_w", "vol_w", "vix", "dip_w"]
TEST_SCORE = {"accuracy": 0.553, "weeks": 152, "period": "Jan 2024 to Nov 2026", "same_as_this_week": 0.454,
              "tft": 0.50, "jumpy_caught": "27 of 45", "jumpy_warnings_right": "27 of 40"}


def download() -> pd.DataFrame:
    import yfinance as yf
    cols = {}
    for name, tick in TICKERS.items():
        for _ in range(3):
            try:
                d = yf.download(tick, start="2004-01-01", progress=False, auto_adjust=False)
                c = d["Close"]
                c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
                if len(c):
                    cols[name] = c
                    break
            except Exception as exc:  # noqa: BLE001
                print("download", tick, exc)
            time.sleep(5)
    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.sort_index()


def label(path: pd.Series) -> dict:
    move = float(path.iloc[-1] / path.iloc[0] - 1)
    vol = float(path.pct_change().std() * np.sqrt(252)) if len(path) > 2 else 0.0
    dip = float((path / path.cummax() - 1).min())
    k = "jumpy" if vol >= JUMPY_VOL or dip <= -WEEK_DIP else ("flat" if abs(move) < WEEK_FLAT else "calm")
    return {"kind": k, "move": move, "vol": vol, "dip": dip}


def trading_days(week: pd.Period) -> pd.DatetimeIndex:
    from .events import holidays
    hol = pd.DatetimeIndex(holidays("2004-01-01", "2030-12-31"))
    days = pd.bdate_range(week.start_time.normalize(), week.end_time.normalize())
    return days[~days.isin(hol)]


def weekly(px: pd.DataFrame) -> pd.DataFrame:
    """One row per finished Monday-Friday week (W-FRI periods). A week still in progress is left out."""
    spx = px["GSPC"].dropna()
    days = spx.index
    wk = days.to_period("W-FRI")
    ret = spx.pct_change()
    vix = px["VIX"].reindex(days).ffill()
    vix3m = px["VIX3M"].reindex(days).ffill() if "VIX3M" in px else pd.Series(np.nan, index=days)
    tnx = px["TNX"].reindex(days).ffill() if "TNX" in px else pd.Series(np.nan, index=days)
    vol20, vol60 = ret.rolling(20).std() * np.sqrt(252), ret.rolling(60).std() * np.sqrt(252)
    ma50, ma200 = spx.rolling(50).mean(), spx.rolling(200).mean()
    hi52 = spx.rolling(252, min_periods=60).max()
    rows = []
    for w in pd.period_range(wk[0], wk[-1], freq="W-FRI"):
        inside = spx[wk == w]
        if not len(inside):
            continue
        if w == wk[-1] and inside.index[-1] < trading_days(w)[-1]:
            break   # unfinished week
        before = spx[spx.index < w.start_time]
        path = pd.concat([before.iloc[-1:], inside]) if len(before) else inside
        lab = label(path)
        last = inside.index[-1]
        vb, tb = vix[vix.index < w.start_time], tnx[tnx.index < w.start_time]
        rows.append({"week": w, "kind": lab["kind"], "ret_w": lab["move"], "vol_w": lab["vol"], "dip_w": lab["dip"],
                     "vol_20d": vol20[last], "vol_60d": vol60[last], "vix": vix[last],
                     "vix_chg_w": vix[last] / vb.iloc[-1] - 1 if len(vb) else 0.0,
                     "vix_term": vix[last] / vix3m[last] if pd.notna(vix3m[last]) else 1.0,
                     "tnx_chg_w": tnx[last] - tb.iloc[-1] if len(tb) else 0.0,
                     "dist_ma50": spx[last] / ma50[last] - 1, "dist_ma200": spx[last] / ma200[last] - 1,
                     "dd_52w": spx[last] / hi52[last] - 1})
    df = pd.DataFrame(rows).set_index("week")
    for k in KINDS:
        df[f"lab_{k}"] = (df["kind"] == k).astype(float)
    df["ret_4w"] = (1 + df["ret_w"]).rolling(4).apply(np.prod, raw=True) - 1
    df["jumpy_share_8w"] = df["lab_jumpy"].rolling(8).mean()
    df["y"] = df["kind"].map({k: i for i, k in enumerate(KINDS)})
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[OBSERVED].copy()
    for c in LAGGED:
        for lag in (1, 2, 3):
            X[f"{c}_lag{lag}"] = df[c].shift(lag)
    return X


def _fit_predict(X, y, xrow, seed):
    import lightgbm as lgb
    params = dict(learning_rate=0.02, num_leaves=7, min_child_samples=30, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=1.0, random_state=seed, verbose=-1)
    n = len(y)
    nv = max(int(n * 0.15), 30)
    m = lgb.LGBMClassifier(n_estimators=2000, **params)
    m.fit(X.iloc[:n - nv], y[:n - nv], eval_X=X.iloc[n - nv:], eval_y=y[n - nv:],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    m2 = lgb.LGBMClassifier(n_estimators=max(m.best_iteration_ or 50, 20), **params)
    m2.fit(X, y)
    return m2.predict_proba(xrow)[0]


def forecast(df: pd.DataFrame) -> dict:
    """Forecast for the week after the last finished week, trained on every finished week from 2005."""
    X = features(df)
    y = df["y"].shift(-1)
    ok = y.notna() & ((df.index + 1).end_time >= TRAIN_FROM)
    last = df.index[-1]
    p = np.mean([_fit_predict(X[ok], y[ok].astype(int).values, X.loc[[last]], s) for s in range(SEEDS)], 0)
    nxt = last + 1
    days = trading_days(nxt)
    return {"week_start": str(days[0].date()), "week_end": str(days[-1].date()),
            "probs": {k: round(float(v), 3) for k, v in zip(KINDS, p)}, "call": KINDS[int(np.argmax(p))],
            "based_on_week_ending": str(trading_days(last)[-1].date()),
            "made_on": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}


def update(log: dict, df: pd.DataFrame, fc: dict | None) -> dict:
    """Add a new forecast once (never overwrite one), and fill in actuals for weeks that have finished."""
    log = dict(log or {})
    weeks = list(log.get("weeks", []))
    if fc and not any(w["week_start"] == fc["week_start"] for w in weeks):
        fc = dict(fc)
        # made after the week had begun: kept, but flagged so it is not counted as a fair forecast
        fc["late"] = fc["made_on"][:10] > fc["week_start"]
        weeks.append(fc)
    by_week = {str(trading_days(w)[0].date()): row for w, row in df.iterrows()}
    for w in weeks:
        row = by_week.get(w["week_start"])
        if row is not None and "actual" not in w:
            w["actual"] = row["kind"]
            w["actual_move"] = round(float(row["ret_w"]), 4)
            w["actual_vol"] = round(float(row["vol_w"]), 3)
            w["actual_dip"] = round(float(row["dip_w"]), 4)
            w["right"] = w["actual"] == w["call"]
    weeks.sort(key=lambda w: w["week_start"])
    fair = [w for w in weeks if "actual" in w and not w.get("late")]
    log.update(weeks=weeks, rule={"jumpy_vol": JUMPY_VOL, "jumpy_dip": WEEK_DIP, "flat_move": WEEK_FLAT},
               test_score=TEST_SCORE, live_score={"weeks": len(fair), "right": sum(w["right"] for w in fair)})
    return log


def main() -> int:
    log = json.loads(OUT.read_text()) if OUT.exists() else {}
    df = weekly(download())
    df = df[df.index.end_time >= TRAIN_FROM - pd.Timedelta(days=60)]
    fc = forecast(df)
    log = update(log, df, fc)
    log["updated"] = fc["made_on"]
    OUT.write_text(json.dumps(log, indent=1))
    print(json.dumps(fc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
