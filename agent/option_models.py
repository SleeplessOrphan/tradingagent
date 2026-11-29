"""Research forecasters that use what the REAL option market says (agent/option_surface.py). Not promoted:
they are only scored by agent/option_research.py. All build on v9 (c258): same LightGBM forecast, same
stand-aside filter, same trades, unless the option data gives a reason to differ.

  RealCostFilter   v9, but skip a signal when a small model, trained only on real option results already
                   known that day, expects v9's option (the 2% out-of-the-money call or put) to lose money
                   after its real cost. Targeted: it can only act on the days v9 trades.
  RealCostStrike   v9, but for each signal pick the strike (5% in the money, at the money, or v9's 2% out)
                   with the best expected real result. Never skips a trade.
  RealCostBoth     both: pick the best strike, skip if even the best is expected to lose.
  OptionAware      v9's LightGBM forecaster with option-market inputs added (VIX level, VIX term structure,
                   realised vs implied vol, and from 2024 each stock's own implied vol, skew and put/call volume).

Leak checks (tests/test_option_models.py): the outcome model learns only from rows whose exit_date is on or
before the training day; option inputs on a day come from that day's close; days with no option data
(before 2024, or recent weeks the free plan refuses) fall back to plain v9.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from .model import FEATURES, Forecast
from .models.challengers import DIR, load_file
from .option_surface import CHOICES, SURFACE_COLS, load_outcomes, load_surface

V9_KEY = "c258_scale_risk_per_trade_to_2"
V9 = load_file(DIR / f"{V9_KEY}.py", V9_KEY)
MARKET_OPT = ["mk_vix", "mk_vix_term", "mk_vix_chg5", "mk_rv_iv"]
OUTCOME_X = SURFACE_COLS + ["ret_5", "ret_20", "gap_sma50", "vol_20", "rsi_14"] + MARKET_OPT
# strike_offset_pct for each choice (+ = out of the money). In-the-money options cost more than 5% of the share
# price, so the cap on premium is raised for them; the money at risk per trade (2.3%) is unchanged.
OFFSET = {"call_itm5": -0.05, "call_atm": 0.0, "call_otm2": 0.02, "put_atm": 0.0, "put_otm2": 0.02}
DEFAULT = {"call": "call_otm2", "put": "put_otm2"}
MIN_ROWS = 300            # outcome rows needed before the outcome model is used (about 3 months)


class _Base(V9):
    surface: pd.DataFrame | None = None       # class-level cache: loaded once per process
    outcomes: pd.DataFrame | None = None

    @classmethod
    def _load(cls):
        if _Base.surface is None:
            s = load_surface()
            _Base.surface = s.set_index(["symbol", "date"])[SURFACE_COLS] if len(s) else pd.DataFrame(columns=SURFACE_COLS)
            _Base.outcomes = load_outcomes()

    def _with_surface(self, rows: pd.DataFrame) -> pd.DataFrame:
        self._load()
        key = pd.MultiIndex.from_arrays([rows["symbol"].values, pd.to_datetime(rows["date"]).values])
        add = _Base.surface.reindex(key)
        out = rows.copy()
        for c in SURFACE_COLS:
            out[c] = add[c].values
        for c in MARKET_OPT:
            if c not in out:
                out[c] = np.nan
        return out


class RealCostBoth(_Base):
    name = "v9_realcost_both"
    version = "v1"
    SKIP, CHOOSE = True, True
    counts: dict = {}          # signals skipped / strike chosen, for the report (reset per run)

    def fit(self, data: pd.DataFrame, as_of=None):
        super().fit(data, as_of)
        self._load()
        self.reg = {}
        o = _Base.outcomes
        if o is None or not len(o) or as_of is None:
            return self
        o = o[o["exit_date"] <= pd.Timestamp(as_of)]          # only results already known today
        if len(o) < MIN_ROWS:
            return self
        feats = self._with_surface(data[["date", "symbol"] + [c for c in OUTCOME_X if c in data and c not in SURFACE_COLS]]
                                   .drop_duplicates(["date", "symbol"]))
        feats["date"] = pd.to_datetime(feats["date"])
        m = o.merge(feats, on=["symbol", "date"], how="inner")
        for choice, g in m.groupby("choice"):
            g = g.dropna(subset=["iv30"])
            if len(g) < MIN_ROWS // 2:
                continue
            r = LGBMRegressor(n_estimators=80, learning_rate=0.05, max_depth=3, num_leaves=7, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=7, n_jobs=1,
                              verbose=-1)
            r.fit(g[OUTCOME_X], g["ret"].clip(-1, 3))
            self.reg[choice] = r
        return self

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        out = [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
        if not getattr(self, "reg", None):
            return out
        x = self._with_surface(rows)
        for i, fc in enumerate(out):
            if 0.42 < fc.p_up < 0.58 or not np.isfinite(x["iv30"].iloc[i]):
                continue                                         # no signal, or no option data today: plain v9
            kind = "call" if fc.p_up >= 0.58 else "put"
            options = [c for c, (k, _) in CHOICES.items() if k == kind and c in self.reg]
            if not options:
                continue
            row = x.iloc[[i]][OUTCOME_X]
            pred = {c: float(self.reg[c].predict(row)[0]) for c in options}
            best = max(pred, key=pred.get) if self.CHOOSE else DEFAULT[kind]
            if best not in pred:
                continue
            c = type(self).counts
            if self.SKIP and pred[best] < 0:
                fc.p_up = 0.5                                    # expected to lose after its real cost: skip
                c["signals skipped"] = c.get("signals skipped", 0) + 1
                continue
            c[f"signals traded as {best}"] = c.get(f"signals traded as {best}", 0) + 1
            if self.CHOOSE and best != DEFAULT[kind]:
                fc.overrides = {"strike_offset_pct": OFFSET[best], "max_premium_pct": 0.15}
        return out


class RealCostFilter(RealCostBoth):
    name = "v9_realcost_filter"
    SKIP, CHOOSE = True, False


class RealCostStrike(RealCostBoth):
    name = "v9_realcost_strike"
    SKIP, CHOOSE = False, True


class OptionAware(_Base):
    """v9 with option-market inputs in the forecaster itself."""
    name = "v9_option_aware"
    version = "v1"
    X = FEATURES + MARKET_OPT + ["iv_rv", "iv_rank", "iv_chg5", "skew", "pc_volume"]

    def fit(self, data: pd.DataFrame, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        train = self._with_surface(train)
        self.clf = LGBMClassifier(n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
                                  min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=7, n_jobs=1, verbose=-1)
        self.clf.fit(train[self.X], train["y"].astype(int))
        self.fitted = True
        self._build_vol(data)
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        x = self._with_surface(rows)
        p = self.clf.predict_proba(x[self.X])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
        return p


VERSIONS = {"realcost_filter": RealCostFilter, "realcost_strike": RealCostStrike,
            "realcost_both": RealCostBoth, "option_aware": OptionAware}
for _k, _c in VERSIONS.items():
    _c.key = _k
