import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "mom_vol_c05"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 30,
        "min_dte": 22,
        "max_dte": 38,
        "hold_days": 6,
        "profit_take_pct": 0.55,
        "stop_loss_pct": 0.45,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LogisticRegression(C=0.5, max_iter=1000)
        self._tab = None
        self._mu = None
        self._sd = None
        self.fitted = False

    @staticmethod
    def _feature_table(data):
        # Causal features: every value at (date, symbol) uses only that symbol's past closes.
        d = pd.DataFrame({
            "date": data["date"].to_numpy(),
            "symbol": data["symbol"].to_numpy(),
            "close": np.array(data["close"].to_numpy(dtype=float), copy=True),
        })
        d = d.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
        d["lc"] = np.log(np.clip(d["close"].to_numpy(dtype=float), 1e-9, None))
        d["r1"] = d.groupby("symbol", sort=False)["lc"].diff()
        d["ret5"] = d.groupby("symbol", sort=False)["lc"].diff(5)
        d["ret20"] = d.groupby("symbol", sort=False)["lc"].diff(20)
        d["vol20"] = d.groupby("symbol", sort=False)["r1"].transform(
            lambda x: x.rolling(20, min_periods=15).std())
        d["vol60"] = d.groupby("symbol", sort=False)["r1"].transform(
            lambda x: x.rolling(60, min_periods=45).std())
        d["volpct"] = d.groupby("symbol", sort=False)["vol20"].transform(
            lambda x: x.rolling(252, min_periods=60).rank(pct=True))

        v20 = np.clip(d["vol20"].to_numpy(dtype=float), 1e-4, None)
        v60 = np.clip(d["vol60"].to_numpy(dtype=float), 1e-4, None)
        f1 = d["volpct"].to_numpy(dtype=float)
        f2 = d["ret5"].to_numpy(dtype=float) / v20
        f3 = d["ret20"].to_numpy(dtype=float) / v60
        out = pd.DataFrame(
            {"f1": f1, "f2": f2, "f3": f3},
            index=pd.MultiIndex.from_arrays([d["date"].to_numpy(), d["symbol"].to_numpy()]),
        )
        out = out.replace([np.inf, -np.inf], np.nan)
        out = out[~out.index.duplicated(keep="first")]
        return out

    def _lookup(self, date_vals, sym_vals):
        idx = pd.MultiIndex.from_arrays([np.asarray(date_vals), np.asarray(sym_vals)])
        X = self._tab.reindex(idx).to_numpy(dtype=float, copy=True)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X

    def _scale(self, X):
        Z = (X - self._mu) / self._sd
        return np.clip(Z, -5.0, 5.0)

    def fit(self, data, as_of=None):
        self._tab = self._feature_table(data)
        mask = data["y"].notna().to_numpy()
        if as_of is not None:
            mask = mask & (data["label_date"] <= as_of).to_numpy()
        train = data.loc[mask]
        y = np.array(train["y"].to_numpy(dtype=float), copy=True).astype(int)
        X = self._lookup(train["date"].to_numpy(), train["symbol"].to_numpy())
        if len(y) < 500 or len(np.unique(y)) < 2:
            self.fitted = False
            return self
        self._mu = X.mean(axis=0)
        self._sd = X.std(axis=0) + 1e-9
        self.clf.fit(self._scale(X), y)
        self.fitted = True
        return self

    def predict_proba(self, rows):
        n = len(rows)
        if not self.fitted or self._tab is None:
            return np.full(n, 0.5)
        X = self._lookup(rows["date"].to_numpy(), rows["symbol"].to_numpy())
        p = self.clf.predict_proba(self._scale(X))[:, 1]
        return np.clip(np.array(p, dtype=float, copy=True), 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in
                zip(rows["symbol"].to_numpy(), rows["date"].to_numpy(), p)]
