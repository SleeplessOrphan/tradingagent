import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    # Champion execution settings, with a slightly higher bullish bar (strong filtering).
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'up_threshold': 0.6}
    name = "pk_vol_strong"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.75         # champion stand-aside filter: 75th percentile
    MIN_HIST = 50        # minimum history needed before the filter can fire
    PK_ALL = ["pk_5", "pk_10", "pk_20", "pk_sq_ratio"]   # Parkinson vols and 5d/20d ratio (all computed)
    PK_COLS = ["pk_10", "pk_sq_ratio"]                    # spec pair fed to the model
    SQUEEZE_CAP = 1.2                                      # stand aside once short-term vol clearly expands

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.pk_table = None

    def _pk_table(self, data):
        # Parkinson vol over N days ending at each row's date: sqrt(mean(ln(H/L)^2) / (4 ln2)).
        # Rolling windows end at the current row, so every value uses only past and current bars.
        g = data[["date", "symbol", "high", "low"]].copy()
        g["date"] = pd.to_datetime(g["date"])
        g = g.sort_values(["symbol", "date"])
        hi = g["high"].astype(float)
        lo = g["low"].astype(float)
        hl = (np.log(hi / lo)) ** 2
        g["hl"] = hl.replace([np.inf, -np.inf], np.nan)
        grp = g.groupby("symbol")["hl"]
        norm = 4.0 * np.log(2.0)
        for n in (5, 10, 20):
            m = grp.transform(lambda s, n=n: s.rolling(n, min_periods=n).mean())
            g[f"pk_{n}"] = np.sqrt(m / norm)
        ratio = g["pk_5"] / g["pk_20"]
        g["pk_sq_ratio"] = ratio.replace([np.inf, -np.inf], np.nan)
        g = g.set_index(["symbol", "date"])
        return g[self.PK_ALL]

    def _pk_lookup(self, rows):
        n = len(rows)
        if self.pk_table is None:
            return pd.DataFrame(np.nan, index=range(n), columns=self.PK_ALL)
        keys = pd.MultiIndex.from_arrays(
            [rows["symbol"].astype(str).values, pd.to_datetime(rows["date"]).values]
        )
        out = self.pk_table.reindex(keys)
        return out.reset_index(drop=True)

    def _matrix(self, rows, pk):
        X = rows[FEATURES].astype(float).reset_index(drop=True)
        P = pk[self.PK_COLS].astype(float).reset_index(drop=True)
        return pd.concat([X, P], axis=1)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.pk_table = self._pk_table(data)
        pk_train = self._pk_lookup(train)
        X = self._matrix(train, pk_train)
        self.clf.fit(X, train["y"].astype(int).values)
        self.fitted = True
        self._build_vol(data)
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        # Realized vol at date d uses only ret_1 up to d (causal rolling std).
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values)

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v = hist
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return False
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        thr = float(np.quantile(window, self.PCT_Q))
        return bool(cur > thr)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        pk = self._pk_lookup(rows)
        X = self._matrix(rows, pk)
        p = self.clf.predict_proba(X)[:, 1].astype(float).copy()
        sq = pk["pk_sq_ratio"].to_numpy(dtype=float)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif self.SQUEEZE_CAP is not None and np.isfinite(sq[i]) and sq[i] > self.SQUEEZE_CAP:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
