"""Equal-weight probability blend of logreg, LightGBM and a TFT-style gated network,
with shrinkage toward 0.5 so trades need consensus across model families."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast

SHRINK = 0.85
SEED = 7


class _GRN:
    """Placeholder namespace (torch modules are built lazily inside the class)."""
    pass


def _build_tft_lite(n_features: int, hidden: int = 32, dropout: float = 0.1):
    import torch
    import torch.nn as nn

    class GatedResidual(nn.Module):
        def __init__(self, d_in, d_hidden, d_out):
            super().__init__()
            self.fc1 = nn.Linear(d_in, d_hidden)
            self.fc2 = nn.Linear(d_hidden, d_out)
            self.gate = nn.Linear(d_hidden, d_out)
            self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
            self.norm = nn.LayerNorm(d_out)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            h = torch.nn.functional.elu(self.fc1(x))
            h = self.drop(h)
            out = self.fc2(h) * torch.sigmoid(self.gate(h))
            return self.norm(out + self.skip(x))

    class TFTLite(nn.Module):
        """Variable selection + gated residual blocks (static TFT-style head)."""

        def __init__(self, n_feat, d):
            super().__init__()
            self.n_feat = n_feat
            self.embed = nn.ModuleList([nn.Linear(1, d) for _ in range(n_feat)])
            self.selector = GatedResidual(n_feat, d, n_feat)
            self.block1 = GatedResidual(d, d, d)
            self.block2 = GatedResidual(d, d, d)
            self.head = nn.Linear(d, 1)

        def forward(self, x):
            weights = torch.softmax(self.selector(x), dim=-1)  # (B, F)
            emb = torch.stack([self.embed[i](x[:, i:i + 1]) for i in range(self.n_feat)], dim=1)
            z = (weights.unsqueeze(-1) * emb).sum(dim=1)
            z = self.block1(z)
            z = self.block2(z)
            return self.head(z).squeeze(-1)

    return TFTLite(n_features, hidden)


class Challenger:
    name = "blend_shrunk_ensemble"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.seed = SEED
        self.shrink = SHRINK
        self.fitted = False
        self._reset()

    def _reset(self):
        self.median = None
        self.mean = None
        self.std = None
        self.logreg = None
        self.lgbm = None
        self.tft = None

    # ---------- preprocessing ----------
    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        arr = X[FEATURES].to_numpy(dtype=float, copy=True)
        nan_mask = ~np.isfinite(arr)
        if nan_mask.any():
            arr[nan_mask] = np.take(self.median, np.where(nan_mask)[1])
        arr = (arr - self.mean) / self.std
        return np.clip(arr, -8.0, 8.0)

    # ---------- fitting ----------
    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= pd.Timestamp(as_of)]
        if len(train) < 500 or train["y"].nunique() < 2:
            raise ValueError("not enough training data")
        train = train.sort_values(["date", "symbol"], kind="mergesort")
        y = train["y"].astype(int).to_numpy()

        self._reset()
        raw = train[FEATURES].to_numpy(dtype=float)
        raw_f = np.where(np.isfinite(raw), raw, np.nan)
        med = np.nanmedian(raw_f, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        self.median = med
        filled = np.where(np.isfinite(raw_f), raw_f, med)
        self.mean = filled.mean(axis=0)
        sd = filled.std(axis=0)
        self.std = np.where(sd > 1e-12, sd, 1.0)
        Xs = self._prep(train)

        # logistic regression
        try:
            from sklearn.linear_model import LogisticRegression

            lr = LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs")
            lr.fit(Xs, y)
            self.logreg = lr
        except Exception:
            self.logreg = None

        # LightGBM (same configuration as the reference model)
        try:
            from lightgbm import LGBMClassifier

            clf = LGBMClassifier(
                n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
                min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=5.0, random_state=self.seed, n_jobs=4, verbose=-1,
                deterministic=True, force_row_wise=True,
            )
            clf.fit(train[FEATURES], y)
            self.lgbm = clf
        except Exception:
            self.lgbm = None

        # TFT-style gated network
        try:
            self.tft = self._fit_tft(Xs, y)
        except Exception:
            self.tft = None

        if self.logreg is None and self.lgbm is None and self.tft is None:
            raise ValueError("all base models failed to fit")
        self.fitted = True
        return self

    def _fit_tft(self, Xs: np.ndarray, y: np.ndarray):
        import torch

        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        model = _build_tft_lite(Xs.shape[1])
        model.train()
        X_t = torch.tensor(Xs, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        gen = torch.Generator().manual_seed(self.seed)
        n = X_t.shape[0]
        batch = 512
        epochs = 12
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = loss_fn(model(X_t[idx]), y_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        model.eval()
        return model

    # ---------- prediction ----------
    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("model not fitted")
        n = len(rows)
        if n == 0:
            return np.zeros(0, dtype=float)
        Xs = self._prep(rows)
        preds = []

        if self.logreg is not None:
            try:
                preds.append(self.logreg.predict_proba(Xs)[:, 1].astype(float))
            except Exception:
                pass
        if self.lgbm is not None:
            try:
                preds.append(self.lgbm.predict_proba(rows[FEATURES])[:, 1].astype(float))
            except Exception:
                pass
        if self.tft is not None:
            try:
                import torch

                with torch.no_grad():
                    logits = self.tft(torch.tensor(Xs, dtype=torch.float32))
                    preds.append(torch.sigmoid(logits).numpy().astype(float).reshape(-1))
            except Exception:
                pass

        if not preds:
            return np.full(n, 0.5)
        P = np.vstack(preds)
        P = np.where(np.isfinite(P), P, np.nan)
        cnt = np.sum(np.isfinite(P), axis=0)
        s = np.nansum(P, axis=0)
        p_avg = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.5)
        p_final = 0.5 + self.shrink * (p_avg - 0.5)
        return np.clip(p_final, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
