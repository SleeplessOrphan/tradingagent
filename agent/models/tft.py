"""Temporal Fusion Transformer (compact, CPU-friendly) for P(up in `horizon` days).

Follows the TFT design (Lim et al., 2019) scaled down for daily data:
  - static covariate: the ticker, embedded and turned into context vectors
  - variable selection network over the daily signals at each time step
  - LSTM encoder initialised from the static context, with gated skip connections
  - static enrichment, then interpretable multi-head attention (shared values, causal)
  - gated residual network and a single logit output (classification, not quantiles)

It looks at the last `lookback` days of signals for each ticker. Training is pooled over the
whole training universe (more tickers = more data, which TFT needs), standardised with
training-set statistics only, with early stopping on the most recent 10% of training dates.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..model import FEATURES, Forecast


# ----------------------------------------------------------------------------- building blocks
class GRN(nn.Module):
    """Gated residual network."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, d_ctx: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.ctx = nn.Linear(d_ctx, d_hidden, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Linear(d_out, 2 * d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, c=None):
        h = self.fc1(x)
        if self.ctx is not None and c is not None:
            h = h + self.ctx(c)
        h = self.drop(self.fc2(nn.functional.elu(h)))
        h = nn.functional.glu(self.gate(h), dim=-1)
        return self.norm(self.skip(x) + h)


class GateAddNorm(nn.Module):
    def __init__(self, d: int, dropout: float = 0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Linear(d, 2 * d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, residual):
        return self.norm(residual + nn.functional.glu(self.gate(self.drop(x)), dim=-1))


class VariableSelection(nn.Module):
    def __init__(self, n_vars: int, d: int, dropout: float = 0.1):
        super().__init__()
        self.n_vars = n_vars
        self.embed_w = nn.Parameter(torch.randn(n_vars, d) * 0.1)
        self.embed_b = nn.Parameter(torch.zeros(n_vars, d))
        self.select = GRN(n_vars * d, d, n_vars, d_ctx=d, dropout=dropout)
        self.per_var = nn.ModuleList(GRN(d, d, d, dropout=dropout) for _ in range(n_vars))

    def forward(self, x, c):
        # x: (B, T, V)  c: (B, d)
        e = x.unsqueeze(-1) * self.embed_w + self.embed_b                      # (B, T, V, d)
        B, T, V, d = e.shape
        w = torch.softmax(self.select(e.reshape(B, T, V * d), c.unsqueeze(1).expand(B, T, -1)), dim=-1)
        h = torch.stack([g(e[..., i, :]) for i, g in enumerate(self.per_var)], dim=-2)
        return (w.unsqueeze(-1) * h).sum(-2), w                               # (B, T, d), (B, T, V)


class InterpretableAttention(nn.Module):
    """Multi-head attention with values shared across heads; only the last step queries."""

    def __init__(self, d: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, self.dk * heads)
        self.k = nn.Linear(d, self.dk * heads)
        self.v = nn.Linear(d, self.dk)
        self.out = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x[:, -1:]).view(B, 1, self.h, self.dk).transpose(1, 2)    # (B, h, 1, dk)
        k = self.k(x).view(B, T, self.h, self.dk).transpose(1, 2)            # (B, h, T, dk)
        v = self.v(x)                                                        # (B, T, dk)
        a = torch.softmax(q @ k.transpose(-1, -2) / self.dk ** 0.5, dim=-1)  # (B, h, 1, T)
        a = self.drop(a).mean(1)                                             # (B, 1, T)
        return self.out(a @ v).squeeze(1), a.squeeze(1)                      # (B, d), (B, T)


class TFTNet(nn.Module):
    def __init__(self, n_vars: int, n_static: int, d: int = 32, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.static_embed = nn.Embedding(n_static, d)
        self.c_sel, self.c_enrich = GRN(d, d, d, dropout=dropout), GRN(d, d, d, dropout=dropout)
        self.c_h, self.c_c = GRN(d, d, d, dropout=dropout), GRN(d, d, d, dropout=dropout)
        self.vsn = VariableSelection(n_vars, d, dropout)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.lstm_gate = GateAddNorm(d, dropout)
        self.enrich = GRN(d, d, d, d_ctx=d, dropout=dropout)
        self.attn = InterpretableAttention(d, heads, dropout)
        self.attn_gate = GateAddNorm(d, dropout)
        self.ff = GRN(d, d, d, dropout=dropout)
        self.final_gate = GateAddNorm(d, dropout)
        self.head = nn.Linear(d, 1)

    def forward(self, x, sid):
        s = self.static_embed(sid)
        v, _ = self.vsn(x, self.c_sel(s))
        h0, c0 = self.c_h(s).unsqueeze(0), self.c_c(s).unsqueeze(0)
        lstm_out, _ = self.lstm(v, (h0.contiguous(), c0.contiguous()))
        temporal = self.lstm_gate(lstm_out, v)
        enriched = self.enrich(temporal, self.c_enrich(s).unsqueeze(1).expand_as(temporal))
        att, _ = self.attn(enriched)
        z = self.attn_gate(att, enriched[:, -1])
        z = self.final_gate(self.ff(z), temporal[:, -1])
        return self.head(z).squeeze(-1)


# ----------------------------------------------------------------------------- model wrapper
class TFTModel:
    key = "tft"
    name = "tft"
    version = "v1"
    retrain_every = 63  # quarterly in the backtest; heavier to train than the others

    def __init__(self, lookback: int = 30, d: int = 32, heads: int = 4, dropout: float = 0.15,
                 epochs: int = 15, patience: int = 3, batch_size: int = 512, lr: float = 1e-3,
                 max_train_seconds: float = 240.0, seed: int = 7, extra_features=None):
        from ..events import EVENT_FEATURES

        # price features + known-future calendar inputs (days to Fed / CPI / jobs / expiry / holidays / earnings)
        self.features = list(FEATURES) + list(EVENT_FEATURES if extra_features is None else extra_features)
        self.lookback, self.d, self.heads, self.dropout = lookback, d, heads, dropout
        self.epochs, self.patience, self.batch_size, self.lr = epochs, patience, batch_size, lr
        self.max_train_seconds, self.seed = max_train_seconds, seed
        self.net: TFTNet | None = None
        self.symbols: dict[str, int] = {}
        self.mean = self.std = None
        self.trained_as_of: str | None = None
        self.fitted = False
        self._series: dict[str, tuple[np.ndarray, dict]] = {}

    # ---- windows
    def _index_series(self, data: pd.DataFrame) -> None:
        """Per-ticker feature arrays sorted by date, plus date -> row position."""
        self._series = {}
        for sym, g in data.sort_values("date").groupby("symbol"):
            arr = ((g[self.features].values - self.mean) / self.std).clip(-5, 5).astype(np.float32)
            self._series[sym] = (arr, {d: i for i, d in enumerate(g["date"])})

    def _windows(self, rows: pd.DataFrame):
        X, S, ok = [], [], []
        L = self.lookback
        for sym, d in zip(rows["symbol"], rows["date"]):
            arr, pos = self._series.get(sym, (None, {}))
            i = pos.get(d)
            if arr is None or i is None or i < L - 1:
                ok.append(False)
                X.append(np.zeros((L, len(self.features)), np.float32))
            else:
                ok.append(True)
                X.append(arr[i - L + 1: i + 1])
            S.append(self.symbols.get(sym, 0))
        return np.stack(X), np.array(S, dtype=np.int64), np.array(ok)

    # ---- training
    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "TFTModel":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 1000:
            raise ValueError("not enough training data for TFT")
        self.mean = train[self.features].values.mean(0)
        self.std = train[self.features].values.std(0) + 1e-8
        self.symbols = {s: i + 1 for i, s in enumerate(sorted(data["symbol"].unique()))}  # 0 = unknown
        self._index_series(data)  # features only use past data, so windows never leak
        X, S, ok = self._windows(train)
        y = train["y"].values.astype(np.float32)
        dates = train["date"].values
        X, S, y, dates = X[ok], S[ok], y[ok], dates[ok]
        cut = np.quantile(dates.astype("int64"), 0.9)
        tr, va = dates.astype("int64") < cut, dates.astype("int64") >= cut

        self.net = TFTNet(len(self.features), len(self.symbols) + 1, self.d, self.heads, self.dropout)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        Xt, St, yt = map(torch.from_numpy, (X[tr], S[tr], y[tr]))
        Xv, Sv, yv = map(torch.from_numpy, (X[va], S[va], y[va]))
        best, best_state, bad, start = np.inf, None, 0, time.time()
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(yt))
            for b in range(0, len(perm), self.batch_size):
                idx = perm[b: b + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx], St[idx]), yt[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = float(loss_fn(self.net(Xv, Sv), yv)) if len(yv) else float(loss)
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
            if bad >= self.patience or time.time() - start > self.max_train_seconds:
                break
        if best_state:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self.trained_as_of = str(pd.Timestamp(as_of or data["date"].max()).date())
        self.fitted = True
        return self

    # ---- inference
    def attach(self, data: pd.DataFrame) -> "TFTModel":
        """Point a loaded model at fresh data (needed before predicting new dates)."""
        self._index_series(data)
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if any(s not in self._series for s in rows["symbol"]) or any(
            d not in self._series.get(s, (None, {}))[1] for s, d in zip(rows["symbol"], rows["date"])
        ):
            raise ValueError("rows not in the data the model was attached to; call attach(data)")
        X, S, ok = self._windows(rows)
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.from_numpy(X), torch.from_numpy(S))).numpy()
        p[~ok] = 0.5  # not enough history: no opinion
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]

    # ---- persistence (used by the daily run so TFT isn't retrained every day)
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path)
        meta = {"lookback": self.lookback, "d": self.d, "heads": self.heads, "dropout": self.dropout,
                "symbols": self.symbols, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "trained_as_of": self.trained_as_of, "features": self.features}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> "TFTModel":
        meta = json.loads(path.with_suffix(".json").read_text())
        m = cls(lookback=meta["lookback"], d=meta["d"], heads=meta["heads"], dropout=meta["dropout"])
        if meta["features"] != m.features:
            raise ValueError("saved TFT was trained on different features")
        m.symbols, m.trained_as_of = meta["symbols"], meta["trained_as_of"]
        m.mean, m.std = np.array(meta["mean"]), np.array(meta["std"])
        m.net = TFTNet(len(m.features), len(m.symbols) + 1, m.d, m.heads, m.dropout)
        m.net.load_state_dict(torch.load(path, weights_only=True))
        m.net.eval()
        m.fitted = True
        return m
