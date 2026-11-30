"""A compact Temporal Fusion Transformer (Lim et al. 2019) for one-step-ahead classification.

Keeps the parts that make a TFT a TFT: per-input variable selection networks (separately for the past and for the
known-future step), gated residual networks, an LSTM encoder-decoder, and interpretable multi-head attention over
the past weeks. No static inputs (there is only one series, the S&P 500).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class GLU(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        a, b = self.fc(x).chunk(2, -1)
        return a * torch.sigmoid(b)


class GRN(nn.Module):
    def __init__(self, d_in, d_hid, d_out, dropout, d_ctx=None):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ctx = nn.Linear(d_ctx, d_hid, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.drop = nn.Dropout(dropout)
        self.glu = GLU(d_hid, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, c=None):
        h = self.fc1(x)
        if self.ctx is not None and c is not None:
            h = h + self.ctx(c)
        h = self.fc2(nn.functional.elu(h))
        return self.norm(self.skip(x) + self.glu(self.drop(h)))


class VSN(nn.Module):
    """Variable selection: embeds each input on its own, then learns a softmax weight per input."""

    def __init__(self, n_vars, d, dropout):
        super().__init__()
        self.emb = nn.ModuleList([nn.Linear(1, d) for _ in range(n_vars)])
        self.var_grn = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(n_vars)])
        self.weight_grn = GRN(n_vars * d, d, n_vars, dropout)

    def forward(self, x):   # x: (B, T, n_vars)
        e = [emb(x[..., i:i + 1]) for i, emb in enumerate(self.emb)]
        w = torch.softmax(self.weight_grn(torch.cat(e, -1)), -1)          # (B, T, n_vars)
        h = torch.stack([g(ei) for g, ei in zip(self.var_grn, e)], -2)    # (B, T, n_vars, d)
        return (w.unsqueeze(-1) * h).sum(-2), w


class InterpretableMHA(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(heads)])
        self.k = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(heads)])
        self.v = nn.Linear(d, self.dk)   # shared value across heads (what makes the weights readable)
        self.out = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, mask):
        vv = self.v(v)
        heads, attn = [], []
        for i in range(self.h):
            s = self.q[i](q) @ self.k[i](k).transpose(-1, -2) / np.sqrt(self.dk)
            s = s.masked_fill(mask, -1e9)
            a = self.drop(torch.softmax(s, -1))
            heads.append(a @ vv)
            attn.append(a)
        return self.out(torch.stack(heads).mean(0)), torch.stack(attn).mean(0)


class TFT(nn.Module):
    def __init__(self, n_past, n_future, n_classes=3, d=16, heads=2, dropout=0.2):
        super().__init__()
        self.vsn_past = VSN(n_past, d, dropout)
        self.vsn_fut = VSN(n_future, d, dropout)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.gate1 = GLU(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.enrich = GRN(d, d, d, dropout)
        self.attn = InterpretableMHA(d, heads, dropout)
        self.gate2 = GLU(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = GRN(d, d, d, dropout)
        self.gate3 = GLU(d, d)
        self.norm3 = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, past, fut):   # past (B, T, n_past), fut (B, H, n_future)
        xp, wp = self.vsn_past(past)
        xf, wf = self.vsn_fut(fut)
        hp, state = self.enc(xp)
        hf, _ = self.dec(xf, state)
        x = torch.cat([xp, xf], 1)
        h = self.norm1(x + self.gate1(torch.cat([hp, hf], 1)))
        e = self.enrich(h)
        T, H = past.shape[1], fut.shape[1]
        L = T + H
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)[T:]      # decoder steps see the past and themselves
        a, attn = self.attn(e[:, T:], e, e, mask)
        z = self.norm2(e[:, T:] + self.gate2(a))
        z = self.ff(z)
        z = self.norm3(h[:, T:] + self.gate3(z))
        return self.head(z[:, -1]), {"past_w": wp, "fut_w": wf, "attn": attn}


def fit_predict(Xp_tr, Xf_tr, y_tr, Xp_te, Xf_te, seed=0, epochs=200, patience=20, lr=2e-3, d=16, val_frac=0.15,
                weight_decay=1e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(y_tr)
    nv = max(int(n * val_frac), 30)
    tr, va = slice(0, n - nv), slice(n - nv, n)
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    P, F, Y = t(Xp_tr), t(Xf_tr), torch.tensor(y_tr, dtype=torch.long)
    m = TFT(P.shape[-1], F.shape[-1], d=d)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=weight_decay)
    lossf = nn.CrossEntropyLoss()
    best, best_state, bad = 1e9, None, 0
    idx = np.arange(n - nv)
    for ep in range(epochs):
        m.train()
        np.random.shuffle(idx)
        for b in range(0, len(idx), 64):
            j = idx[b:b + 64]
            opt.zero_grad()
            out, _ = m(P[j], F[j])
            loss = lossf(out, Y[j])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = lossf(m(P[va], F[va])[0], Y[va]).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        out, info = m(t(Xp_te), t(Xf_te))
        prob = torch.softmax(out, -1).numpy()
    imp_p = info["past_w"].mean((0, 1)).numpy()
    imp_f = info["fut_w"].mean((0, 1)).numpy()
    return prob, imp_p, imp_f
