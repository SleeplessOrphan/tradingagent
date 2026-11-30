"""Next-week market type (calm / flat / jumpy): TFT vs LightGBM vs simple baselines.

Learns from S&P history from 2005 (Kirsten's choice, 30 Nov 2026: index prices only, no option prices) and is
judged ONLY on weeks from January 2024 on. Walk-forward: models are retrained at the start of each test year using
only weeks before it, so nothing peeks ahead.
Run: python -m research.week_forecast.run   (needs research/week_forecast/data from fetch.py)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss

from research.week_forecast import tft
from research.week_forecast.features import IPO_COLS, KINDS, KNOWN, OBSERVED, build

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "results"
TRAIN_FROM = pd.Timestamp("2005-01-01")
TEST_YEARS = [2024, 2025, 2026]
ENC = 26          # TFT looks back 26 weeks
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
LAGGED = ["ret_w", "vol_w", "vix", "dip_w"]


def complete(df):
    """Drop the week still in progress (its label would be based on part of a week)."""
    last = df["last_day"].dropna().max()
    wk = last.to_period("W-FRI")
    from agent.events import holidays
    hol = pd.DatetimeIndex(holidays("2004-01-01", "2030-12-31"))
    days = pd.bdate_range(wk.start_time, wk.end_time.normalize())
    days = days[~days.isin(hol)]
    if last < days[-1]:
        df.loc[wk, ["kind", "y"]] = np.nan
        for c in OBSERVED:
            df.loc[wk, c] = np.nan
    return df


def tabular(df, known_cols):
    """Row t: what is known at the end of week t, plus the calendar of week t+1; target = kind of week t+1."""
    X = df[OBSERVED].copy()
    for c in LAGGED:
        for l in (1, 2, 3):
            X[f"{c}_lag{l}"] = df[c].shift(l)
    for c in known_cols:
        X[f"next_{c}"] = df[c].shift(-1)
    y = df["y"].shift(-1)
    return X, y


def sequences(df, known_cols, scaler):
    obs = ((df[OBSERVED] - scaler[0][OBSERVED]) / scaler[1][OBSERVED]).fillna(0).values
    kn = ((df[known_cols] - scaler[0][known_cols]) / scaler[1][known_cols]).fillna(0).values if known_cols else None
    past = np.concatenate([obs, kn], 1) if known_cols else obs
    fut = kn if known_cols else np.zeros((len(df), 1))
    P, F, idx = [], [], []
    for i in range(ENC - 1, len(df) - 1):
        P.append(past[i - ENC + 1:i + 1])
        F.append(fut[i + 1:i + 2])
        idx.append(i)
    return np.array(P), np.array(F), np.array(idx)


def markov_probs(y_tr_prev, y_tr_next, prev):
    M = np.ones((3, 3))
    for a, b in zip(y_tr_prev, y_tr_next):
        M[int(a), int(b)] += 1
    M /= M.sum(1, keepdims=True)
    return M[prev.astype(int)]


def lgbm(Xtr, ytr, Xte, seed=0):
    import lightgbm as lgb
    n = len(ytr)
    nv = max(int(n * 0.15), 30)
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=7, min_child_samples=30, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=seed, verbose=-1)
    m.fit(Xtr.iloc[:n - nv], ytr[:n - nv], eval_set=[(Xtr.iloc[n - nv:], ytr[n - nv:])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    best = max(m.best_iteration_ or 50, 20)
    m2 = lgb.LGBMClassifier(n_estimators=best, learning_rate=0.02, num_leaves=7, min_child_samples=30, subsample=0.8,
                            subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=seed, verbose=-1)
    m2.fit(Xtr, ytr)
    return m2.predict_proba(Xte), dict(zip(Xtr.columns, m2.booster_.feature_importance("gain")))


def logreg(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    m = LogisticRegression(C=0.1, max_iter=2000)
    m.fit(((Xtr - mu) / sd).fillna(0), ytr)
    return m.predict_proba(((Xte - mu) / sd).fillna(0))


def metrics(y, p):
    pred = p.argmax(1)
    out = {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
           "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1), labels=[0, 1, 2]))}
    j = 2
    tp = int(((pred == j) & (y == j)).sum())
    out["jumpy_caught"] = f"{tp} of {int((y == j).sum())}"
    out["jumpy_alarms_right"] = f"{tp} of {int((pred == j).sum())}"
    out["confusion"] = pd.crosstab(pd.Series(y, name="actual").map(dict(enumerate(KINDS))),
                                   pd.Series(pred, name="forecast").map(dict(enumerate(KINDS)))).to_dict()
    return out


def boot_diff(y, pa, pb, n=2000, block=4, seed=1):
    """Block bootstrap (4-week blocks) of accuracy and log-loss differences, model a minus model b."""
    rng = np.random.default_rng(seed)
    T = len(y)
    ca = (pa.argmax(1) == y).astype(float)
    cb = (pb.argmax(1) == y).astype(float)
    la = -np.log(np.clip(pa[np.arange(T), y], 1e-6, 1))
    lb = -np.log(np.clip(pb[np.arange(T), y], 1e-6, 1))
    acc, ll = [], []
    for _ in range(n):
        starts = rng.integers(0, T - block + 1, size=T // block + 1)
        i = np.concatenate([np.arange(s, s + block) for s in starts])[:T]
        acc.append(ca[i].mean() - cb[i].mean())
        ll.append(la[i].mean() - lb[i].mean())
    q = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]  # noqa: E731
    return {"acc_diff": round(float(ca.mean() - cb.mean()), 4), "acc_ci": q(acc),
            "logloss_diff": round(float(la.mean() - lb.mean()), 4), "logloss_ci": q(ll)}


def main():
    OUT.mkdir(exist_ok=True)
    df = complete(build())
    df = df[df.index.start_time >= TRAIN_FROM - pd.Timedelta(days=7 * (ENC + 4))]
    variants = {"full": KNOWN, "no_ipo": [c for c in KNOWN if c not in IPO_COLS], "no_known": []}
    preds = {}       # name -> array aligned to test rows
    imps = {}
    test_rows_all = []
    for yr in TEST_YEARS:
        start = pd.Timestamp(yr, 1, 1)
        for vname, kc in variants.items():
            X, y = tabular(df, kc)
            target_start = (df.index + 1).end_time.normalize()   # Friday of the week being forecast
            ok = y.notna() & (target_start >= TRAIN_FROM)
            tr = ok & (target_start < start)
            te = ok & (target_start >= start) & (target_start < pd.Timestamp(yr + 1, 1, 1))
            if te.sum() == 0:
                continue
            Xtr, ytr, Xte, yte = X[tr], y[tr].astype(int).values, X[te], y[te].astype(int).values
            if vname == "full":
                test_rows_all.append(pd.DataFrame({"week_forecast": (df.index[te] + 1).astype(str), "actual": yte,
                                                   "this_week": df.loc[te, "y"].values}))
                preds.setdefault("persistence", []).append(np.eye(3)[df.loc[te, "y"].astype(int).values])
                prev_tr = df.loc[tr, "y"].values
                preds.setdefault("markov", []).append(markov_probs(prev_tr, ytr, df.loc[te, "y"].values))
                base = np.bincount(ytr, minlength=3) / len(ytr)
                preds.setdefault("base_rate", []).append(np.tile(base, (len(yte), 1)))
                preds.setdefault("logreg", []).append(logreg(Xtr, ytr, Xte))
            ps, gi = [], {}
            for s in range(SEEDS):
                p, g = lgbm(Xtr, ytr, Xte, seed=s)
                ps.append(p)
                for k, v in g.items():
                    gi[k] = gi.get(k, 0) + v
            preds.setdefault(f"lgbm_{vname}", []).append(np.mean(ps, 0))
            imps.setdefault(f"lgbm_{vname}", []).append(gi)
            # TFT: scale with training weeks only
            trw = df[(df.index.start_time >= TRAIN_FROM) & (df.index.start_time < start)]
            cols = OBSERVED + kc
            scaler = (trw[cols].mean(), trw[cols].std().replace(0, 1))
            P, F, idx = sequences(df, kc, scaler)
            yy = y.values[idx]
            okk = ok.values[idx]
            trm, tem = okk & tr.values[idx], okk & te.values[idx]
            ps, ip, ifu = [], [], []
            for s in range(SEEDS):
                p, a, b = tft.fit_predict(P[trm], F[trm], yy[trm].astype(int), P[tem], F[tem], seed=s)
                ps.append(p)
                ip.append(a)
                ifu.append(b)
            preds.setdefault(f"tft_{vname}", []).append(np.mean(ps, 0))
            imps.setdefault(f"tft_{vname}", []).append({"past": np.mean(ip, 0).tolist(), "future": np.mean(ifu, 0).tolist(),
                                                        "past_cols": OBSERVED + kc, "future_cols": kc})
            print(yr, vname, "done", flush=True)
    rows = pd.concat(test_rows_all, ignore_index=True)
    y = rows["actual"].astype(int).values
    P = {k: np.concatenate(v) for k, v in preds.items()}
    res = {"n_test_weeks": int(len(y)), "test_from": rows["week_forecast"].iloc[0], "test_to": rows["week_forecast"].iloc[-1],
           "actual_mix": {KINDS[i]: int((y == i).sum()) for i in range(3)}, "models": {}, "vs_persistence": {},
           "vs_markov": {}, "seeds": SEEDS}
    for k, p in P.items():
        res["models"][k] = metrics(y, p)
        res["vs_persistence"][k] = boot_diff(y, p, P["persistence"])
        res["vs_markov"][k] = boot_diff(y, p, P["markov"])
        rows[f"p_{k}"] = [json.dumps([round(float(x), 3) for x in r]) for r in p]
    # importance (summed over test years)
    imp = {}
    for k, lst in imps.items():
        if k.startswith("lgbm"):
            tot = {}
            for g in lst:
                for c, v in g.items():
                    tot[c] = tot.get(c, 0) + v
            s = sum(tot.values()) or 1
            imp[k] = dict(sorted(((c, round(v / s, 4)) for c, v in tot.items()), key=lambda x: -x[1]))
        else:
            fut = np.mean([g["future"] for g in lst], 0) if lst[0]["future_cols"] else []
            past = np.mean([g["past"] for g in lst], 0)
            imp[k] = {"future": dict(sorted(zip(lst[0]["future_cols"], np.round(fut, 4).tolist()), key=lambda x: -x[1])),
                      "past": dict(sorted(zip(lst[0]["past_cols"], np.round(past, 4).tolist()), key=lambda x: -x[1]))}
    res["importance"] = imp
    # training-period mix, for context
    lab = df[(df.index.start_time >= TRAIN_FROM)]["kind"].dropna()
    res["label_mix_2005_on"] = lab.value_counts().to_dict()
    res["label_mix_2024_on"] = lab[lab.index.start_time >= pd.Timestamp("2024-01-01")].value_counts().to_dict()
    # forecast for the week after the last finished week, trained on every finished week from 2005
    X, yv = tabular(df, KNOWN)
    target_end = (df.index + 1).end_time.normalize()
    okf = yv.notna() & (target_end >= TRAIN_FROM)
    last_done = df["y"].last_valid_index()
    xrow = X.loc[[last_done]]
    pl = np.mean([lgbm(X[okf], yv[okf].astype(int).values, xrow, seed=s)[0] for s in range(SEEDS)], 0)[0]
    allw = df[df.index.start_time >= TRAIN_FROM]
    scaler = (allw[OBSERVED + KNOWN].mean(), allw[OBSERVED + KNOWN].std().replace(0, 1))
    Pq, Fq, idx = sequences(df, KNOWN, scaler)
    pos = list(df.index).index(last_done)
    trm = okf.values[idx]
    j = np.where(idx == pos)[0]
    pt = np.mean([tft.fit_predict(Pq[trm], Fq[trm], yv.values[idx][trm].astype(int), Pq[j], Fq[j], seed=s)[0]
                  for s in range(SEEDS)], 0)[0]
    nxt = last_done + 1
    res["forecast"] = {"week": f"{nxt.start_time.date() + pd.Timedelta(days=2)} to {nxt.end_time.date()}",
                       "based_on_week_ending": str(last_done.end_time.date()),
                       "lgbm": dict(zip(KINDS, np.round(pl, 3).tolist())), "tft": dict(zip(KINDS, np.round(pt, 3).tolist())),
                       "calendar": {c: float(df.loc[nxt, c]) for c in KNOWN}}
    (OUT / "eval.json").write_text(json.dumps(res, indent=1, default=str))
    rows.assign(actual=rows["actual"].map(dict(enumerate(KINDS))), this_week=rows["this_week"].map(dict(enumerate(KINDS)))) \
        .to_csv(OUT / "test_weeks.csv", index=False)
    print(json.dumps({k: {m: v[m] for m in ("accuracy", "macro_f1", "log_loss", "jumpy_caught", "jumpy_alarms_right")}
                      for k, v in res["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
