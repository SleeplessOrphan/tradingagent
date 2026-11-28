"""Kronos: logged for its live record only. UNRELIABLE, NOT USED in any decision (since 28 Nov 2026).

Its first live forecasts were implausible (AAPL -11%, NVDA +13% in a week, all paths agreeing) and there are
reports of a training-data leak that biases it, so the AI judge and the debate club no longer see it.

Kronos (https://github.com/shiyu-coder/Kronos, MIT licence, vendored in agent/vendor/kronos) is an open
foundation model pre-trained on candlestick data from many markets. Each trading morning it draws
SAMPLES possible price paths for every traded symbol over the champion's forecast horizon. Its view is:
  p_up        share of the paths that end above the last close
  exp_return  average return over the horizon across the paths
The rows go to logs/kronos.csv; the AI judge reads today's row with its other information.

Kronos is kept OUT of the backtest and the gate: its pre-training data very likely covers our backtest
years, so any backtest of it would be look-ahead. Its record is measured live only (scores/kronos.json),
next to the champion's own forecasts for the same days and symbols.

    python -m agent.kronos_view --source auto        # forecast today, then score past forecasts
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LOG_DIR, SCORE_DIR, WATCHLIST

MODEL, TOKENIZER = "NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base"
LOOKBACK, SAMPLES, MAX_CONTEXT = 400, 30, 512
LOG = LOG_DIR / "kronos.csv"
SCORE = SCORE_DIR / "kronos.json"
COLS = ["run_at", "date", "symbol", "horizon", "p_up", "exp_return", "last_close", "samples", "model",
        "recon_error", "typical_move", "sane"]
# Sanity limits before the judges are shown a Kronos view. The first live test gave AAPL 0% up / -11% and
# NVDA 100% up / +13% over 5 days with all 30 paths agreeing: about ten times a normal week, so not a
# believable view. A view is shown only if the average move is within MAX_MOVE_X typical horizon moves
# and the model's reading of the last close is within MAX_RECON of the real close.
MAX_MOVE_X, MAX_RECON = 2.0, 0.03
MAX_ABS_MOVE = 0.08    # and never more than 8% average move over 5 days (scaled to the horizon)


def _predictor():
    import torch

    from .vendor.kronos import Kronos, KronosPredictor, KronosTokenizer

    torch.set_num_threads(max(1, (torch.get_num_threads() or 2)))
    tok = KronosTokenizer.from_pretrained(TOKENIZER)
    model = Kronos.from_pretrained(MODEL)
    return KronosPredictor(model, tok, device="cpu", max_context=MAX_CONTEXT)


def forecast(prices: dict[str, pd.DataFrame], horizon: int, samples: int = SAMPLES, predictor=None,
             seed: int = 0) -> dict[str, dict]:
    """{symbol: {date, p_up, exp_return, last_close}} from each symbol's daily bars up to its last close."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    predictor = predictor or _predictor()
    dfs, xs, ys, meta = [], [], [], []
    for sym, df in prices.items():
        d = df[["open", "high", "low", "close", "volume"]].astype(float).dropna().iloc[-LOOKBACK:]
        if len(d) < 60:
            continue
        idx = pd.DatetimeIndex(d.index).tz_localize(None) if getattr(d.index, "tz", None) else pd.DatetimeIndex(d.index)
        future = pd.bdate_range(idx[-1] + pd.Timedelta(days=1), periods=horizon)
        for _ in range(samples):
            dfs.append(d.reset_index(drop=True))
            xs.append(pd.Series(idx))
            ys.append(pd.Series(future))
        r60 = d["close"].pct_change().iloc[-60:].dropna()
        daily = float((r60 - r60.median()).abs().median() * 1.4826)   # robust: one bad bar can't inflate it
        meta.append((sym, str(idx[-1].date()), float(d["close"].iloc[-1]), float(daily * np.sqrt(horizon))))
    out: dict[str, dict] = {}
    if not dfs:
        return out
    by_len: dict[int, list[int]] = {}
    for k, frame in enumerate(dfs):           # the model batches series of equal length together
        by_len.setdefault(len(frame), []).append(k)
    rets = [None] * len(dfs)
    for ks in by_len.values():
        r = _path_returns(predictor, [dfs[k] for k in ks], [xs[k] for k in ks], [ys[k] for k in ks], horizon)
        for k, v in zip(ks, r):
            rets[k] = v
    for j, (sym, day, last, typical) in enumerate(meta):
        chunk = rets[j * samples:(j + 1) * samples]
        e = np.array([r[0] for r in chunk], dtype=float)
        recon = float(np.mean([r[1] for r in chunk])) / last - 1 if last else float("nan")
        out[sym] = {"date": day, "p_up": round(float((e > 0).mean()), 4),
                    "exp_return": round(float(e.mean()), 5), "last_close": round(last, 4),
                    "recon_error": round(recon, 5), "typical_move": round(typical, 5),
                    "sane": is_sane(float(e.mean()), recon, typical, horizon)}
    return out


def is_sane(exp_return: float, recon_error: float, typical_move: float, horizon: int = 5) -> bool:
    if not np.isfinite(exp_return) or not np.isfinite(recon_error) or not typical_move or not np.isfinite(typical_move):
        return False
    cap = MAX_ABS_MOVE * np.sqrt(max(horizon, 1) / 5)
    return abs(exp_return) <= min(MAX_MOVE_X * typical_move, cap) and abs(recon_error) <= MAX_RECON


def _path_returns(predictor, dfs, xs, ys, horizon: int) -> list[tuple[float, float]]:
    """Each sampled path's close after `horizon` days relative to the model's OWN reading of the last close.

    The model works in coarse tokens, so its reconstruction of the last real close can be a little off;
    measuring the move from that reconstruction (not from the real close) keeps that rounding error out
    of the forecast. Same normalisation as KronosPredictor.predict_batch."""
    import torch

    from .vendor.kronos.kronos import auto_regressive_inference, calc_time_stamps

    cols = predictor.price_cols + [predictor.vol_col, predictor.amt_vol]
    X, XS, YS, means, stds = [], [], [], [], []
    for df, x_ts, y_ts in zip(dfs, xs, ys):
        df = df.copy()
        df[predictor.amt_vol] = df[predictor.vol_col] * df[predictor.price_cols].mean(axis=1)
        x = df[cols].values.astype(np.float32)
        m, sd = x.mean(axis=0), x.std(axis=0)
        X.append(np.clip((x - m) / (sd + 1e-5), -predictor.clip, predictor.clip))
        XS.append(calc_time_stamps(x_ts).values.astype(np.float32))
        YS.append(calc_time_stamps(y_ts).values.astype(np.float32))
        means.append(m)
        stds.append(sd)
    t = lambda a: torch.from_numpy(np.stack(a).astype(np.float32)).to(predictor.device)  # noqa: E731
    with torch.no_grad():
        z = auto_regressive_inference(predictor.tokenizer, predictor.model, t(X), t(XS), t(YS), predictor.max_context,
                                      horizon, predictor.clip, 1.0, 0, 0.9, 1, False)
    ci = predictor.price_cols.index("close")
    out = []
    for k in range(len(dfs)):
        closes = z[k, :, ci] * (stds[k][ci] + 1e-5) + means[k][ci]
        out.append((float(closes[-1] / closes[-horizon - 1] - 1), float(closes[-horizon - 1])))
    return out


def log_rows(view: dict[str, dict], horizon: int, samples: int = SAMPLES, path: Path = LOG) -> None:
    from .log import now_iso

    path.parent.mkdir(parents=True, exist_ok=True)
    old = read(path)
    have = {(r["date"], r["symbol"]) for r in old}
    if old and list(old[0].keys()) != COLS:   # older file without the sanity columns: rewrite its header
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(old)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if new:
            w.writeheader()
        for sym, v in view.items():
            if (v["date"], sym) not in have:
                w.writerow({"run_at": now_iso(), "symbol": sym, "horizon": horizon, "samples": samples,
                            "model": MODEL.split("/")[-1], **v})


def read(path: Path = LOG) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def today_view(symbol: str, path: Path = LOG) -> dict | None:
    """The latest Kronos row for a symbol plus its live record so far (for the judge's briefing)."""
    rows = [r for r in read(path) if r.get("symbol") == symbol]
    if not rows:
        return None
    r = rows[-1]
    if str(r.get("sane", "")).lower() != "true":
        return None   # not believable (or logged before the sanity check): keep it out of the briefings
    view = {"chance_up": float(r["p_up"]), "expected_return": float(r["exp_return"]), "as_of_close": r["date"],
            "horizon_trading_days": int(r["horizon"]), "paths_sampled": int(r["samples"]), "model": r["model"]}
    try:
        s = json.loads(SCORE.read_text())
        view["live_record"] = {"forecasts_checked": s.get("checked"), "kronos_right": s.get("kronos_right"),
                               "champion_right_same_days": s.get("champion_right")}
    except (OSError, ValueError):
        pass
    return view


def score(prices: dict[str, pd.DataFrame], path: Path = LOG, champion_log: Path = LOG_DIR / "forecasts.csv") -> dict:
    """Check every logged Kronos forecast whose horizon has passed, next to the champion's for the same day."""
    champ: dict = {}
    if champion_log.exists():
        with champion_log.open() as fh:
            for r in csv.DictReader(fh):
                try:
                    champ[(r["date"][:10], r["symbol"])] = float(r["p_up"])
                except (KeyError, ValueError):
                    pass
    rows = []
    for r in read(path):
        df = prices.get(r["symbol"])
        if df is None:
            continue
        idx = [str(pd.Timestamp(d).date()) for d in df.index]
        if r["date"] not in idx:
            continue
        i, h = idx.index(r["date"]), int(r["horizon"])
        if i + h >= len(idx):
            continue
        actual = float(df["close"].iloc[i + h]) / float(df["close"].iloc[i]) - 1
        k = float(r["p_up"])
        c = champ.get((r["date"], r["symbol"]))
        rows.append({"date": r["date"], "symbol": r["symbol"], "kronos_p_up": k, "champion_p_up": c,
                     "actual_return": round(actual, 5), "kronos_right": (k >= 0.5) == (actual > 0),
                     "champion_right": None if c is None else (c >= 0.5) == (actual > 0)})
    both = [x for x in rows if x["champion_right"] is not None]
    out = {"model": MODEL, "checked": len(rows),
           "kronos_right": round(sum(x["kronos_right"] for x in rows) / len(rows), 4) if rows else None,
           "same_days": len(both),
           "kronos_right_same_days": round(sum(x["kronos_right"] for x in both) / len(both), 4) if both else None,
           "champion_right": round(sum(x["champion_right"] for x in both) / len(both), 4) if both else None,
           "agree": round(sum((x["kronos_p_up"] >= 0.5) == (x["champion_p_up"] >= 0.5) for x in both) / len(both), 4) if both else None,
           "logged": len(read(path)), "rows": rows[-60:]}
    SCORE.parent.mkdir(parents=True, exist_ok=True)
    SCORE.write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kronos second opinion (live only)")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--samples", type=int, default=SAMPLES)
    a = ap.parse_args(argv)
    from .data import load_prices
    from .run_daily import live_strategy

    horizon = live_strategy().horizon_days
    prices = load_prices(tuple(WATCHLIST), years=2.0, source=a.source)
    if a.source != "synthetic":
        from .data import completed_bars
        prices = completed_bars(prices)   # never feed it today's unfinished bar
    t0 = time.time()
    view = forecast(prices, horizon, a.samples)
    log_rows(view, horizon, a.samples)
    for s, v in view.items():
        print(f"Kronos {s}: {v['p_up']:.0%} chance up over {horizon} days (avg {v['exp_return']:+.2%}) from {v['date']}"
              f"; model's last close off by {v['recon_error']:+.2%}, typical move {v['typical_move']:.2%}"
              f" (unreliable, not used: logged for its live record only)")
    print(f"Kronos took {time.time() - t0:.0f}s")
    sc = score(prices)
    print(f"Kronos live record: {sc['kronos_right']} right on {sc['checked']} checked; champion {sc['champion_right']} on {sc['same_days']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
