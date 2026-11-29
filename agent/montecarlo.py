"""Luck check (robustness point 4): how much of the backtest result was the lucky order of events?

The backtest is one history. This takes the champion's backtest trades (each as a share of the account at the
time it was opened) and replays them in a random order thousands of times:
  - shuffled:      the same trades in a new order. Profit stays about the same; the worst dip changes, which
                   shows how deep a dip the same trades could have caused;
  - resampled:     trades drawn at random with replacement (some twice, some not at all). This shows the range
                   of profits the strategy could plausibly have made, and the chance of ending down.
It reports the middle (median) and the bad end (5th percentile) of each, and the risk of a very large loss:
the chance of a dip worse than RUIN_LEVELS. Trades that overlapped in time are treated one after another,
so this is a rough guide, not an exact one.

Writes scores/montecarlo.json. Cheap (seconds), run nightly by trade.yml. No AI calls.

    python -m agent.montecarlo
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SCORE_DIR

OUT = SCORE_DIR / "montecarlo.json"
RUNS = 5000
RUIN_LEVELS = (0.20, 0.30, 0.50)
SEED = 7


def trade_returns(trades: pd.DataFrame, equity: pd.DataFrame | None, start: float = 100_000.0) -> np.ndarray:
    """Each trade's P&L as a share of the account value on its entry day (falls back to the starting value)."""
    if trades is None or trades.empty or "pnl" not in trades:
        return np.array([])
    t = trades.dropna(subset=["pnl"]).copy()
    t["entry_date"] = pd.to_datetime(t.get("entry_date"), errors="coerce")
    t = t.sort_values("entry_date")
    if equity is not None and len(equity):
        e = equity.copy()
        e["date"] = pd.to_datetime(e["date"])
        e = e.set_index("date")["equity"].astype(float).sort_index()
        base = e.reindex(t["entry_date"], method="ffill").fillna(start).to_numpy()
    else:
        base = np.full(len(t), start)
    return t["pnl"].astype(float).to_numpy() / np.maximum(base, 1.0)


def _paths(r: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row of trade indexes: the final return and the worst dip of compounding those trades."""
    steps = 1.0 + r[idx]
    curve = np.cumprod(np.clip(steps, 0.0, None), axis=1)
    curve = np.concatenate([np.ones((len(idx), 1)), curve], axis=1)
    dips = (curve / np.maximum.accumulate(curve, axis=1) - 1).min(axis=1)
    return curve[:, -1] - 1, dips


def simulate(r: np.ndarray, runs: int = RUNS, seed: int = SEED) -> dict:
    n = len(r)
    if n < 5:
        return {"trades": n, "note": "not enough trades to judge"}
    rng = np.random.default_rng(seed)
    shuffled = np.argsort(rng.random((runs, n)), axis=1)
    resampled = rng.integers(0, n, size=(runs, n))
    actual_final, actual_dip = _paths(r, np.arange(n)[None, :])
    s_final, s_dip = _paths(r, shuffled)
    b_final, b_dip = _paths(r, resampled)

    def pct(x, q):
        return round(float(np.percentile(x, q)), 4)

    out = {
        "trades": n, "runs": runs,
        "actual": {"return": round(float(actual_final[0]), 4), "worst_dip": round(float(actual_dip[0]), 4)},
        "shuffled": {"worst_dip_median": pct(s_dip, 50), "worst_dip_bad_5pct": pct(s_dip, 5),
                     "worst_dip_worst": round(float(s_dip.min()), 4)},
        "resampled": {"return_median": pct(b_final, 50), "return_bad_5pct": pct(b_final, 5),
                      "return_good_95pct": pct(b_final, 95), "chance_of_loss": round(float((b_final < 0).mean()), 4),
                      "worst_dip_median": pct(b_dip, 50), "worst_dip_bad_5pct": pct(b_dip, 5)},
        "risk_of_big_dip": {f"{int(lv * 100)}%": round(float((b_dip <= -lv).mean()), 4) for lv in RUIN_LEVELS},
        "luck_share": None,
    }
    # how often the real order's dip was milder than a random order's: high = we got a lucky order
    out["luck_share"] = round(float((s_dip < actual_dip[0]).mean()), 4)
    return out


def verdict(m: dict) -> str:
    if "resampled" not in m:
        return m.get("note") or "No trades yet."
    rs, sh, rk = m["resampled"], m["shuffled"], m["risk_of_big_dip"]
    lucky = m["luck_share"]
    order = ("the real order of trades was luckier than most random orders" if lucky >= 0.75 else
             "the real order of trades was unluckier than most random orders" if lucky <= 0.25 else
             "the real order of trades was about average luck")
    return (f"From {m['trades']} backtest trades, {m['runs']:,} random replays: a typical result is {rs['return_median']:+.0%} "
            f"and a bad one (1 in 20) is {rs['return_bad_5pct']:+.0%}; the chance of ending down is {rs['chance_of_loss']:.0%}. "
            f"The same trades in a random order give a typical worst dip of {sh['worst_dip_median']:.0%} and a bad one of "
            f"{sh['worst_dip_bad_5pct']:.0%} (the real one was {m['actual']['worst_dip']:.0%}): {order}. "
            f"Chance of a dip worse than 20%: {rk['20%']:.0%}; worse than 30%: {rk['30%']:.0%}; worse than 50%: {rk['50%']:.0%}.")


def _read(p: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p) if p.exists() and p.stat().st_size else pd.DataFrame()
    except (pd.errors.EmptyDataError, ValueError):
        return pd.DataFrame()


def build(score_dir: Path = SCORE_DIR, runs: int = RUNS) -> dict:
    d = score_dir / "champion_backtest"
    r = trade_returns(_read(d / "trades.csv"), _read(d / "equity.csv"))
    champ = {}
    try:
        champ = json.loads((score_dir / "champion.json").read_text())
    except (OSError, ValueError):
        pass
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "champion": champ.get("model_key"), "period": champ.get("period")}
    out.update(simulate(r, runs))
    out["verdict"] = verdict(out)
    return out


def main(argv=None) -> int:
    res = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
