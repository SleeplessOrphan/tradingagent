"""Scoring. The self-improvement loop cannot change this file (its gate would be meaningless).

The gate compares challenger vs champion on several walk-forward windows of the same backtest.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import SCORE_DIR


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1).min()) if len(equity) else 0.0


def metrics(equity: pd.Series, forecasts: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """equity: daily equity curve. forecasts: columns p_up, y. trades: column pnl."""
    out: dict = {}
    f = forecasts.dropna(subset=["y"])
    out["forecasts"] = int(len(f))
    out["accuracy"] = float(((f["p_up"] >= 0.5) == (f["y"] == 1)).mean()) if len(f) else None
    traded = f[f.get("traded", False) == True] if "traded" in f else f.iloc[0:0]  # noqa: E712
    out["accuracy_on_trades"] = (
        float(((traded["p_up"] >= 0.5) == (traded["y"] == 1)).mean()) if len(traded) else None
    )
    if len(equity) > 1:
        rets = equity.pct_change().dropna()
        years = len(equity) / 252
        total = float(equity.iloc[-1] / equity.iloc[0] - 1)
        out["total_return"] = total
        out["cagr"] = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else None
        out["max_drawdown"] = max_drawdown(equity)
        sd = rets.std()
        out["sharpe"] = float(rets.mean() / sd * np.sqrt(252)) if sd > 0 else None
    out["trades"] = int(len(trades))
    out["win_rate"] = float((trades["pnl"] > 0).mean()) if len(trades) else None
    out["avg_trade_pnl"] = float(trades["pnl"].mean()) if len(trades) else None
    return out


# How much each point of worst dip costs in the score. 0.25 (Kirsten, 2026-11-28: "maximise profit"):
# return counts four times as much as the dip. It was 0.5. The contest's hard risk limits still apply.
DRAWDOWN_WEIGHT = 0.25


def score(m: dict) -> float:
    """One number for ranking: return, lightly penalised by drawdown (profit first, then small dips)."""
    tr = m.get("total_return") or 0.0
    dd = abs(m.get("max_drawdown") or 0.0)
    return round(tr - DRAWDOWN_WEIGHT * dd, 6)


def mean_window_score(windows: list[dict], include_holdout: bool = True) -> float | None:
    """Average score over the walk-forward windows (optionally leaving out the holdout window)."""
    xs = [w["score"] for w in windows or [] if include_holdout or not w.get("holdout")]
    return round(float(np.mean(xs)), 6) if xs else None


def gate(challenger: dict, champion: dict, margin: float, min_windows_won: int,
         holdout_tolerance: float, drawdown_tolerance: float, window_tolerance: float | None = None) -> dict:
    """Champion/challenger gate across several walk-forward windows, both run on the same data.

    challenger / champion: backtest results with "windows" (per-window scores, last = holdout) and "full".
    Passes only if the challenger's mean window score beats the champion's by `margin`, it wins at least
    `min_windows_won` windows (so one lucky stretch cannot carry it), it is not more than
    `holdout_tolerance` worse on the holdout window the planner never sees, its full-period drawdown
    is at most `drawdown_tolerance` bigger, it trades at all, and (when `window_tolerance` is given) its
    score is no more than `window_tolerance` below the champion's in every single window (no backsliding).
    """
    cw, kw = challenger.get("windows") or [], champion.get("windows") or []
    c_s, k_s = mean_window_score(cw), mean_window_score(kw)
    c_s, k_s = (c_s if c_s is not None else -9.0), (k_s if k_s is not None else -9.0)
    won = sum(1 for a, b in zip(cw, kw) if a["score"] > b["score"])
    c_h = cw[-1]["score"] if cw else -9.0
    k_h = kw[-1]["score"] if kw else -9.0
    c_dd = abs((challenger.get("full") or {}).get("max_drawdown") or 0.0)
    k_dd = abs((champion.get("full") or {}).get("max_drawdown") or 0.0)
    checks = {
        "beats_by_margin": c_s >= k_s + margin,
        "wins_enough_windows": won >= min(min_windows_won, len(kw) or min_windows_won),
        "holdout_not_worse": c_h >= k_h - holdout_tolerance,
        "drawdown_not_bigger": c_dd <= k_dd + drawdown_tolerance + 1e-9,
        "has_trades": ((challenger.get("full") or {}).get("trades") or 0) > 0,
    }
    worst_gap = min((a["score"] - b["score"] for a, b in zip(cw, kw)), default=0.0)
    if window_tolerance is not None:
        checks["no_window_much_worse"] = worst_gap >= -window_tolerance - 1e-9
    checks = {k: bool(v) for k, v in checks.items()}  # plain bools (numpy bools serialise as strings)
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "challenger_score": c_s,
        "champion_score": k_s,
        "delta": round(c_s - k_s, 6),
        "margin": margin,
        "windows_won": won,
        "windows": len(kw),
        "worst_window_gap": round(worst_gap, 6),
        "challenger_holdout_score": c_h,
        "champion_holdout_score": k_h,
        "challenger_dev_score": mean_window_score(cw, include_holdout=False),
        "champion_dev_score": mean_window_score(kw, include_holdout=False),
    }


def save_champion(report: dict, version: str = "v1") -> str:
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    report = {**report, "champion": version, "saved_at": datetime.now(timezone.utc).isoformat()}
    path = SCORE_DIR / f"champion_{version}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    (SCORE_DIR / "champion.json").write_text(json.dumps(report, indent=2, default=str))
    return str(path)
