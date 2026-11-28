"""Scoring. PROTECTED: only a human may change this file.

The Phase 2 gate compares challenger vs champion using these metrics on the
locked test period.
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


def score(m: dict) -> float:
    """One number for ranking: return penalised by drawdown (tie-break rule favours low drawdown)."""
    tr = m.get("total_return") or 0.0
    dd = abs(m.get("max_drawdown") or 0.0)
    return round(tr - 0.5 * dd, 6)


def gate(challenger: dict, champion: dict, margin: float, prelock_tolerance: float) -> dict:
    """Champion/challenger gate on the LOCKED test period.

    challenger / champion: {"locked": metrics, "prelock": metrics} from the same data.
    Passes only if the challenger beats the champion's locked score by `margin`, has no bigger
    locked drawdown, and is not worse than `prelock_tolerance` on the pre-lock period.
    """
    c_l, k_l = challenger["locked"], champion["locked"]
    c_s, k_s = score(c_l), score(k_l)
    c_dd, k_dd = abs(c_l.get("max_drawdown") or 0.0), abs(k_l.get("max_drawdown") or 0.0)
    c_p, k_p = score(challenger.get("prelock") or {}), score(champion.get("prelock") or {})
    checks = {
        "beats_by_margin": c_s >= k_s + margin,
        "no_bigger_drawdown": c_dd <= k_dd + 1e-9,
        "prelock_not_worse": c_p >= k_p - prelock_tolerance,
        "has_trades": (c_l.get("trades") or 0) > 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "challenger_locked_score": c_s,
        "champion_locked_score": k_s,
        "delta": round(c_s - k_s, 6),
        "margin": margin,
        "challenger_prelock_score": c_p,
        "champion_prelock_score": k_p,
    }


def save_champion(report: dict, version: str = "v1") -> str:
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    report = {**report, "champion": version, "saved_at": datetime.now(timezone.utc).isoformat()}
    path = SCORE_DIR / f"champion_{version}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    (SCORE_DIR / "champion.json").write_text(json.dumps(report, indent=2, default=str))
    return str(path)
