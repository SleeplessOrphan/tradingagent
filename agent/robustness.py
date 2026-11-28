"""One summary of the robustness checks, for the dashboard's "Is it robust?" section.

Reads only files other steps write: scores/champion_backtest/ (fragility numbers), scores/fills.json,
scores/drift.json, scores/stress.json, scores/montecarlo.json and state/health.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import scoring
from .config import SCORE_DIR, STATE_DIR


def _json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _csv(p: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p) if p.exists() and p.stat().st_size else pd.DataFrame()
    except (pd.errors.EmptyDataError, ValueError):
        return pd.DataFrame()


def fragility(score_dir: Path = SCORE_DIR) -> dict:
    """Sharpe, Calmar, profit factor, profit per trade and recovery time of the champion's saved backtest."""
    d = score_dir / "champion_backtest"
    eq, tr, fc = _csv(d / "equity.csv"), _csv(d / "trades.csv"), _csv(d / "forecasts.csv")
    if eq.empty:
        return {}
    curve = eq.set_index(pd.to_datetime(eq["date"]))["equity"].astype(float)
    if fc.empty:
        fc = pd.DataFrame(columns=["p_up", "y"])
    if tr.empty:
        tr = pd.DataFrame(columns=["pnl"])
    m = scoring.metrics(curve, fc, tr)
    keep = ("total_return", "cagr", "max_drawdown", "sharpe", "calmar", "profit_factor", "avg_trade_pnl",
            "recovery_days", "trades", "win_rate")
    out = {k: m.get(k) for k in keep}
    out["period"] = [str(curve.index[0].date()), str(curve.index[-1].date())]
    out["gate_rules"] = scoring.FRAGILITY
    return out


def summary(score_dir: Path = SCORE_DIR, state_dir: Path = STATE_DIR) -> dict:
    stress = _json(score_dir / "stress.json", {})
    for s in (stress.get("scenarios") or {}).values():
        s.pop("curve", None)   # the dashboard does not chart them: keep the page small
    return {
        "fragility": fragility(score_dir),
        "fills": {k: v for k, v in _json(score_dir / "fills.json", {}).items() if k != "backtest"},
        "drift": _json(score_dir / "drift.json", {}),
        "stress": stress,
        "montecarlo": _json(score_dir / "montecarlo.json", {}),
        "health": _json(state_dir / "health.json", {}),
    }
