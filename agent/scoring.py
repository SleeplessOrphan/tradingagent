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
        dd = abs(out["max_drawdown"])
        out["calmar"] = float(out["cagr"] / dd) if out.get("cagr") is not None and dd > 1e-9 else None
        out["recovery_days"] = longest_recovery(equity)
    out["trades"] = int(len(trades))
    out["win_rate"] = float((trades["pnl"] > 0).mean()) if len(trades) else None
    out["avg_trade_pnl"] = float(trades["pnl"].mean()) if len(trades) else None   # expected value per trade ($)
    out["profit_factor"] = profit_factor(trades["pnl"]) if len(trades) else None
    return out


def profit_factor(pnl: pd.Series) -> float | None:
    """Money made on winners / money lost on losers. Above 1 = makes money; 1.5+ is healthy.
    Capped at 99 so a run with no losing trade still serialises."""
    p = pd.Series(pnl, dtype=float).dropna()
    won, lost = float(p[p > 0].sum()), float(-p[p < 0].sum())
    if lost <= 0:
        return 99.0 if won > 0 else None
    return round(min(won / lost, 99.0), 4)


def longest_recovery(equity: pd.Series) -> int:
    """Longest stretch, in trading days, spent below a previous high (from the high until it is beaten,
    or until the end if it never is). Long stretches mean a fragile strategy, even if it ends up."""
    e = pd.Series(equity, dtype=float).dropna().to_numpy()
    longest = cur = 0
    peak = -np.inf
    for v in e:
        if v >= peak:
            peak, cur = v, 0
        else:
            cur += 1
            longest = max(longest, cur)
    return int(longest)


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
         holdout_tolerance: float, drawdown_tolerance: float, window_tolerance: float | None = None,
         fragility: dict | None = None, min_real_share: float | None = None, advisory: tuple = ()) -> dict:
    """Champion/challenger gate across several walk-forward windows, both run on the same data.

    challenger / champion: backtest results with "windows" (per-window scores, last = holdout) and "full".
    Passes only if the challenger's mean window score beats the champion's by `margin`, it wins at least
    `min_windows_won` windows (so one lucky stretch cannot carry it), it is not more than
    `holdout_tolerance` worse on the holdout window the planner never sees, its full-period drawdown
    is at most `drawdown_tolerance` bigger, it trades at all, and (when `window_tolerance` is given) its
    score is no more than `window_tolerance` below the champion's in every single window (no backsliding).

    Fragility checks (robustness, 2026-11-28; on by default, `fragility` overrides the tolerances, {} turns
    them off): a version must not win on profit alone while being fragile. On the full period the challenger's
    profit factor must stay above `min_profit_factor`, its Sharpe must be no more than `sharpe_tolerance` below
    the champion's, and its longest time below a previous high no more than `recovery_tolerance_days` longer (this last check only
    applies when the challenger's full-period return is not higher than the champion's).
    A check is skipped when either result lacks the number (results saved before these numbers existed).

    Real prices (Kirsten, 2026-11-29: "No model will be promoted on estimated prices ever"): when `min_real_share`
    is given, both results must have been priced from real option bars, with at least that share of their trades
    real-priced (see real_priced). A result without pricing information fails this check.

    advisory: names of checks that are still worked out and reported (under "flags" when they fail) but do not
    stop a pass. Kirsten, 2026-11-29: one weaker half-year should not stop the best overall version; it is
    flagged for the switching work instead (IMPROVE.window_blocks = False).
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
    checks.update(fragility_checks(challenger.get("full") or {}, champion.get("full") or {}, fragility))
    if min_real_share is not None:
        checks["challenger_real_prices"] = real_priced(challenger, min_real_share)
        checks["champion_real_prices"] = real_priced(champion, min_real_share)
    checks = {k: bool(v) for k, v in checks.items()}  # plain bools (numpy bools serialise as strings)
    flags = [k for k, ok in checks.items() if not ok and k in advisory]
    return {
        "passed": all(ok for k, ok in checks.items() if k not in advisory),
        "flags": flags,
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
        "challenger_real_share": real_share(challenger),
        "champion_real_share": real_share(champion),
    }


def real_share(res: dict) -> float | None:
    """Share of a backtest's trades priced from real option bars (None when it was not run on real prices)."""
    p = (res or {}).get("pricing") or {}
    if p.get("option_prices") != "real" or not p.get("trades"):
        return None
    return (p.get("trades_real_priced") or 0) / p["trades"]


def real_priced(res: dict, min_share: float) -> bool:
    s = real_share(res)
    return s is not None and s >= min_share - 1e-9


FRAGILITY = {"min_profit_factor": 1.0, "sharpe_tolerance": 0.3, "recovery_tolerance_days": 63}


def fragility_checks(c: dict, k: dict, tol: dict | None = None) -> dict:
    """Extra gate checks on the full-period numbers (see gate). Lenient on purpose: profit still comes first."""
    tol = FRAGILITY if tol is None else tol
    out = {}
    if "min_profit_factor" in tol and c.get("profit_factor") is not None:
        out["profit_factor_ok"] = c["profit_factor"] > tol["min_profit_factor"]
    if "sharpe_tolerance" in tol and c.get("sharpe") is not None and k.get("sharpe") is not None:
        out["sharpe_not_much_worse"] = c["sharpe"] >= k["sharpe"] - tol["sharpe_tolerance"] - 1e-9
    # Climb-back time only counts against a version that does NOT make more money than the champion
    # (Kirsten, 2026-11-29: profit first; a longer climb back is fine when it ends higher).
    more_money = (c.get("total_return") is not None and k.get("total_return") is not None
                  and c["total_return"] > k["total_return"])
    if ("recovery_tolerance_days" in tol and c.get("recovery_days") is not None
            and k.get("recovery_days") is not None and not more_money):
        out["recovery_not_much_longer"] = c["recovery_days"] <= k["recovery_days"] + tol["recovery_tolerance_days"]
    return out


def save_champion(report: dict, version: str = "v1") -> str:
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    report = {**report, "champion": version, "saved_at": datetime.now(timezone.utc).isoformat()}
    path = SCORE_DIR / f"champion_{version}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    (SCORE_DIR / "champion.json").write_text(json.dumps(report, indent=2, default=str))
    return str(path)


def multi_start_verdict(gates: list[dict], margin: float, min_pass: int) -> dict:
    """Combine the gate from several replay start dates (IMPROVE.multi_start_offsets). Passed only if at least
    `min_pass` starts pass and the average delta over all starts is at least `margin`. A start that could not run
    counts as a fail."""
    n = len(gates)
    passed = sum(1 for g in gates if g.get("passed"))
    deltas = [float(g.get("delta") or 0.0) for g in gates]
    avg = round(sum(deltas) / n, 6) if n else 0.0
    return {"starts": n, "passed_starts": passed, "avg_delta": avg, "min_pass": min_pass,
            "passed": bool(n) and passed >= min(min_pass, n) and avg >= margin}

