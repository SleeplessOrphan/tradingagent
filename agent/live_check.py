"""Check the champion's live paper trading against its own backtest over the same days.

The backtest is only useful if live trading behaves like it. This compares, on the dates both cover:
  - forecasts: same (date, symbol) -> how far apart P(up) is, and whether both point the same way;
  - signals:   did live and backtest both want to trade (P(up) beyond the strategy's thresholds)?
  - entries:   spreads opened live vs spreads the backtest opened on the same day and symbol;
  - prices:    live fill price vs the backtest's estimated entry price for matched trades;
  - returns:   live account return vs the backtest's equity return over the same dates.
Reads only committed files (logs/, scores/champion_backtest/, scores/champion.json).

    python -m agent.live_check        # prints the result as JSON
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from .config import LOG_DIR, SCORE_DIR, STRATEGY


def _csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, csv.Error):
        return pd.DataFrame()


def _r(x, n=4):
    return None if x is None or pd.isna(x) else round(float(x), n)


def build(log_dir: Path = LOG_DIR, score_dir: Path = SCORE_DIR) -> dict:
    champ = json.loads((score_dir / "champion.json").read_text()) if (score_dir / "champion.json").exists() else {}
    key = champ.get("model_key")
    strat = champ.get("strategy") or {}
    up = strat.get("up_threshold", STRATEGY.up_threshold)
    down = strat.get("down_threshold", STRATEGY.down_threshold)
    bt_dir = score_dir / "champion_backtest"
    bt_fc, bt_tr, bt_eq = _csv(bt_dir / "forecasts.csv"), _csv(bt_dir / "trades.csv"), _csv(bt_dir / "equity.csv")
    lv_fc, lv_tr, lv_bal = _csv(log_dir / "forecasts.csv"), _csv(log_dir / "trades.csv"), _csv(log_dir / "balances.csv")
    out: dict = {"champion": key, "thresholds": [down, up], "backtest_available": not bt_fc.empty,
                 "live_forecasts": len(lv_fc), "live_trade_rows": len(lv_tr), "live_balance_rows": len(lv_bal)}
    notes = []
    if lv_fc.empty and lv_tr.empty and lv_bal.empty:
        notes.append("no live paper trading logged yet")
    if bt_fc.empty:
        notes.append("no champion backtest saved yet (written after each improvement cycle)")

    # --- forecasts and signals on the same (date, symbol), live rows made by the champion only
    if not lv_fc.empty and not bt_fc.empty:
        lv = lv_fc.copy()
        if key and "model_key" in lv:
            by_champ = lv[lv["model_key"] == key]
            out["live_forecasts_by_champion"] = len(by_champ)
            lv = by_champ
        lv["date"] = pd.to_datetime(lv["date"]).dt.normalize()
        bt = bt_fc.copy()
        bt["date"] = pd.to_datetime(bt["date"]).dt.normalize()
        m = lv.merge(bt[["date", "symbol", "p_up"]], on=["date", "symbol"], suffixes=("_live", "_bt"))
        if len(m):
            sig = lambda p: (p >= up).astype(int) - (p <= down).astype(int)  # noqa: E731
            out["forecasts"] = {
                "matched": len(m),
                "mean_abs_diff": _r((m["p_up_live"] - m["p_up_bt"]).abs().mean()),
                "same_direction": _r(((m["p_up_live"] >= 0.5) == (m["p_up_bt"] >= 0.5)).mean(), 3),
                "same_signal": _r((sig(m["p_up_live"]) == sig(m["p_up_bt"])).mean(), 3),
                "live_signals": int((sig(m["p_up_live"]) != 0).sum()),
                "backtest_signals": int((sig(m["p_up_bt"]) != 0).sum()),
            }
        else:
            notes.append("live forecasts and the backtest do not share any dates yet")

    # --- entries: live opens vs backtest entries on the same day and symbol
    if not lv_tr.empty and "action" in lv_tr:
        opens = lv_tr[lv_tr["action"] == "open"].copy()
        fills = lv_tr[lv_tr["action"] == "filled"].copy()
        opens["day"] = pd.to_datetime(opens["run_at"]).dt.tz_localize(None).dt.normalize()
        out["live_opens"] = len(opens)
        out["live_fills"] = len(fills)
        if not bt_tr.empty and "entry_date" in bt_tr and len(opens):
            bt = bt_tr.copy()
            bt["day"] = pd.to_datetime(bt["entry_date"]).dt.normalize()
            first, last = opens["day"].min(), pd.to_datetime(bt["day"]).max()
            bt_same = bt[(bt["day"] >= first) & (bt["day"] <= last)]
            lv_same = opens[opens["day"] <= last]
            m = lv_same.merge(bt_same[["day", "symbol", "kind", "entry_price"]], on=["day", "symbol"],
                              suffixes=("_live", "_bt"))
            out["entries"] = {
                "live": len(lv_same), "backtest": len(bt_same), "matched": len(m),
                "same_kind": _r((m["kind_live"] == m["kind_bt"]).mean(), 3) if len(m) else None,
            }
            if len(m) and "price" in m:
                fill_px = m["price"].astype(float)
                out["entries"]["live_vs_backtest_price"] = _r((fill_px / m["entry_price"].astype(float)).mean(), 3)

    # --- returns over the same dates
    if not lv_bal.empty and "equity" in lv_bal and not bt_eq.empty:
        lb = lv_bal.dropna(subset=["equity"]).copy()
        lb["day"] = pd.to_datetime(lb["run_at"]).dt.tz_localize(None).dt.normalize()
        lb = lb.groupby("day")["equity"].last()
        be = bt_eq.copy()
        be["day"] = pd.to_datetime(be["date"]).dt.normalize()
        be = be.set_index("day")["equity"]
        common = lb.index.intersection(be.index)
        if len(common) >= 2:
            a, b = common.min(), common.max()
            out["returns"] = {"from": str(a.date()), "to": str(b.date()), "days": len(common),
                              "live": _r(lb[b] / lb[a] - 1), "backtest": _r(be[b] / be[a] - 1)}
            out["returns"]["gap"] = _r(out["returns"]["live"] - out["returns"]["backtest"])
        elif len(lb) >= 2:
            out["returns"] = {"live": _r(lb.iloc[-1] / lb.iloc[0] - 1), "backtest": None,
                              "from": str(lb.index[0].date()), "to": str(lb.index[-1].date()), "days": len(lb)}
            notes.append("live balances are newer than the saved backtest")

    out["notes"] = notes
    out["summary"] = {k: out.get(k) for k in ("forecasts", "entries", "returns")}
    out["status"] = "ok" if any(out["summary"].values()) else "waiting for data"
    return out


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, default=str))
