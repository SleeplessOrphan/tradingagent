"""Real prices vs the backtest's price model (robustness point 1).

Every backtest result depends on how the backtest prices options: Black-Scholes with
implied vol = 20-day realised vol x BACKTEST.iv_multiplier (floor BACKTEST.iv_floor), plus
BACKTEST.slippage_pct paid on entry and on exit. This file checks that model against Alpaca.

Live runs write logs/fills.csv (per account):
  - "quote":      every option price looked up for a possible entry (traded or not), with the price the
                  backtest model would have assumed for the same option on the same day;
  - "open_fill":  the real fill price of an entry;
  - "close":      the quote and model value when a close is sent;
  - "close_fill": the real fill price of a close.

`python -m agent.fills` (nightly) pairs them up and writes scores/fills.json:
  - implied vol / realised vol (what iv_multiplier should be, from every quote);
  - real fill vs quote mid (what slippage_pct should be, from real fills);
  - real fill vs the backtest's assumed price (how optimistic or pessimistic the backtest is).
It only SUGGESTS new settings. Changing BACKTEST moves every score, so it is applied by hand once there
are enough fills (MIN_FILLS). No AI calls.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import log
from .config import BACKTEST, LOG_DIR, SCORE_DIR, BacktestParams

OUT = SCORE_DIR / "fills.json"
MIN_FILLS = 10       # real fills needed before a slippage suggestion is trusted
MIN_QUOTES = 20      # quotes needed before an implied-vol suggestion is trusted


def realised_vol20(df: pd.DataFrame | None) -> float | None:
    """20-day realised vol from daily closes, exactly as the model's vol_20 feature (log returns, annualised)."""
    if df is None or "close" not in df or len(df) < 21:
        return None
    r = np.log(df["close"].astype(float)).diff().dropna().tail(20)
    v = float(r.std() * math.sqrt(252))
    return v if np.isfinite(v) and v > 0 else None


def model_value(structure: str, kind: str, spot: float, long_k: float, short_k: float, days: int, vol20: float | None,
                bt: BacktestParams = BACKTEST) -> float:
    """Per-share mid value the backtest would give this option or spread."""
    from .backtest import _iv, _vertical

    vol = _iv(vol20 if vol20 is not None else float("nan"), bt)
    return _vertical(spot, long_k, short_k, structure, max(days, 0) / 365.0, bt.risk_free_rate, vol, kind)


def model_entry_price(structure: str, mid: float, bt: BacktestParams = BACKTEST) -> float:
    """The backtest's entry price: pays slippage on a debit, receives less on a credit."""
    return mid * (1 - bt.slippage_pct) if structure == "credit" else mid * (1 + bt.slippage_pct)


def _days(expiry, today: date) -> int:
    try:
        return (pd.Timestamp(expiry).date() - today).days
    except Exception:
        return 0


def record_quote(q, spot: float, prices_df, symbol: str, kind: str, today: date, traded: bool = False,
                 limit: float | None = None, spread_id: str = "", qty: int | None = None, model_key: str = "") -> None:
    """Log a live option quote next to the backtest model's price for the same option. Never raises."""
    try:
        vol20 = realised_vol20(prices_df)
        dte = _days(q.expiry, today)
        mm = model_value(q.structure, kind, float(spot), float(q.long_strike), float(q.short_strike), dte, vol20)
        log.append("fills", {
            "event": "quote", "spread_id": spread_id, "symbol": symbol, "structure": q.structure, "kind": kind,
            "long_symbol": q.long_symbol, "short_symbol": q.short_symbol, "long_strike": q.long_strike,
            "short_strike": q.short_strike, "expiry": str(q.expiry), "dte": dte, "spot": round(float(spot), 4),
            "vol20": None if vol20 is None else round(vol20, 4), "quote_mid": round(float(q.mid), 4),
            "quote_natural": round(float(q.natural), 4), "limit": limit, "model_mid": round(mm, 4),
            "model_price": round(model_entry_price(q.structure, mm), 4), "traded": int(bool(traded)),
            "qty": qty, "model_key": model_key})
    except Exception as exc:
        try:
            log.event(f"fills log (quote) failed: {exc!r}", "warn")
        except Exception:
            pass


def record_fill(s, event: str, fill: float | None, quote_mid: float | None = None, spot: float | None = None,
                prices_df=None, today: date | None = None) -> None:
    """Log a real fill ("open_fill" / "close_fill") or a close request ("close"). Never raises."""
    try:
        row = {"event": event, "spread_id": s.id, "symbol": s.symbol, "structure": s.structure, "kind": s.kind,
               "long_symbol": s.long_symbol, "short_symbol": s.short_symbol, "long_strike": s.long_strike,
               "short_strike": s.short_strike, "expiry": s.expiry, "fill": fill, "qty": s.qty,
               "quote_mid": quote_mid, "model_key": s.model_key}
        if spot is not None:
            today = today or date.today()
            vol20 = realised_vol20(prices_df)
            dte = _days(s.expiry, today)
            mm = model_value(s.structure, s.kind, float(spot), s.long_strike, s.short_strike, dte, vol20)
            row.update(spot=round(float(spot), 4), dte=dte, vol20=None if vol20 is None else round(vol20, 4),
                       model_mid=round(mm, 4))
        log.append("fills", row)
    except Exception as exc:
        try:
            log.event(f"fills log ({event}) failed: {exc!r}", "warn")
        except Exception:
            pass


# ---------------------------------------------------------------- analysis

def implied_multiplier(row: dict, bt: BacktestParams = BACKTEST) -> float | None:
    """The iv_multiplier that would make the backtest's mid equal the real quote mid for this option."""
    from scipy.optimize import brentq

    try:
        mid, vol20 = float(row["quote_mid"]), float(row["vol20"])
        spot, lk, sk, dte = float(row["spot"]), float(row["long_strike"]), float(row["short_strike"]), int(float(row["dte"]))
    except (TypeError, ValueError, KeyError):
        return None
    if not (mid > 0 and vol20 > 0 and spot > 0 and dte > 0):
        return None
    st, kind = row.get("structure") or "single", row.get("kind") or "call"
    from .backtest import _vertical

    def f(m):
        return _vertical(spot, lk, sk, st, dte / 365.0, bt.risk_free_rate, vol20 * m, kind) - mid
    try:
        lo, hi = f(0.2), f(6.0)
        if lo * hi > 0:
            return None   # a spread's value is not always monotonic in vol: skip ones with no clean answer
        return float(brentq(f, 0.2, 6.0, xtol=1e-4))
    except Exception:
        return None


def _rows(path: Path) -> list[dict]:
    try:
        with path.open() as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def analyse(rows: list[dict], bt: BacktestParams = BACKTEST) -> dict:
    quotes = [r for r in rows if r.get("event") == "quote"]
    mults = [m for m in (implied_multiplier(r, bt) for r in quotes) if m is not None]
    # entries: the quote row of a traded spread + its open_fill row
    q_by_id = {r["spread_id"]: r for r in quotes if r.get("spread_id")}
    entries = []
    for r in rows:
        if r.get("event") != "open_fill" or r.get("spread_id") not in q_by_id:
            continue
        q, fill = q_by_id[r["spread_id"]], _f(r.get("fill"))
        mid, model = _f(q.get("quote_mid")), _f(q.get("model_price"))
        if not fill or not mid:
            continue
        credit = q.get("structure") == "credit"
        # slippage as the backtest defines it: share of the mid lost to the market
        slip = (mid - fill) / mid if credit else (fill - mid) / mid
        entries.append({"symbol": q.get("symbol"), "date": (r.get("run_at") or "")[:10], "fill": fill, "mid": mid,
                        "model_price": model, "slippage": slip,
                        "fill_vs_model": (fill / model) if model else None})
    closes_req = {r["spread_id"]: r for r in rows if r.get("event") == "close" and r.get("spread_id")}
    exits = []
    for r in rows:
        if r.get("event") != "close_fill" or r.get("spread_id") not in closes_req:
            continue
        c, fill = closes_req[r["spread_id"]], _f(r.get("fill"))
        mid = _f(c.get("quote_mid"))
        if fill is None or not mid:
            continue
        credit = c.get("structure") == "credit"
        exits.append({"symbol": c.get("symbol"), "date": (r.get("run_at") or "")[:10], "fill": fill, "mid": mid,
                      "slippage": (fill - mid) / mid if credit else (mid - fill) / mid})
    slips = [e["slippage"] for e in entries] + [e["slippage"] for e in exits]
    ratio = [e["fill_vs_model"] for e in entries if e["fill_vs_model"]]
    out = {
        "now": {"iv_multiplier": bt.iv_multiplier, "iv_floor": bt.iv_floor, "slippage_pct": bt.slippage_pct},
        "quotes": len(quotes), "entries_filled": len(entries), "exits_filled": len(exits),
        "implied_multiplier": None, "real_slippage": None, "entry_fill_vs_backtest": None,
        "suggested": {}, "recent_entries": entries[-10:], "recent_exits": exits[-10:],
    }
    if mults:
        out["implied_multiplier"] = {"median": round(float(np.median(mults)), 3), "n": len(mults),
                                     "p25": round(float(np.percentile(mults, 25)), 3),
                                     "p75": round(float(np.percentile(mults, 75)), 3)}
    if slips:
        out["real_slippage"] = {"median": round(float(np.median(slips)), 4), "mean": round(float(np.mean(slips)), 4),
                                "n": len(slips)}
    if ratio:
        out["entry_fill_vs_backtest"] = {"median": round(float(np.median(ratio)), 3), "n": len(ratio)}
    if mults and len(mults) >= MIN_QUOTES:
        out["suggested"]["iv_multiplier"] = round(float(np.median(mults)), 2)
    if slips and len(slips) >= MIN_FILLS:
        # never suggest less than zero slippage: a lucky fill is not a reason to make the backtest kinder
        out["suggested"]["slippage_pct"] = round(max(float(np.median(slips)), 0.0), 3)
    out["verdict"] = verdict(out)
    return out


def verdict(a: dict) -> str:
    parts = []
    im = a.get("implied_multiplier")
    if im:
        m, now = im["median"], a["now"]["iv_multiplier"]
        how = ("about right" if abs(m - now) <= 0.1 else
               ("too CHEAP: real options cost more than the backtest assumes, so results look too good"
                if m > now else "too expensive: real options cost less, so results look too cautious"))
        parts.append(f"Option prices: from {im['n']} real quotes, real implied vol is {m:.2f}x recent movement; "
                     f"the backtest assumes {now:.2f}x, so its option prices are {how}.")
    else:
        parts.append("Option prices: no real quotes logged yet.")
    rs = a.get("real_slippage")
    if rs:
        s, now = rs["median"], a["now"]["slippage_pct"]
        how = ("about right" if abs(s - now) <= 0.01 else
               ("too low: real trading loses more to the bid-ask gap than the backtest assumes" if s > now
                else "cautious: real fills are better than the backtest assumes"))
        parts.append(f"Fills: from {rs['n']} real fills, we lose {s:.1%} of the mid price per fill; the backtest "
                     f"assumes {now:.1%}, which is {how}.")
    else:
        parts.append("Fills: no real fills yet.")
    need = []
    if (im or {}).get("n", 0) < MIN_QUOTES:
        need.append(f"{MIN_QUOTES - (im or {}).get('n', 0)} more quotes")
    if (rs or {}).get("n", 0) < MIN_FILLS:
        need.append(f"{MIN_FILLS - (rs or {}).get('n', 0)} more fills")
    if need:
        parts.append("Needs " + " and ".join(need) + " before suggesting new settings.")
    elif a.get("suggested"):
        parts.append("Suggested backtest settings: " + ", ".join(f"{k} = {v}" for k, v in a["suggested"].items()) + ".")
    return " ".join(parts)


def build(log_dirs: dict[str, Path] | None = None, bt: BacktestParams = BACKTEST) -> dict:
    log_dirs = log_dirs or {"account1": LOG_DIR, "account2": LOG_DIR / "account2", "account3": LOG_DIR / "account3"}
    rows = []
    for d in log_dirs.values():
        rows += _rows(d / "fills.csv")   # every account trades the same options: pool them
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "backtest": asdict(bt)}
    out.update(analyse(rows, bt))
    return out


def main(argv=None) -> int:
    res = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
