"""Research: how busy is each symbol's options market? (free Alpaca data, no AI)

For every symbol, looks at the calls the champion would buy (about 35 days to expiry, strikes around 2% above
today's price) and reports open interest (contracts held open), the last day's traded volume and the gap
between the buy and sell price (bid-ask spread, as a share of the option's price). A narrow gap and plenty of
open interest mean our orders fill close to the prices the backtest assumes.

    python -m agent.liquidity --symbols QQQ,AAPL,MSFT
Writes scores/liquidity.json.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from datetime import date, datetime, timedelta, timezone

import requests

from .config import SCORE_DIR

PAPER = "https://paper-api.alpaca.markets/v2"
DATA = "https://data.alpaca.markets"


def _h() -> dict:
    return {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}


def spot(sym: str) -> float:
    r = requests.get(f"{DATA}/v2/stocks/{sym}/bars", headers=_h(), timeout=30,
                     params={"timeframe": "1Day", "start": (date.today() - timedelta(days=12)).isoformat(),
                             "feed": "iex", "limit": 20})
    r.raise_for_status()
    return float(r.json()["bars"][-1]["c"])


def check(sym: str) -> dict:
    s = spot(sym)
    lo, hi = date.today() + timedelta(days=25), date.today() + timedelta(days=50)
    r = requests.get(f"{PAPER}/options/contracts", headers=_h(), timeout=30, params={
        "underlying_symbols": sym, "type": "call", "expiration_date_gte": lo.isoformat(),
        "expiration_date_lte": hi.isoformat(), "strike_price_gte": round(s * 0.99, 2),
        "strike_price_lte": round(s * 1.05, 2), "limit": 500})
    r.raise_for_status()
    cons = r.json().get("option_contracts") or []
    if not cons:
        return {"symbol": sym, "spot": s, "contracts": 0}
    snaps = {}
    occs = [c["symbol"] for c in cons]
    for i in range(0, len(occs), 100):
        q = requests.get(f"{DATA}/v1beta1/options/snapshots", headers=_h(), timeout=30,
                         params={"symbols": ",".join(occs[i:i + 100]), "feed": "indicative"})
        if q.ok:
            snaps.update(q.json().get("snapshots") or {})
    oi = [int(c.get("open_interest") or 0) for c in cons]
    gaps, vols = [], []
    for o in occs:
        sn = snaps.get(o) or {}
        qt = sn.get("latestQuote") or {}
        b, a = float(qt.get("bp") or 0), float(qt.get("ap") or 0)
        if b > 0 and a >= b:
            gaps.append((a - b) / ((a + b) / 2))
        vols.append(int((sn.get("dailyBar") or {}).get("v") or 0))
    # the contract nearest the champion's pick: ~2% above spot, expiry nearest 35 days
    target = date.today() + timedelta(days=35)
    best = min(cons, key=lambda c: (abs((date.fromisoformat(c["expiration_date"]) - target).days),
                                    abs(float(c["strike_price"]) - s * 1.02)))
    bs = snaps.get(best["symbol"]) or {}
    bq = bs.get("latestQuote") or {}
    return {"symbol": sym, "spot": round(s, 2), "contracts": len(cons),
            "median_open_interest": int(statistics.median(oi)), "total_open_interest": int(sum(oi)),
            "median_day_volume": int(statistics.median(vols)) if vols else None, "total_day_volume": int(sum(vols)),
            "median_gap_pct": round(100 * statistics.median(gaps), 2) if gaps else None,
            "pick": {"contract": best["symbol"], "open_interest": int(best.get("open_interest") or 0),
                     "bid": bq.get("bp"), "ask": bq.get("ap"), "day_volume": (bs.get("dailyBar") or {}).get("v")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", required=True)
    a = ap.parse_args(argv)
    out = []
    for sym in a.symbols.split(","):
        try:
            out.append(check(sym.strip()))
        except Exception as e:  # keep going: one bad symbol must not lose the rest
            out.append({"symbol": sym, "error": f"{type(e).__name__}: {e}"[:300]})
        print(json.dumps(out[-1]))
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (SCORE_DIR / "liquidity.json").write_text(json.dumps(
        {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "results": out}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
