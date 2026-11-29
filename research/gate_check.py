"""Run the official promotion check on a challenger file WITHOUT promoting it (research).

Same evaluation and gate as the improvement loop: the challenger and the current champion are replayed from each
of IMPROVE.multi_start_offsets (trading days after the first real-price day), each start is gated with the loop's
real-price rules (scoring.gate with min_real_share), and scoring.multi_start_verdict combines them (pass from at
least 3 of 5 starts AND average lead >= gate_margin). Nothing is written to scores/champion.json.

    python -m research.gate_check agent/models/challengers/c900_v9_crash_search_skip.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from agent import scoring
from agent.config import BACKTEST, IMPROVE, ROOT, TRAIN_UNIVERSE, WATCHLIST
from agent.improve.history import Paths
from agent.improve.loop import current_champion, real_years, run_evaluation

OUT = ROOT / "research" / "results"


def check(code_file: Path, source: str = "auto") -> dict:
    from agent.data import load_prices
    from agent.events import prefetch_earnings

    import os
    if os.environ.get("AGENT_OPTION_CACHE_ONLY") == "1":    # never download option prices from here
        import agent.real_options as ro
        ro.fill_wanted = lambda wanted, bt=None, **kw: {"asked": len(wanted), "error": "cache only (gate_check)"}
    paths = Paths()
    champ_key, champ_file = current_champion(paths)
    key = code_file.stem
    prices = load_prices(tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE)),
                         years=BACKTEST.years + BACKTEST.warmup_years, source=source)
    prefetch_earnings(list(prices))
    y0 = real_years(prices)
    starts = []
    with tempfile.TemporaryDirectory() as tmp:
        pf = Path(tmp) / "prices.pkl"
        pf.write_bytes(pickle.dumps(prices))
        for off in IMPROVE.multi_start_offsets:
            y = round(y0 - off / 252, 4)
            ev = run_evaluation(code_file, key, champ_key, pf, Path(tmp) / f"s{off}", y, champ_file)
            if ev.get("error") or ev.get("failed_check"):
                starts.append({"offset": off, "passed": False, "delta": 0.0,
                               "error": str(ev.get("error") or ev.get("failed_check"))[:500]})
                continue
            g = scoring.gate(ev["challenger"], ev["champion"], IMPROVE.gate_margin, IMPROVE.min_windows_won,
                             IMPROVE.holdout_tolerance, IMPROVE.drawdown_tolerance, IMPROVE.window_tolerance,
                             None, IMPROVE.min_real_share if IMPROVE.promote_on_real_prices_only else None,
                             () if IMPROVE.window_blocks else ("no_window_much_worse",))
            if off == 0:     # the record a promotion would save (scores/champion.json), for a hand-promotion PR
                OUT.mkdir(parents=True, exist_ok=True)
                rep = {**ev["challenger"], "model_key": key}
                (OUT / f"champion_record_{key}.json").write_text(json.dumps(rep, indent=2, default=str))
            c, h = ev["challenger"]["full"], ev["champion"]["full"]
            starts.append({"offset": off, "years": y, "passed": bool(g["passed"]), "delta": g.get("delta"),
                           "failed": [k for k, ok in g["checks"].items() if not ok],
                           "challenger": {k: c.get(k) for k in ("total_return", "max_drawdown", "trades", "win_rate")},
                           "champion": {k: h.get(k) for k in ("total_return", "max_drawdown", "trades", "win_rate")},
                           "challenger_pricing": ev["challenger"].get("pricing"),
                           "champion_pricing": ev["champion"].get("pricing"),
                           "windows_won": g.get("windows_won"), "checks": g["checks"],
                           "challenger_windows": [w.get("total_return") for w in ev["challenger"].get("windows", [])],
                           "champion_windows": [w.get("total_return") for w in ev["champion"].get("windows", [])],
                           "period": ev["challenger"].get("period")})
            print(json.dumps(starts[-1], default=str)[:600], flush=True)
    v = scoring.multi_start_verdict(starts, IMPROVE.gate_margin, IMPROVE.multi_start_min_pass)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "challenger": key,
           "champion": champ_key, "verdict": v, "starts": starts}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"gate_check_{key}.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--source", default="auto")
    a = ap.parse_args(argv)
    out = check(a.file, a.source)
    print("VERDICT", json.dumps(out["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
