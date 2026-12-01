"""Research: the fair with-and-without test for any signal (aim A3).

Trade the current champion twice from each of the 5 start dates of research/multi_start.py: plain, and with an
overlay (agent.overlays.Overlay interface) that carries the signal. Then give a plain-English verdict. Each new
signal study only has to supply `make_overlay`, a function that returns a fresh overlay.

    from research.signal_test import compare
    compare(lambda: MySignal(), "my_signal", source="auto")
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

from agent.config import BACKTEST, IMPROVE, ROOT, SCORE_DIR, TRAIN_UNIVERSE, WATCHLIST
from agent.version_pack import REAL_SHARE, real_share
from research.multi_start import FIRST_REAL_DAY, START_DATES

OUT_DIR = ROOT / "research" / "results"
MIN_CHANGED = 5     # fewer changed trades than this tells us nothing about the signal


def champion_file() -> tuple[str, str]:
    """(version id, challenger file stem) of the champion in scores/champion.json."""
    from agent import regimes
    key = json.loads((SCORE_DIR / "champion.json").read_text()).get("model_key")
    for vid, (_, stem) in regimes.VERSIONS.items():
        if stem == key:
            return vid, stem
    raise ValueError(f"the champion ({key}) is not in agent.regimes.VERSIONS")


def decide(rows: list[dict]) -> dict:
    """keep / drop / needs more data. Drop is checked first, so a bad signal is dropped even on estimated prices."""
    n = len(rows)
    wins = sum(1 for r in rows if r["signal_return"] > r["plain_return"])   # a tie is not a win
    avg_plain = sum(r["plain_return"] for r in rows) / n
    avg_sig = sum(r["signal_return"] for r in rows) / n
    shares = [r.get(k) for r in rows for k in ("plain_real_share", "signal_real_share")]
    real = all(s is not None and s >= REAL_SHARE - 1e-9 for s in shares)
    changed = sum(r.get("trades_changed") or 0 for r in rows)
    base = f"The signal version won from {wins} of {n} start dates"
    if wins <= 1:
        return {"verdict": "drop", "reason": f"{base} (it needs at least 3 to be kept), so it is not helping."}
    if avg_sig < avg_plain:
        return {"verdict": "drop", "reason": f"{base}, but its average return is lower than the plain champion's."}
    if not real:
        return {"verdict": "needs more data",
                "reason": f"{base}, but at least one run had fewer than 90% of its trades priced from real option "
                          "prices, so it cannot count as real and cannot be kept yet."}
    if changed < MIN_CHANGED:
        return {"verdict": "needs more data",
                "reason": f"The signal changed only {changed} trades in total (fewer than {MIN_CHANGED}), too few to judge."}
    if wins >= 3 and avg_sig > avg_plain:
        return {"verdict": "keep", "reason": f"{base}, its average return is higher, and every run used real option prices."}
    return {"verdict": "needs more data", "reason": f"{base}: not enough to keep it, but not bad enough to drop it."}


def _one(cls, prices: dict, years: float, overlay, strategy=None) -> dict:
    """One backtest in this process, set up the same way as agent.regimes.run_one."""
    from agent.backtest import run_backtest
    bt = replace(BACKTEST, years=years)
    more = list(getattr(overlay, "trade_extra", ())) if overlay else []
    trade = {s: prices[s] for s in list(WATCHLIST) + more if s in prices}
    extra = {s: df for s, df in prices.items() if s not in trade}
    return run_backtest(trade, model_factory=cls, bt=bt, train_prices=extra, overlay=overlay, strategy=strategy)


def _keys(res: dict) -> set:
    tr = res["_trades"]
    return {(str(t.entry_date), t.symbol, t.kind) for t in tr.itertuples()} if len(tr) else set()


def _share(r: dict) -> float | None:
    s = real_share(r)
    return None if s is None else round(s, 4)


def _row(start: str, plain: dict, sig: dict) -> dict:
    return {"start": plain["period"][0] or start, "plain_return": plain["full"]["total_return"],
            "signal_return": sig["full"]["total_return"], "spy_return": plain.get("spy_return"),
            "plain_dip": plain["full"]["max_drawdown"], "signal_dip": sig["full"]["max_drawdown"],
            "plain_trades": plain["full"]["trades"], "signal_trades": sig["full"]["trades"],
            "plain_real_share": _share(plain), "signal_real_share": _share(sig),
            "trades_changed": len(_keys(plain) ^ _keys(sig))}


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def report(name: str, verdict: dict, rows: list[dict]) -> str:
    n = len(rows)
    wins = sum(1 for r in rows if r["signal_return"] > r["plain_return"])

    def avg(k):
        return sum(r[k] for r in rows) / n

    out = [f"# Signal test: {name}", "",
           f"The verdict for {name} is {verdict['verdict']}. With the signal the champion averaged {_pct(avg('signal_return'))} "
           f"against {_pct(avg('plain_return'))} without it, ahead from {wins} of {n} start dates.", "",
           "| Start date | Return without | Return with | S&P 500 | Worst dip without | Worst dip with | Trades without | "
           "Trades with | Real-priced without | Real-priced with |", "|" + " --- |" * 10]
    for r in rows:
        out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | {_pct(r['spy_return'])} | "
                   f"{_pct(r['plain_dip'])} | {_pct(r['signal_dip'])} | {r['plain_trades']} | {r['signal_trades']} | "
                   f"{_pct(r['plain_real_share'])} | {_pct(r['signal_real_share'])} |")
    out += ["", "## What this means", "",
            f"{verdict['reason']} A signal is kept only if it wins from at least 3 of the 5 start dates, its average is higher, "
            "and every run priced at least 90% of its trades from real option prices."]
    return "\n".join(out) + "\n"


def compare(make_overlay, name: str, source: str = "auto", years: float | None = None, out: Path | None = None) -> dict:
    """Run the champion with and without the overlay from the 5 start dates; write <out> (.json) and the .md beside it."""
    from agent.data import load_prices
    from agent.improve.loop import real_years
    from agent.models.challengers import load_file
    from agent.regimes import CHALLENGERS

    out = Path(out) if out else OUT_DIR / f"{name}.json"
    vid, stem = champion_file()
    strategy = None
    if source == "synthetic":
        # Made-up prices have no pattern, so the champion's filters leave it with almost no trades and nothing
        # for a signal to change. The offline demo uses the simple baseline model, trading on any lean, so the
        # plumbing can be checked.
        from agent.model import ForecastModel
        from agent.strategy import for_model
        cls = ForecastModel
        strategy = replace(for_model(cls), up_threshold=0.5, down_threshold=0.5)
    else:
        cls = load_file(CHALLENGERS / f"{stem}.py", stem)
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    if not years:   # begin on the first real-price day, as multi_start does
        rough = round((date.today() - FIRST_REAL_DAY).days / 365.25, 4)
        prices = load_prices(universe, years=rough + BACKTEST.warmup_years, source=source)
        years = real_years(prices) or rough
    else:
        prices = load_prices(universe, years=years + BACKTEST.warmup_years, source=source)
    rows = []
    for start, off in zip(START_DATES, IMPROVE.multi_start_offsets):
        y = round(years - off / 252, 4)
        plain = _one(cls, prices, y, None, strategy)
        sig = _one(cls, prices, y, make_overlay(), strategy)   # a fresh overlay each run: they keep state between days
        rows.append(_row(start, plain, sig))
    verdict = decide(rows)
    # Saved so the verdicts page can show which champion this verdict was measured against.
    res = {"name": name, "verdict": verdict["verdict"], "reason": verdict["reason"], "rows": rows,
           "champion_version": vid, "champion_model_key": stem,
           "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    out.with_suffix(".md").write_text(report(name, verdict, rows))
    return res


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="With-and-without test of a signal overlay (name from agent.overlays.make)")
    ap.add_argument("overlay", help="overlay name known to agent.overlays.make")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    from agent.overlays import make
    res = compare(lambda: make(a.overlay), a.overlay, a.source, a.years)
    print(res["verdict"], "-", res["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
