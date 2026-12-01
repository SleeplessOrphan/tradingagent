"""Research: how much of the time is the champion's money actually at work? (aim A1)

Reads only the champion's saved replay (`trades.csv` and `equity.csv`); no backtest is run.
A trade counts as open from its entry day up to the day before its exit day, so a trade that
is closed on the day it is opened is never open. A trade with no exit date is still open.
The money tied up is entry price x quantity x 100 (the cost of the options bought).

    python -m research.idle_money [--dir scores/champion_backtest] [--out research/results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path("scores/champion_backtest")
DEFAULT_OUT = Path("research/results")
NAME = "idle_money"
FIRST_QUARTER = pd.Period("2024Q1")


def _quarter_label(p: pd.Period) -> str:
    return f"{p.year} Q{p.quarter}"


def _stats(days: pd.DataFrame) -> dict:
    # Plain means over trading days; an empty set of days gives zeros rather than NaN.
    if days.empty:
        return {"days": 0, "share_days_no_trade": 0.0, "avg_open_trades": 0.0, "avg_share_tied_up": 0.0}
    return {"days": int(len(days)),
            "share_days_no_trade": float((days["open"] == 0).mean()),
            "avg_open_trades": float(days["open"].mean()),
            "avg_share_tied_up": float(days["share"].mean())}


def analyse(trades: pd.DataFrame, equity: pd.DataFrame) -> dict:
    eq = equity.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.sort_values("date").drop_duplicates("date")
    t = trades.copy()
    t["entry"] = pd.to_datetime(t["entry_date"], errors="coerce")
    t["exit"] = pd.to_datetime(t["exit_date"], errors="coerce")
    t["cost"] = (pd.to_numeric(t["entry_price"], errors="coerce").fillna(0)
                 * pd.to_numeric(t["qty"], errors="coerce").fillna(0) * 100)
    t["pnl"] = pd.to_numeric(t["pnl"], errors="coerce").fillna(0)
    t = t.dropna(subset=["entry"])

    opens, tied = [], []
    for d in eq["date"]:
        live = t[(t["entry"] <= d) & (t["exit"].isna() | (t["exit"] > d))]
        opens.append(len(live))
        tied.append(float(live["cost"].sum()))
    days = pd.DataFrame({"date": eq["date"].values, "open": opens, "tied": tied,
                         "equity": pd.to_numeric(eq["equity"]).values})
    days["share"] = (days["tied"] / days["equity"].where(days["equity"] > 0)).fillna(0.0)
    days["quarter"] = days["date"].dt.to_period("Q")

    overall = _stats(days)
    if len(days):
        top = days.loc[days["open"].idxmax()]
        overall["busiest_day"] = {"date": top["date"].strftime("%Y-%m-%d"), "open_trades": int(top["open"])}
    else:
        overall["busiest_day"] = {"date": None, "open_trades": 0}

    t["entry_q"] = t["entry"].dt.to_period("Q")
    # Profit is booked in the quarter the trade closed; an unclosed trade counts where it opened.
    t["pnl_q"] = t["exit"].dt.to_period("Q").where(t["exit"].notna(), t["entry_q"])
    rows = []
    for q in sorted(days["quarter"].unique()):
        if q < FIRST_QUARTER:
            continue
        row = {"quarter": _quarter_label(q), **_stats(days[days["quarter"] == q])}
        row["trades_opened"] = int((t["entry_q"] == q).sum())
        row["pnl"] = float(t.loc[t["pnl_q"] == q, "pnl"].sum())
        rows.append(row)
    return {"overall": overall, "quarters": rows}


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render(res: dict) -> str:
    o, qs = res["overall"], res["quarters"]
    idle10 = round(o["share_days_no_trade"] * 10)
    lines = [
        "# How much of the time is the champion's money at work?",
        "",
        f"On {_pct(o['share_days_no_trade'])} of trading days the champion had no trade open, and on average "
        f"{_pct(o['avg_share_tied_up'])} of the account was tied up in trades. "
        "This shows how much of the money sits unused.",
        "",
        "An *open trade* is a trade that has been entered and not yet closed (it counts from its entry day up to the "
        "day before its exit day). Money is *tied up* when it has been spent on the options in open trades: "
        "entry price x quantity x 100, shown as a share of that day's account value.",
        "",
        "## Overall",
        "",
        f"- Trading days: {o['days']}",
        f"- Days with no open trade: {_pct(o['share_days_no_trade'])}",
        f"- Average open trades: {o['avg_open_trades']:.2f}",
        f"- Average share of the account tied up: {_pct(o['avg_share_tied_up'])}",
        f"- Busiest day: {o['busiest_day']['date']} with {o['busiest_day']['open_trades']} open trades",
        "",
        "## By quarter",
        "",
        "| Quarter | Trades opened | Avg open trades | Avg share tied up | Days with no trade | Profit or loss |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in qs:
        lines.append(f"| {r['quarter']} | {r['trades_opened']} | {r['avg_open_trades']:.2f} | "
                     f"{_pct(r['avg_share_tied_up'])} | {_pct(r['share_days_no_trade'])} | {r['pnl']:,.0f} |")
    lines += ["", "## What this means", "",
              f"On {idle10} days out of 10 the champion had no trade open, and on a typical day only "
              f"{_pct(o['avg_share_tied_up'])} of the account was at work. "
              "The rest sat in cash earning nothing from options, so a low result may come from too little "
              "money being used rather than from bad forecasts."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    src, out = Path(a.dir), Path(a.out)
    missing = [n for n in ("trades.csv", "equity.csv") if not (src / n).is_file()]
    if missing:
        print(f"Cannot build the idle money report: {' and '.join(missing)} not found in {src}. "
              "Nothing was written.")
        return
    res = analyse(pd.read_csv(src / "trades.csv"), pd.read_csv(src / "equity.csv"))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{NAME}.json").write_text(json.dumps(res, indent=2))
    (out / f"{NAME}.md").write_text(render(res))
    print(f"Wrote {out / (NAME + '.md')}")


if __name__ == "__main__":
    main()
