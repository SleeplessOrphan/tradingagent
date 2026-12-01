"""World markets before the US opens (Kirsten, 1 Dec 2026: "how about looking at other trading zones such as UK,
Europe, far East?").

Alpaca only trades US-listed shares and funds, so we can't trade Tokyo, Hong Kong, London or Frankfurt directly.
This study asks two things instead.

1. A signal. Japan and Hong Kong finish their day before New York opens, and Europe is half-way through its day.
   Does an overnight fall or rise there tell us anything about the US day or week that is NOT already in the US
   opening price? And did the current version's (v14's) trades do worse when they were opened after a big
   overnight fall in Asia?
2. A route. US-listed funds that hold those markets (EWJ Japan, FXI China, EWU UK, VGK Europe, EWG Germany) have
   options. Kirsten's rule: only names whose options are as cheap to trade as AAPL/MSFT or cheaper. Today's
   bid/ask gaps are compared side by side.

Timing, so nothing peeks ahead (all times New York):
  - Japan (Nikkei 225) closes at 1:30 am, Hong Kong (Hang Seng) at 4 am: their day t is known before the 9:30 open.
  - Europe opens at 3 am and closes at 11:30 am, after our 9:45 trades, so only its opening gap is used
    ("Europe at the open"); its whole day is shown separately as a look-back, never as a signal.
  - Asia's day mostly reacts to the previous US day, so a "surprise" is also tested: Asia's move minus what the
    previous US day would have predicted (fitted on earlier days only).
US outcomes: the US opening gap (already priced in by 9:30, so we can't earn it), the open-to-close move (what a
trade placed after the open can catch), and open to the close 5 days later.

Measured on Jan 2024 onwards only (the real option price period). Index prices come from Yahoo Finance (no key).

Run:  python -m research.world_markets
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).parent / "results"
SCORES = Path(__file__).resolve().parents[1] / "scores" / "champion_backtest"
FIRST_DAY = pd.Timestamp("2024-01-01")
FETCH_FROM = "2023-01-01"
ASIA = {"^N225": "Japan (Nikkei 225)", "^HSI": "Hong Kong (Hang Seng)"}
EUROPE = {"^FTSE": "UK (FTSE 100)", "^STOXX50E": "Europe (Euro Stoxx 50)", "^GDAXI": "Germany (DAX)"}
US = ("SPY", "QQQ")
FUNDS = {"EWJ": "Japan", "FXI": "China / Hong Kong", "EWU": "UK", "VGK": "Europe", "EWG": "Germany"}
YARDSTICK = ("AAPL", "MSFT", "SPY", "QQQ")
BIG = 0.015          # a "big" overnight move: 1.5% or more
FIT_DAYS = 250       # past days used to fit "what yesterday's US day predicts"


def _download(symbols, start=FETCH_FROM) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    raw = yf.download(list(symbols), start=start, auto_adjust=True, progress=False, group_by="ticker", threads=False)
    out = {}
    for s in symbols:
        try:
            df = raw[s][["Open", "Close"]].dropna()
        except Exception:
            continue
        idx = pd.DatetimeIndex(df.index)
        df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        df.columns = ["open", "close"]
        if len(df) > 50:
            out[s] = df[~df.index.duplicated(keep="last")]
    return out


def _r(x, n=4):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


def build_table(px: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per US trading day t: signals known before 9:30 on t, and US outcomes from t."""
    spy = px["SPY"]
    days = spy.index
    t = pd.DataFrame(index=days)
    for s in US:
        if s not in px:
            continue
        d = px[s].reindex(days)
        pc = d["close"].shift(1)
        t[f"{s}_prev"] = pc / d["close"].shift(2) - 1                      # the previous US day
        t[f"{s}_gap"] = d["open"] / pc - 1                                 # priced in by 9:30
        t[f"{s}_oc"] = d["close"] / d["open"] - 1                          # catchable after the open
        t[f"{s}_5d"] = d["close"].shift(-4) / d["open"] - 1                # open to the close 5 days later
    asia_cols = []
    for s in ASIA:
        if s not in px:
            continue
        c = px[s]["close"]
        ret = c / c.shift(1) - 1                                           # on Asia's own calendar
        t[s] = ret.reindex(days)                                           # Asia's day t ends before the US opens
        asia_cols.append(s)
    t["asia"] = t[asia_cols].mean(axis=1, skipna=True) if asia_cols else np.nan
    eu_cols = []
    for s in EUROPE:
        if s not in px:
            continue
        d = px[s]
        gap = (d["open"] / d["close"].shift(1) - 1).reindex(days)
        # Yahoo sometimes stores Europe's open as the previous close; a zero gap then means "not known"
        t[s + "_gap"] = gap.where(gap.abs() > 1e-6)
        t[s + "_day"] = (d["close"] / d["close"].shift(1) - 1).reindex(days)   # look-back only
        eu_cols.append(s)
    t["europe_gap"] = t[[s + "_gap" for s in eu_cols]].mean(axis=1, skipna=True) if eu_cols else np.nan
    t["europe_day"] = t[[s + "_day" for s in eu_cols]].mean(axis=1, skipna=True) if eu_cols else np.nan
    # Asia "surprise": its move minus what the previous US day predicted, fitted on earlier days only
    beta = []
    for i in range(len(t)):
        w = t.iloc[max(0, i - FIT_DAYS):i][["asia", "SPY_prev"]].dropna()
        if len(w) < 60:
            beta.append(np.nan)
            continue
        x, y = w["SPY_prev"].values, w["asia"].values
        beta.append(float(np.cov(x, y)[0, 1] / np.var(x, ddof=1)))
    t["asia_beta"] = beta
    t["asia_surprise"] = t["asia"] - t["asia_beta"] * t["SPY_prev"]
    return t


def _corr(x: pd.Series, y: pd.Series) -> dict:
    d = pd.concat([x, y], axis=1).dropna()
    n = len(d)
    if n < 30:
        return {"n": n, "corr": None, "t": None}
    c = float(d.iloc[:, 0].corr(d.iloc[:, 1]))
    tt = c * math.sqrt((n - 2) / max(1e-12, 1 - c * c))
    same = float((np.sign(d.iloc[:, 0]) == np.sign(d.iloc[:, 1])).mean())
    return {"n": n, "corr": _r(c, 3), "t": _r(tt, 2), "same_direction": _r(same, 3)}


def _resid(y: pd.Series, x: pd.Series) -> pd.Series:
    """y with the straight-line pull of x taken out (fitted on the same days)."""
    d = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(d) < 30:
        return pd.Series(dtype=float)
    b = float(np.cov(d["x"], d["y"])[0, 1] / np.var(d["x"], ddof=1))
    return d["y"] - d["y"].mean() - b * (d["x"] - d["x"].mean())


def _halves(x: pd.Series, y: pd.Series) -> list[dict]:
    d = pd.concat([x, y], axis=1).dropna()
    out = []
    for (yr, h), g in d.groupby([d.index.year, (d.index.month > 6).astype(int)]):
        if len(g) >= 30:
            out.append({"half": f"{yr} {'H2' if h else 'H1'}", "n": len(g), "corr": _r(g.iloc[:, 0].corr(g.iloc[:, 1]), 3)})
    return out


def buckets(sig: pd.Series, y: pd.Series) -> list[dict]:
    d = pd.concat([sig.rename("s"), y.rename("y")], axis=1).dropna()
    edges = [("big fall (1.5%+)", d["s"] <= -BIG), ("fall", (d["s"] > -BIG) & (d["s"] < -0.003)),
             ("flat", d["s"].abs() <= 0.003), ("rise", (d["s"] > 0.003) & (d["s"] < BIG)), ("big rise (1.5%+)", d["s"] >= BIG)]
    return [{"bucket": k, "days": int(m.sum()), "avg": _r(d.loc[m, "y"].mean()), "up_share": _r((d.loc[m, "y"] > 0).mean(), 3)}
            for k, m in edges]


def signal_tests(t: pd.DataFrame) -> dict:
    t = t[t.index >= FIRST_DAY]
    out = {}
    if "SPY_gap" in t:   # the baseline: does the US opening gap on its own predict the rest of the day?
        out["us_gap_itself"] = {"SPY_oc": _corr(t["SPY_gap"], t["SPY_oc"]), "SPY_5d": _corr(t["SPY_gap"], t["SPY_5d"]),
                                "halves_SPY_oc": _halves(t["SPY_gap"], t["SPY_oc"])}
    for sig in ("asia", "asia_surprise", "^N225", "^HSI", "europe_gap", "europe_day"):
        if sig not in t or t[sig].notna().sum() < 30:
            continue
        row = {}
        for s in US:
            for y in ("gap", "oc", "5d"):
                col = f"{s}_{y}"
                if col in t:
                    row[col] = _corr(t[sig], t[col])
        row["halves_SPY_oc"] = _halves(t[sig], t["SPY_oc"])
        # does it add anything beyond the US opening gap itself? (what's left after the gap's own pull is removed)
        row["beyond_us_gap"] = _corr(_resid(t[sig], t["SPY_gap"]), _resid(t["SPY_oc"], t["SPY_gap"]))
        # without the April 2025 tariff crash (2 Apr to 30 Apr 2025), which can drive a whole result on its own
        calm = (t.index < "2025-04-02") | (t.index > "2025-04-30")
        row["without_apr_2025"] = _corr(t[sig][calm], t["SPY_oc"][calm])
        row["buckets_SPY_oc"] = buckets(t[sig], t["SPY_oc"])
        row["buckets_SPY_5d"] = buckets(t[sig], t["SPY_5d"])
        out[sig] = row
    return out


def v14_check(t: pd.DataFrame) -> dict:
    """v14's real-price trades (scores/champion_backtest/trades.csv) by Asia's move on their entry day."""
    path = SCORES / "trades.csv"
    if not path.exists():
        return {}
    tr = pd.read_csv(path, parse_dates=["entry_date"])
    tr = tr[tr["entry_date"] >= FIRST_DAY].copy()
    tr["asia"] = t["asia"].reindex(tr["entry_date"].dt.normalize()).values
    tr["ret"] = tr["exit_price"] / tr["entry_price"] - 1
    out = {"trades": int(len(tr)), "with_asia": int(tr["asia"].notna().sum()), "by_bucket": []}
    for k, m in (("after a big Asia fall", tr["asia"] <= -BIG), ("after an Asia fall", (tr["asia"] > -BIG) & (tr["asia"] < -0.003)),
                 ("after a flat Asia", tr["asia"].abs() <= 0.003), ("after an Asia rise", (tr["asia"] > 0.003) & (tr["asia"] < BIG)),
                 ("after a big Asia rise", tr["asia"] >= BIG)):
        g = tr[m]
        out["by_bucket"].append({"bucket": k, "trades": int(len(g)), "calls": int((g["kind"] == "call").sum()),
                                 "puts": int((g["kind"] == "put").sum()), "pnl": _r(g["pnl"].sum(), 0),
                                 "avg_option_return": _r(g["ret"].mean(), 3), "win_share": _r((g["pnl"] > 0).mean(), 3)})
    calls = tr[tr["kind"] == "call"]
    skip = calls[calls["asia"] <= -BIG]
    out["skip_calls_after_big_asia_fall"] = {
        "skipped": int(len(skip)), "pnl_of_skipped": _r(skip["pnl"].sum(), 0),
        "note": "rough: drops those trades and keeps every other trade as it was (money freed up is not reused)"}
    puts = tr[tr["kind"] == "put"]
    skip_p = puts[puts["asia"] >= BIG]
    out["skip_puts_after_big_asia_rise"] = {"skipped": int(len(skip_p)), "pnl_of_skipped": _r(skip_p["pnl"].sum(), 0)}
    eq_path = SCORES / "equity.csv"
    if eq_path.exists():
        eq = pd.read_csv(eq_path, parse_dates=["date"]).set_index("date")["equity"].astype(float)
        day = (eq / eq.shift(1) - 1).reindex(t.index)
        out["v14_day_vs_asia"] = _corr(t["asia"][t.index >= FIRST_DAY], day[day.index >= FIRST_DAY])
        out["v14_day_buckets"] = buckets(t["asia"][t.index >= FIRST_DAY], day[day.index >= FIRST_DAY])
    return out


def option_costs() -> list[dict]:
    """Today's bid/ask gap on near-money calls about a month out, world funds against AAPL/MSFT/SPY/QQQ."""
    import yfinance as yf
    rows = []
    for sym in list(FUNDS) + list(YARDSTICK):
        try:
            tk = yf.Ticker(sym)
            spot = float(tk.history(period="5d")["Close"].dropna().iloc[-1])
            exps = [e for e in tk.options if 20 <= (pd.Timestamp(e) - pd.Timestamp.today().normalize()).days <= 50]
            if not exps:
                continue
            ch = tk.option_chain(exps[0]).calls
            ch = ch[(ch["strike"] >= spot * 0.95) & (ch["strike"] <= spot * 1.05) & (ch["bid"] > 0) & (ch["ask"] > 0)]
            if ch.empty:
                rows.append({"symbol": sym, "what": FUNDS.get(sym, "yardstick"), "error": "no live bid/ask"})
                continue
            mid = (ch["bid"] + ch["ask"]) / 2
            gap = (ch["ask"] - ch["bid"]) / mid
            rows.append({"symbol": sym, "what": FUNDS.get(sym, "yardstick"), "expiry": exps[0], "spot": _r(spot, 2),
                         "strikes": int(len(ch)), "median_gap": _r(float(gap.median()), 3),
                         "median_open_interest": int(ch["openInterest"].fillna(0).median()),
                         "median_volume": int(ch["volume"].fillna(0).median())})
        except Exception as exc:
            rows.append({"symbol": sym, "what": FUNDS.get(sym, "yardstick"), "error": repr(exc)[:120]})
    return rows


def _pct(x, n=1):
    return "–" if x is None else f"{x * 100:+.{n}f}%"


def _money(x):
    return "–" if x is None else f"${x:+,.0f}"


def verdict(tests: dict, v14: dict, costs: list[dict]) -> list[str]:
    lines = []
    a = tests.get("asia", {})
    s = tests.get("asia_surprise", {})
    gap, oc, wk = (a.get("SPY_gap") or {}), (a.get("SPY_oc") or {}), (a.get("SPY_5d") or {})
    lines.append(f"Asia's overnight move and the US opening gap: correlation {gap.get('corr')} (t {gap.get('t')}). "
                 "This part is real but already in the price by 9:30, so we can't earn it.")
    lines.append(f"Asia's move and the US day AFTER the open: correlation {oc.get('corr')} (t {oc.get('t')}, "
                 f"same direction on {_pct(oc.get('same_direction'), 0).lstrip('+')} of days); next 5 days: {wk.get('corr')} (t {wk.get('t')}).")
    so = s.get("SPY_oc") or {}
    lines.append(f"Asia's surprise (its move minus what the previous US day predicted) and the US day after the open: "
                 f"correlation {so.get('corr')} (t {so.get('t')}).")
    usable = [k for k, v in tests.items() if k not in ("europe_day", "us_gap_itself") and abs(((v.get("SPY_oc") or {}).get("t") or 0)) >= 2]
    lines.append("A t of 2 or more (either sign) is the usual bar for 'probably not luck'. "
                 + (f"Signals over the bar for the US day after the open: {', '.join(usable)}." if usable else
                    "No overnight signal clears it for the US day after the open."))
    for b in v14.get("by_bucket", []):
        if b["bucket"] == "after a big Asia fall":
            lines.append(f"v14 trades opened after a big Asia fall: {b['trades']} trades, {b['calls']} calls, result "
                         f"{_money(b['pnl'])}, average option return {_pct(b['avg_option_return'])}.")
    good = [c for c in costs if c.get("median_gap") is not None]
    yard = [c["median_gap"] for c in good if c["what"] == "yardstick" and c["symbol"] in ("AAPL", "MSFT")]
    if yard:
        bar = max(yard)
        cheap = [c["symbol"] for c in good if c["what"] != "yardstick" and c["median_gap"] <= bar]
        lines.append(f"Option costs today (bid/ask gap on near-money calls): AAPL/MSFT worst {_pct(bar).lstrip('+')}; "
                     + (f"world funds that pass the rule: {', '.join(cheap)}." if cheap else "no world fund passes the rule."))
    return lines


def markdown(res: dict) -> str:
    out = ["# World markets before the US opens", "", f"Run {res['run_at']}. Jan 2024 onwards. "
           "Index prices from Yahoo Finance. Research only: nothing here changes trading.", "", "## Verdict", ""]
    out += [f"- {x}" for x in res["verdict"]]
    out += ["", "## Signals against US outcomes (correlation, t)", "",
            "| Signal | SPY gap (priced in) | SPY open to close | SPY 5 days | QQQ open to close | QQQ 5 days |", "|---|---|---|---|---|---|"]
    for k, v in res["tests"].items():
        f = lambda c: "–" if not v.get(c) or v[c].get("corr") is None else f"{v[c]['corr']:+.3f} ({v[c]['t']:+.1f})"  # noqa: E731
        out.append(f"| {k} | {f('SPY_gap')} | {f('SPY_oc')} | {f('SPY_5d')} | {f('QQQ_oc')} | {f('QQQ_5d')} |")
    out += ["", "## Robustness (SPY open to close)", "", "| Signal | Beyond the US gap itself | Without April 2025 | Half-years |", "|---|---|---|---|"]
    for k, v in res["tests"].items():
        g = lambda c: "–" if not v.get(c) or v[c].get("corr") is None else f"{v[c]['corr']:+.3f} ({v[c]['t']:+.1f})"  # noqa: E731
        hv = ", ".join(f"{h['half']} {h['corr']:+.2f}" for h in v.get("halves_SPY_oc", []) if h.get("corr") is not None)
        out.append(f"| {k} | {g('beyond_us_gap')} | {g('without_apr_2025')} | {hv} |")
    a = res["tests"].get("asia", {})
    if a:
        out += ["", "## US day after the open, by Asia's overnight move", "", "| Asia | Days | SPY avg | SPY up share | SPY next 5 days avg |", "|---|---|---|---|---|"]
        for b, b5 in zip(a["buckets_SPY_oc"], a["buckets_SPY_5d"]):
            out.append(f"| {b['bucket']} | {b['days']} | {_pct(b['avg'], 2)} | {_pct(b['up_share'], 0).lstrip('+')} | {_pct(b5['avg'], 2)} |")
        out += ["", "Half-years (Asia vs SPY open to close): " + ", ".join(f"{h['half']} {h['corr']:+.2f}" for h in a["halves_SPY_oc"])]
    v = res["v14"]
    if v:
        out += ["", "## v14's real-price trades by Asia's move on the entry day", "", "| Entry day | Trades | Calls | Puts | Result | Avg option return | Wins |", "|---|---|---|---|---|---|---|"]
        for b in v["by_bucket"]:
            out.append(f"| {b['bucket']} | {b['trades']} | {b['calls']} | {b['puts']} | {_money(b['pnl'])} | {_pct(b['avg_option_return'])} | {_pct(b['win_share'], 0).lstrip('+')} |")
        sk = v["skip_calls_after_big_asia_fall"]
        out += ["", f"Skip v14's calls after a big Asia fall (rough): {sk['skipped']} trades skipped, which made "
                f"{_money(sk['pnl_of_skipped'])} between them."]
    out += ["", "## Options on world funds against Kirsten's cost rule", "", "Quotes as of the run time. Outside US market hours (9:30 am to 4 pm New York) quotes are stale and gaps look wider, "
            "so compare funds with the AAPL/MSFT rows from the same run.", "",
            "| Fund | Market | Expiry | Strikes | Median bid/ask gap | Open interest | Volume |", "|---|---|---|---|---|---|---|"]
    for c in res["option_costs"]:
        if c.get("error"):
            out.append(f"| {c['symbol']} | {c['what']} | – | – | {c['error']} | – | – |")
        else:
            out.append(f"| {c['symbol']} | {c['what']} | {c['expiry']} | {c['strikes']} | {_pct(c['median_gap']).lstrip('+')} | {c['median_open_interest']} | {c['median_volume']} |")
    return "\n".join(out) + "\n"


def run() -> dict:
    px = _download(list(US) + list(ASIA) + list(EUROPE))
    t = build_table(px)
    tests = signal_tests(t)
    v14 = v14_check(t)
    try:
        costs = option_costs()
    except Exception as exc:
        costs = [{"symbol": "all", "what": "", "error": repr(exc)[:120]}]
    res = {"run_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"), "downloaded": sorted(px),
           "days": int((t.index >= FIRST_DAY).sum()), "tests": tests, "v14": v14, "option_costs": costs}
    res["verdict"] = verdict(tests, v14, costs)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "world_markets.json").write_text(json.dumps(res, indent=1, default=str))
    (RESULTS / "world_markets.md").write_text(markdown(res))
    return res


if __name__ == "__main__":
    r = run()
    print("\n".join(r["verdict"]))
