"""Build the performance dashboard: docs/index.html (one self-contained page) and docs/data.json.

Reads only files already in the repo (scores/, logs/), so it can run at the end of any workflow
and be served by GitHub Pages (Settings -> Pages -> Deploy from branch -> main, /docs).

    python -m agent.dashboard
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .config import BACKTEST, IMPROVE, LOG_DIR, RISK, ROOT, SCORE_DIR, STATE_DIR
from .improve.history import Paths, ai_caps, month_key, read_attempts, read_champions, read_spend, total_spend

DOCS = ROOT / "docs"
TEMPLATE = Path(__file__).resolve().parent / "dashboard_template.html"
MAGIC8 = ROOT / "research" / "results" / "magic8.json"   # Magic 8 Ball candidates (research/magic8.py)

OUTCOME_LABELS = {
    "promoted": "Promoted",
    "passed_not_promoted": "Passed gate, not promoted",
    "not_selected": "Built, not picked this cycle",
    "failed_gate": "Failed gate",
    "rejected_by_adversary": "Rejected by adversary",
    "lookahead_detected": "Look-ahead caught",
    "check_failed": "Failed runtime check",
    "build_failed": "Build failed",
    "planner_failed": "No usable idea",
    "protected_change": "Protected file changed",
    "skipped_budget": "Skipped: budget",
    "error": "Error",
}
BUILT = {"promoted", "passed_not_promoted", "failed_gate", "rejected_by_adversary", "protected_change", "not_selected"}


def read_index_safe() -> dict:
    try:
        from .models.challengers import read_index

        return read_index()
    except Exception:
        return {}


def _read_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _row(key: str, res: dict, origin: str, evaluated: str | None, attempt: dict | None = None) -> dict:
    locked, full, pre = res.get("locked") or {}, res.get("full") or {}, res.get("prelock") or {}
    from .scoring import score

    return {
        "key": key,
        "model": res.get("model") or key,
        "origin": origin,
        "evaluated": evaluated,
        "data_through": (res.get("period") or [None, None])[1],
        "locked_score": res.get("locked_score", score(locked) if locked else None),
        "locked_return": locked.get("total_return"),
        "locked_drawdown": locked.get("max_drawdown"),
        "locked_sharpe": locked.get("sharpe"),
        "locked_win_rate": locked.get("win_rate"),
        "locked_trades": locked.get("trades"),
        "locked_accuracy": locked.get("accuracy"),
        "full_return": full.get("total_return"),
        "full_drawdown": full.get("max_drawdown"),
        "full_sharpe": full.get("sharpe"),
        "prelock_score": score(pre) if pre else None,
        "wf_score": res.get("wf_score"),
        "dev_score": res.get("dev_score"),
        "window_scores": [w.get("score") for w in res.get("windows") or []],
        "full_trades": full.get("trades"),
        "full_win_rate": full.get("win_rate"),
        "strategy": strategy_label(res.get("strategy")),
        "attempt_id": (attempt or {}).get("id"),
        "outcome": (attempt or {}).get("outcome"),
    }


def strategy_label(st: dict | None) -> str:
    """Short description of a strategy, e.g. 'credit, 3% wide, 2% out, 21 DTE, take 50%'."""
    if not st:
        return "default (old run)"
    from .config import STRATEGY

    parts = [st.get("structure", "debit"), f"{st.get('spread_width_pct', 0) * 100:g}% wide"]
    if st.get("strike_offset_pct"):
        parts.append(f"{st['strike_offset_pct'] * 100:+g}% offset")
    parts.append(f"{st.get('target_dte')} DTE, hold {st.get('hold_days')}d")
    if st.get("profit_take_pct"):
        parts.append(f"take {st['profit_take_pct'] * 100:g}%")
    if st.get("stop_loss_pct"):
        parts.append(f"stop {st['stop_loss_pct'] * 100:g}%")
    if st.get("direction", "both") != "both":
        parts.append(st["direction"].replace("_", " "))
    if (st.get("up_threshold"), st.get("down_threshold")) != (STRATEGY.up_threshold, STRATEGY.down_threshold):
        parts.append(f"enter at {st.get('down_threshold')}/{st.get('up_threshold')}")
    parts.append(f"risk {st.get('risk_per_trade_pct', 0) * 100:g}%" + (" scaled" if st.get("size_by_confidence") else ""))
    if st.get("dd_brake_pct"):
        parts.append(f"{st.get('dd_brake_size', 0.5) * 100:g}% size after a {st['dd_brake_pct'] * 100:g}% dip")
    return ", ".join(parts)


def leaderboard(comparison: dict, attempts: list[dict], champion_key: str | None, champions: list[dict]) -> list[dict]:
    rows: dict[str, dict] = {}
    for key, res in (comparison.get("results") or {}).items():
        rows[key] = _row(key, res, "base model", comparison.get("generated_at"))
    for a in attempts:  # later evaluations replace earlier ones for the same model
        m = a.get("metrics") or {}
        if m.get("champion"):
            k = m["champion"].get("model_key") or a.get("champion_key")
            prev = rows.get(k, {})
            rows[k] = {**_row(k, m["champion"], prev.get("origin") or "champion", a.get("finished_at")),
                       "attempt_id": prev.get("attempt_id"), "outcome": prev.get("outcome")}
        if m.get("challenger") and a.get("challenger_key"):
            r = a.get("roles", {})
            origin = (f"idea {r.get('planner', {}).get('vendor', '?')}, "
                      f"code {r.get('coder', {}).get('vendor', '?')}")
            rows[a["challenger_key"]] = {**_row(a["challenger_key"], m["challenger"], origin,
                                                a.get("finished_at"), a),
                                         "title": (a.get("plan") or {}).get("title")}
    former = {c.get("model_key") for c in champions}
    for k, r in rows.items():
        if k == champion_key:
            r["status"] = "champion"
        elif k in former:
            r["status"] = "former champion"
        elif r.get("outcome"):
            r["status"] = OUTCOME_LABELS.get(r["outcome"], r["outcome"])
        else:
            r["status"] = "base model"
    # newest scoring first: mean walk-forward window score; older runs without windows rank below
    ordered = sorted(rows.values(), key=lambda r: (r["wf_score"] is not None,
                                                   r["wf_score"] if r["wf_score"] is not None else
                                                   (r["locked_score"] if r["locked_score"] is not None else -9),
                                                   r["full_drawdown"] or 0), reverse=True)
    for i, r in enumerate(ordered, 1):
        r["rank"] = i
    return ordered


def role_stats(attempts: list[dict]) -> dict:
    """Outcome funnel and per-role / per-vendor counts."""
    real = [a for a in attempts if a.get("outcome") not in ("skipped_budget",)]
    funnel = {
        "proposed": sum(1 for a in real if (a.get("plan") or {}).get("title")),
        "built": sum(1 for a in real if a.get("outcome") in BUILT),
        "approved": sum(1 for a in real if (a.get("adversary") or {}).get("verdict") == "approve"),
        "passed_gate": sum(1 for a in real if (a.get("gate") or {}).get("passed")),
        "promoted": sum(1 for a in real if a.get("outcome") == "promoted"),
    }
    roles: dict[str, dict] = {}
    for role in ("planner", "coder", "adversary"):
        by_vendor: dict[str, Counter] = defaultdict(Counter)
        for a in real:
            v = (a.get("roles") or {}).get(role, {}).get("vendor", "?")
            c = by_vendor[v]
            c["attempts"] += 1
            calls = [x for x in a.get("calls", []) if x["role"] == role]
            c["calls"] += len(calls)
            c["cost_usd"] += sum(x["cost_usd"] for x in calls)
            c["tokens"] += sum(x["input_tokens"] + x["output_tokens"] for x in calls)
            out = a.get("outcome")
            if role == "planner":
                c["ideas"] += bool((a.get("plan") or {}).get("title"))
                c["passed_gate"] += bool((a.get("gate") or {}).get("passed"))
                c["promoted"] += out == "promoted"
            elif role == "coder":
                if (a.get("plan") or {}).get("title"):
                    c["builds"] += 1
                    c["built_ok"] += out in BUILT
                    c["first_try"] += out in BUILT and a.get("coder_rounds") == 1
                    c["static_fail"] += out == "build_failed"
                    c["lookahead"] += out == "lookahead_detected"
                    c["promoted"] += out == "promoted"
            else:
                adv = a.get("adversary") or {}
                if adv:
                    c["reviews"] += 1
                    c["rejected"] += adv.get("verdict") != "approve"
                    c["vetoed_gate_pass"] += adv.get("verdict") != "approve" and bool((a.get("gate") or {}).get("passed"))
                    c["approved_failed_gate"] += adv.get("verdict") == "approve" and not (a.get("gate") or {}).get("passed")
        roles[role] = {v: {k: (round(x, 4) if isinstance(x, float) else x) for k, x in c.items()}
                       for v, c in by_vendor.items()}
    return {"funnel": funnel, "roles": roles,
            "outcomes": dict(Counter(a.get("outcome") for a in attempts))}


def _curve(path: Path, step: int = 1) -> list[list]:
    rows = _read_csv(path)
    return [[r["date"][:10], round(float(r["equity"]), 2)] for r in rows[::step]] if rows else []


def _money_path(points: list[list], start_value: float = 100_000.0) -> dict | None:
    """What `start_value` would have become along an equity path: end value, profit, worst dip (peak to low)."""
    if len(points) < 2:
        return None
    first = float(points[0][1])
    scale = start_value / first if first else 1.0
    vals = [float(v) * scale for _, v in points]
    peak, worst, worst_at, peak_at, dip_from = vals[0], 0.0, points[0][0], points[0][0], points[0][0]
    for (d, _), v in zip(points, vals):
        if v > peak:
            peak, peak_at = v, d
        if v - peak < worst:
            worst, worst_at, dip_from = v - peak, d, peak_at
    best_i = max(range(len(vals)), key=lambda i: vals[i])
    low_i = min(range(len(vals)), key=lambda i: vals[i])
    return {"from": points[0][0], "to": points[-1][0], "days": len(points), "start": round(start_value, 2),
            "end": round(vals[-1], 2), "profit": round(vals[-1] - start_value, 2),
            "return": round(vals[-1] / start_value - 1, 4),
            "worst_dip": round(worst, 2), "worst_dip_pct": _dip_pct(points),
            "worst_dip_from": dip_from, "worst_dip_to": worst_at,
            "highest": round(vals[best_i], 2), "highest_on": points[best_i][0],
            "lowest": round(vals[low_i], 2), "lowest_on": points[low_i][0]}


def _dip_pct(points: list[list]) -> float | None:
    if len(points) < 2:
        return None
    peak, worst = float(points[0][1]), 0.0
    for _, v in points:
        v = float(v)
        peak = max(peak, v)
        worst = min(worst, v / peak - 1)
    return round(worst, 4)


def _pct1(x: float) -> str:
    """2% stays "2%"; 2.3% is not rounded down to "2%"."""
    return f"{x:.0%}" if abs(x * 100 - round(x * 100)) < 1e-9 else f"{x:.1%}"


def describe_strategy(st: dict | None) -> list[str]:
    """The champion's trading rules in plain English, one sentence each."""
    from .config import STRATEGY

    st = st or {}
    get = lambda k: st.get(k, getattr(STRATEGY, k))  # noqa: E731
    up, down, w, off = get("up_threshold"), get("down_threshold"), get("spread_width_pct"), get("strike_offset_pct")
    lines = [f"Every trading day it looks at {', '.join(_watchlist())} and estimates the chance each one is higher "
             f"in {get('horizon_days')} trading days."]
    direction = get("direction")
    when = []
    if direction != "short_only":
        when.append(f"at least {up:.0%} sure the price will rise")
    if direction != "long_only":
        when.append(f"at least {1 - down:.0%} sure it will fall")
    lines.append("It only trades when it is " + " or ".join(when) + "; otherwise it does nothing.")
    if get("structure") == "single":
        dte = get("target_dte")
        lines.append(f"Then it BUYS one option: a call if it expects a rise, a put if it expects a fall. The most it "
                     f"can lose on that trade is what it paid. It picks a strike price {off:.0%} away from today’s price"
                     + (f", and it expires about {dte} days out." if dte else "."))
    elif get("structure") == "debit":
        lines.append(f"Then it BUYS an options spread that pays off if it is right: it pays a small amount up front, "
                     f"and the most it can lose on that trade is what it paid. The two option prices it uses are "
                     f"{w:.0%} apart{f', starting {off:.0%} away from today’s price' if off else ''}.")
    else:
        lines.append(f"Then it SELLS an options spread: it collects money up front and keeps it if the price does not "
                     f"move against it. The most it can lose is the gap between the two option prices ({w:.0%} of the "
                     f"share price) minus what it collected. The first option price is {off:.0%} away from today’s price.")
    exits = [f"after {get('hold_days')} trading days"]
    if get("profit_take_pct"):
        exits.append(f"once it has made {get('profit_take_pct'):.0%} of the most it could make")
    if get("stop_loss_pct"):
        exits.append(f"once it has lost {get('stop_loss_pct'):.0%} of the most it could lose")
    if get("structure") == "credit" and get("credit_stop_multiple"):
        exits.append(f"once its loss reaches {get('credit_stop_multiple'):g} times the money it collected")
    exits.append("or 2 days before the options expire")
    lines.append("It closes each trade " + ", ".join(exits[:-1]) + f", {exits[-1]}, whichever comes first.")
    lines.append(f"Safety limits: at most {_pct1(get('risk_per_trade_pct'))} of the account can be lost on any one trade"
                 f"{' (less when it is less sure)' if get('size_by_confidence') else ''}, at most "
                 f"{get('max_open_positions')} trades open at once, and no new trades on a day the account is down "
                 f"{get('daily_loss_stop_pct'):.0%}.")
    return lines


def _watchlist() -> list[str]:
    from .config import WATCHLIST

    return list(WATCHLIST)


def days_invested(trades: list[dict], dates: list[str]) -> dict | None:
    """Share of trading days with at least one position open (entry day through exit day)."""
    if not dates:
        return None
    held = set()
    ds = sorted(dates)
    for t in trades:
        a, b = (t.get("entry_date") or "")[:10], (t.get("exit_date") or ds[-1])[:10]
        if a:
            held.update(d for d in ds if a <= d <= b)
    idle, longest, run = 0, 0, 0
    for d in ds:
        if d in held:
            run = 0
        else:
            idle += 1
            run += 1
            longest = max(longest, run)
    return {"share": round(1 - idle / len(ds), 4), "idle_days": idle, "days": len(ds), "longest_idle": longest}


def _account_stats(d: Path) -> dict:
    """Profit, worst dip and win rate of one paper account, from its logs."""
    bal = _read_csv(d / "balances.csv")
    eq = sorted({b["run_at"][:10]: round(float(b["equity"]), 2) for b in bal if b.get("equity")}.items())
    trades = _read_csv(d / "trades.csv")
    entry = {t.get("spread_id"): t for t in trades if t.get("action") == "filled" and t.get("price")}
    wins = n = 0
    for t in trades:
        e = entry.get(t.get("spread_id"))
        if t.get("action") != "closed" or not e or not t.get("price"):
            continue
        n += 1
        gain = float(t["price"]) - float(e["price"])
        wins += (gain < 0) if (t.get("structure") or e.get("structure")) == "credit" else (gain > 0)
    vals = [v for _, v in eq]
    peak, dip = -1e18, 0.0
    for v in vals:
        peak = max(peak, v)
        dip = min(dip, v / peak - 1)
    return {"equity": eq, "profit": round(vals[-1] - vals[0], 2) if len(vals) > 1 else None,
            "return": round(vals[-1] / vals[0] - 1, 5) if len(vals) > 1 else None,
            "worst_dip": round(dip, 5) if vals else None, "closed": n, "win_rate": round(wins / n, 4) if n else None,
            "opened": sum(1 for t in trades if t.get("action") == "open")}


def _account2(log_dir: Path) -> dict:
    a1, a2, a3 = _account_stats(log_dir), _account_stats(log_dir / "account2"), _account_stats(log_dir / "account3")
    e1, e2, e3 = dict(a1["equity"]), dict(a2["equity"]), dict(a3["equity"])
    days, rows, prev = sorted(set(e1) | set(e2) | set(e3)), [], {}
    for d in days:
        r = {"date": d, "a1": e1.get(d), "a2": e2.get(d), "a3": e3.get(d)}
        for k in ("a1", "a2", "a3"):
            if r[k] is not None and prev.get(k):
                r[k + "_day"] = round(r[k] / prev[k] - 1, 5)
            if r[k] is not None:
                prev[k] = r[k]
        rows.append(r)
    spy = sorted({b["run_at"][:10]: float(b["spy"]) for b in _read_csv(log_dir / "benchmark.csv") if b.get("spy")}.items())
    start = a1["equity"][0][1] if a1["equity"] else 100_000.0
    spy_curve = [[d, round(start * v / spy[0][1], 2)] for d, v in spy] if spy else []
    vals = [v for _, v in spy_curve]
    peak, dip = -1e18, 0.0
    for v in vals:
        peak = max(peak, v)
        dip = min(dip, v / peak - 1)
    spy_stats = {"equity": spy_curve, "profit": round(vals[-1] - vals[0], 2) if len(vals) > 1 else None,
                 "return": round(vals[-1] / vals[0] - 1, 5) if len(vals) > 1 else None,
                 "worst_dip": round(dip, 5) if vals else None}
    judged = _read_csv(log_dir / "account2" / "judgements.csv")
    cost = sum(float(j.get("cost_usd") or 0) for j in judged)
    spy_by_day = dict(spy_curve)
    for r in rows:
        r["spy"] = spy_by_day.get(r["date"])
    debate = _read_csv(log_dir / "account3" / "judgements.csv")
    return {"account1": a1, "account2": a2, "account3": a3, "spy": spy_stats, "days": list(reversed(rows)),
            "judgements": list(reversed(judged))[:60],
            # the panel logs one row per model call plus a "final" row per trade (older rows have no persona)
            "judge_calls": sum(1 for j in judged if j.get("persona") != "final"), "judge_cost": round(cost, 4),
            "judge_skipped": sum(1 for j in judged if (j.get("persona") or "final") == "final"
                                 and float(j.get("multiplier") or 0) <= 0),
            "debate": list(reversed(debate))[:60], "debate_calls": len(debate),
            "debate_cost": round(sum(float(j.get("cost_usd") or 0) for j in debate), 4)}


def _skips(log_dir: Path, n: int = 60) -> list[dict]:
    rows = []
    for acct, d in (("1", log_dir), ("2", log_dir / "account2"), ("3", log_dir / "account3")):
        rows += [{**r, "account": acct} for r in _read_csv(d / "skips.csv")]
    rows.sort(key=lambda r: r.get("run_at") or "", reverse=True)
    return rows[:n]


def _cycle_reports(paths: Paths, n: int = 30) -> list[dict]:
    try:
        from .improve.report import read_reports

        return list(reversed(read_reports(paths)))[:n]
    except Exception:
        return []


def _groups(score_dir: Path) -> dict:
    d = _read_json(score_dir / "groups.json", {})
    if not d.get("results"):
        return {}
    rows = []
    for g, info in (d.get("groups") or {}).items():
        rs = [r for r in d["results"] if r.get("group") == g and r.get("return") is not None]
        best = max(rs, key=lambda r: r["return"], default=None)
        champ = next((r for r in rs if r.get("is_champion")), None)
        rows.append({"group": g, "name": info.get("name"), "about": info.get("about"), "symbols": info.get("symbols"),
                     "buy_and_hold": info.get("buy_and_hold"),
                     "avg_return": sum(r["return"] for r in rs) / len(rs) if rs else None,
                     "best_model": None if not best else ("current version" if best.get("is_champion") else best["model"]),
                     "best_return": best and best["return"], "champion": champ,
                     "models": sorted(rs, key=lambda r: -r["return"])})
    rows.sort(key=lambda r: -(r["avg_return"] if r["avg_return"] is not None else -9))
    return {"generated_at": d.get("generated_at"), "verdict": d.get("verdict"), "rows": rows,
            "traded_now": d.get("traded_now"), "years": d.get("years"),
            "errors": [f"{r.get('group')}/{r.get('model')}: {r.get('error')}" for r in d["results"] if r.get("error")]}


ADDON_LINES = {"earn_075": "v8 + earnings lottery tickets (0.75% each)",
               "earn_1": "v8 + earnings lottery tickets (1% each, bought 2 days before)",
               "index_qqq_70": "v8 + QQQ call in very broad, calm rallies",
               "trend_cut60": "v8 + breadth 60% rule (short holds in broad rallies)"}


def _on_base(name, base):
    """Research lines are built on a fixed version; say which, instead of "Current version"."""
    return (name or "").replace("Current version", base).replace("the current version", base)


def _addon_name(key, name):
    return ADDON_LINES.get(key, name)


ADDON_SHORT = {"earn_075": ("+ earnings tickets", "+tickets"), "earn_1": ("+ tickets 1%", "+tickets 1%"),
               "index_qqq_70": ("+ QQQ call", "+QQQ"), "trend_cut60": ("+ breadth rule", "+breadth"),
               "risk3": ("at 3%", "3%"), "fix_streak_qqq70": ("+ QQQ + pause", "+QQQ+pause")}
ADDON_MAIN = ("earn_075", "index_qqq_70")   # shown in the chart's main row for every version


def _champion_real_share(score_dir: Path) -> float | None:
    """Share of the champion's own backtest trades since real prices begin that used a real option contract."""
    rows = [r for r in _read_csv(score_dir / "champion_backtest" / "trades.csv")
            if (r.get("entry_date") or "") >= BACKTEST.real_prices_from]
    return sum(1 for r in rows if (r.get("occ") or "").strip()) / len(rows) if rows else None


def _champion_real(score_dir: Path) -> bool:
    """Real only by the same bar as every other line: at least 90% of its trades since Jan 2024 used real prices."""
    from .version_pack import REAL_SHARE
    s = _champion_real_share(score_dir)
    return s is not None and s >= REAL_SHARE - 1e-9


def _pack(score_dir: Path) -> dict:
    from .version_pack import HORIZONS, PACK, champion, missing, summary
    v = champion(score_dir)
    if not v:
        return {}
    return {**summary(v, score_dir), "missing": missing(v, score_dir), "horizons_all": list(HORIZONS), "pack_ids": list(PACK)}


def _addons(score_dir: Path) -> list[dict]:
    """Add-on lines: the current champion's version pack (agent/version_pack.py) first, then the v8 add-ons
    run before the pack existed. Each line names its version."""
    from .version_pack import PACK, champion, line_name
    out, champ = [], champion(score_dir)
    if champ:
        for v in _read_json(score_dir / f"versions_pack{champ}_3y.json", {}).get("versions", []):
            k = v.get("id")
            if v.get("curve") and k in PACK and k != "risk5":
                sh, tiny = ADDON_SHORT.get(k, (k, k))
                out.append({"id": f"{champ}_{k}", "name": _mark(line_name(champ, k), score_dir, f"pack{champ}_3y", k), "curve": v.get("curve"),
                            "short": f"{champ} {sh}", "tiny": tiny, "main": k in ADDON_MAIN,
                            "real": _real(score_dir, f"pack{champ}_3y", k)})
    old = _read_json(score_dir / "versions_addons.json", {})
    base = _read_json(score_dir / "regimes_addons.json", {}).get("base", "v8")
    if base != champ or not out:
        for v in old.get("versions", []):
            k = v.get("id")
            if v.get("curve") and k in ADDON_LINES:
                sh, tiny = ADDON_SHORT.get(k, (k, k))
                out.append({"id": k, "name": _mark(_addon_name(k, v.get("name")), score_dir, "addons", k), "curve": v.get("curve"),
                            "short": f"{base} {sh}", "tiny": tiny, "main": k in ADDON_MAIN,
                            "real": _real(score_dir, "addons", k)})
    return out


def _with_version(name, base, key=""):
    """Every chart line names its version: "v7 + brake: ...", "v7 at 3% per trade (no brake)"."""
    name = _on_base(name or "", base)
    if name.startswith("Plus "):
        name = name[5:]
    if key == "earn_only" or re.match(r"v\d+\b", name):
        return name.replace(f"{base} with ", f"{base} at ", 1) if key.startswith("risk") else name
    return f"{base} + {name[:1].lower()}{name[1:]}"


ESTIMATED = " (estimated prices)"


def _result_row(score_dir: Path, tag: str, key: str) -> dict | None:
    f = score_dir / (f"regimes_{tag}.json" if tag else "regimes.json")
    return next((r for r in _read_json(f, {}).get("results", []) if r.get("id") == key), None)


def _real(score_dir: Path, tag: str | None, key: str) -> bool:
    """Does this chart line count as real-priced? Only if at least 90% of its own trades used real option prices
    (agent/version_pack.is_real). Lines with no saved pricing are estimated."""
    from .version_pack import is_real
    return tag is not None and is_real(_result_row(score_dir, tag, key))


def _mark(name: str, score_dir: Path, tag: str, key: str) -> str:
    """Lines not yet re-run on real option prices say so in their name (Kirsten, 2026-11-29)."""
    from .version_pack import is_real, real_share
    row = _result_row(score_dir, tag, key)
    if is_real(row):
        return name
    s = real_share(row)
    return f"{name}{ESTIMATED}" if s is None else f"{name} (partly estimated prices: {s:.0%} of trades real)"


FIRST_FIVE_PCT = 5   # v5 onwards (earlier versions traded other structures)


def five_pct_versions(score_dir: Path) -> list[str]:
    """Every promoted version from v5 on, newest first; each gets a "5% per trade, no brakes" line.
    A new champion is picked up automatically (agent/five_pct.py queues its runs)."""
    nums = sorted({int(f.stem[10:]) for f in score_dir.glob("champion_v*.json") if f.stem[10:].isdigit()}, reverse=True)
    return [f"v{n}" for n in nums if n >= FIRST_FIVE_PCT] or ["v8", "v7", "v6", "v5"]


def _qqq_curve(score_dir: Path, spy_curve: list) -> list:
    """Nasdaq-100 (QQQ) bought and held on the S&P line's dates, starting from the same money (Kirsten, 1 Dec 2026).
    The closes come from the nightly playbook (scores/playbook.json "benchmarks"); empty until it has run."""
    closes = dict((_read_json(score_dir / "playbook.json", {}).get("benchmarks") or {}).get("qqq") or [])
    if not closes or not spy_curve:
        return []
    out, base, start, last = [], None, None, None
    for d, v in spy_curve:
        q = closes.get(d, last)
        if q is None:
            continue
        last = q
        if base is None:
            base, start = q, v
        out.append([d, round(start * q / base, 2)])
    return out if len(out) > 1 and out[0][0] == spy_curve[0][0] else []


def _five_pct(score_dir: Path, tag: str, fallback: dict | None = None) -> list[dict]:
    """Each version at 5% per trade with no brakes (regimes --base vN --only risk5 --tag r5vN_<tag>)."""
    out = []
    for v in five_pct_versions(score_dir):
        curve, src = None, None
        for t in (f"pack{v}_{tag}", f"r5{v}_{tag}"):   # the version pack, else the older one-off run
            d = _read_json(score_dir / f"versions_{t}.json", {})
            c = next((x.get("curve") for x in d.get("versions", []) if x.get("id") == "risk5"), None)
            if c and curve is None:
                curve, src = c, t
        curve = curve or (fallback or {}).get(v)
        if curve:
            name = f"{v} at 5% per trade, no brakes"
            out.append({"id": v, "name": _mark(name, score_dir, src, "risk5") if src else name + ESTIMATED, "curve": curve,
                        "real": _real(score_dir, src, "risk5")})
    return out


def _five_view(score_dir: Path) -> dict:
    d = _read_json(score_dir / "versions_5y.json", {})
    base = _read_json(score_dir / "regimes_5y.json", {}).get("base", "v7")
    return {**d, "versions": [{**v, "name": _mark(_with_version(v.get("name"), base, v.get("id") or ""), score_dir, "5y", v.get("id") or "")}
                              for v in d.get("versions", [])]}


# research lines on the 3-year chart: (tag of regimes_<tag>.json, id, short label); the gate verdict comes from the
# 3-year run and its 5-year twin (regimes_<tag>5y.json)
RESEARCH_LINES = [("fixnear", "fix_streak_qqq70", "v8 + QQQ + pause"), ("fixes", "streak2_5", "v8 + pause"),
                  ("fixes", "idle_qqq", "v8 + idle QQQ"), ("models", "v8_catboost", "v8 CatBoost"),
                  ("models", "v8_mlp", "v8 MLP"), ("models", "v8_ens2", "v8 LGBM+MLP"),
                  ("modelsens", "v8_ensemble", "v8 3-model avg"), ("sectors", "sectors_quiet", "v8 + sectors"),
                  ("quietslots", "quiet_hold3_r3_slots", "v8 + quiet S&P calls 3%"),
                  ("quietslots", "quiet_hold3_slots", "v8 + quiet S&P calls 5%")]


def _research(score_dir: Path) -> list[dict]:
    out = []
    for tag, key, short in RESEARCH_LINES:
        row = next((r for r in _read_json(score_dir / f"regimes_{tag}.json", {}).get("results", []) if r.get("id") == key), None)
        curve = _curve_of(score_dir, f"versions_{tag}.json", key)
        if not row or not curve:
            continue
        five = next((r for r in _read_json(score_dir / f"regimes_{tag}5y.json", {}).get("results", []) if r.get("id") == key), {})
        p3, p5 = (row.get("gate_vs_v7") or {}).get("passed"), (five.get("gate_vs_v7") or {}).get("passed")
        verdict = "passed 3 and 5 years" if p3 and p5 else "passed 5 years only" if p5 else "passed 3 years only" if p3 else "did not pass"
        name = _with_version(row.get("name"), "v8", key)
        out.append({"id": key, "name": _mark(f"{name} (gate: {verdict})", score_dir, tag, key), "short": short, "curve": curve,
                    "passed": bool(p3 and p5), "real": _real(score_dir, tag, key)})
    return out


def _version_lines(score_dir: Path) -> list[dict]:
    """The version lines: the versions run (versions.json), plus every promoted version it does not have yet, taken
    from that version's own pack (versions_packvN_3y.json), so a new champion such as v10 shows up as soon as its
    pack has run, without re-running every line."""
    base = _read_json(score_dir / "regimes.json", {}).get("base", "v7")
    out = [{"id": v.get("id"), "name": _mark(_with_version(v.get("name"), base, v.get("id") or ""), score_dir, "", v.get("id") or ""),
            "curve": v.get("curve"), "dash": v.get("dash"), "real": _real(score_dir, "", v.get("id") or "")}
           for v in _read_json(score_dir / "versions.json", {}).get("versions", []) if v.get("curve") and v.get("id") != "risk5"]
    have = {v["id"] for v in out}
    for v in sorted(five_pct_versions(score_dir), key=lambda x: int(x[1:])):
        tag = f"pack{v}_3y"
        curve = _curve_of(score_dir, f"versions_{tag}.json", v)
        if v in have or not curve:
            continue
        row = _result_row(score_dir, tag, v) or {}
        change = _read_json(score_dir / f"champion_{v}.json", {}).get("change")
        name = row.get("name") or (f"{v}: {change}" if change else v)
        out.append({"id": v, "name": _mark(name, score_dir, tag, v), "curve": curve, "real": _real(score_dir, tag, v)})
    return out


def _curve_of(score_dir: Path, file: str, key: str):
    return next((x.get("curve") for x in _read_json(score_dir / file, {}).get("versions", []) if x.get("id") == key), None)


def build_data(paths: Paths = Paths(), log_dir: Path = LOG_DIR, score_dir: Path = SCORE_DIR) -> dict:
    comparison = _read_json(score_dir / "comparison.json", {})
    champion = _read_json(score_dir / "champion.json", {})
    attempts = read_attempts(paths)
    champions = read_champions(paths)
    champ_key = champion.get("model_key") or (champions[-1]["model_key"] if champions else None)
    if not champ_key and attempts:
        champ_key = attempts[-1].get("champion_key")

    curves = {}
    for f in sorted(score_dir.glob("backtest_equity_*.csv")):
        curves[f.stem.replace("backtest_equity_", "")] = _curve(f)
    last = next((a for a in reversed(attempts) if a.get("metrics")), None)
    if last:
        d = paths.results_dir / last["id"]
        if (d / "challenger_equity.csv").exists():
            curves[last["challenger_key"]] = _curve(d / "challenger_equity.csv")
        if (d / "champion_equity.csv").exists():
            curves[last["metrics"]["champion"].get("model_key") or last["champion_key"]] = _curve(d / "champion_equity.csv")

    lock_period = champion.get("locked_test_period") or (
        (last or {}).get("metrics", {}).get("champion", {}).get("locked_test_period"))
    spend = read_spend(paths)
    try:
        from .live_check import build as live_check

        lc = live_check(log_dir, score_dir)
    except Exception as e:  # the page must still build
        lc = {"status": "error", "notes": [str(e)[:200]]}
    esc = _read_json(paths.escalation, {}).get("stages") or []
    balances = _read_csv(log_dir / "balances.csv")
    live = [[b["run_at"][:10], round(float(b["equity"]), 2)] for b in balances if b.get("equity")]
    by_day = {d: e for d, e in live}  # last balance per day
    champ_curve = _curve(score_dir / "champion_backtest" / "equity.csv")
    if champ_curve and champ_key:
        curves[champ_key] = champ_curve
    champ_strategy = None
    for a in reversed(attempts):
        m = (a.get("metrics") or {})
        for role in ("challenger", "champion"):
            r = m.get(role) or {}
            k = r.get("model_key") or (a.get("challenger_key") if role == "challenger" else a.get("champion_key"))
            if k == champ_key and r.get("strategy"):
                champ_strategy = r["strategy"]
                break
        if champ_strategy:
            break
    lock = None
    if champ_curve:
        windows = next(((a.get("metrics") or {}).get("champion", {}).get("windows") for a in reversed(attempts)
                        if (a.get("metrics") or {}).get("champion", {}).get("windows")), None)
        if windows:
            lock = [windows[-1]["start"], windows[-1]["end"]]
    recent = [p for p in champ_curve if lock and p[0] >= lock[0]]
    index = read_index_safe()
    title = (index.get(champ_key) or {}).get("title") if champ_key else None
    bench = _read_csv(score_dir / "champion_backtest" / "benchmark.csv")
    spy_curve = [[r["date"], float(r["spy_buy_and_hold"])] for r in bench if r.get("spy_buy_and_hold")]
    if bench:
        cash_curve = [[r["date"], float(r["cash"])] for r in bench]
    elif champ_curve:  # cash needs no prices
        from datetime import date as _d
        d0 = _d.fromisoformat(champ_curve[0][0])
        cash_curve = [[d, round(100_000 * (1 + BACKTEST.risk_free_rate) ** ((_d.fromisoformat(d) - d0).days / 365), 2)]
                      for d, _ in champ_curve]
    else:
        cash_curve = []
    recent_of = lambda pts: [p for p in pts if lock and p[0] >= lock[0]]  # noqa: E731
    structures = _read_json(score_dir / "champion_backtest" / "structures.json", {})
    # The champion's own run is refreshed only by an Improve cycle. After a promotion by hand it can still be the
    # previous champion's run for a while: say whose run it is instead of labelling it with the new champion.
    bt_key = structures.get("model_key") or champ_key
    bt_stale = bool(champ_key and bt_key and bt_key != champ_key)
    bt_version = next((c.get("version") for c in reversed(champions) if c.get("model_key") == bt_key), None)
    struct_rows = []
    for st, r in (structures.get("results") or {}).items():
        mp = _money_path(r.get("curve") or [])
        if mp:
            struct_rows.append({"structure": st, "own": st == structures.get("own_structure"), "money": mp,
                                "score": r.get("wf_score"), "trades": (r.get("full") or {}).get("trades"),
                                "win_rate": (r.get("full") or {}).get("win_rate"), "curve": r.get("curve")})
    five_pct = _five_pct(score_dir, "3y", {"v7": _curve_of(score_dir, "versions.json", "risk5")})
    try:
        from .events import upcoming
        coming = upcoming()
    except Exception:
        coming = []
    summary = {
        "upcoming": coming,
        "structures": struct_rows,
        "versions": _version_lines(score_dir),
        "five_pct": five_pct,
        "research": _research(score_dir),
        # add-ons rebuilt on the current champion (regimes --base v8 --tag addons), shown as their own lines
        "addons": _addons(score_dir),
        # v9/v10 forecasts traded as call spreads, put selling and calendars, both legs on real prices (top chart only)
        "structure_study": _structure_study(score_dir),
        # every version measured the same way: agent/version_pack.py
        "pack": _pack(score_dir),
        # the champion's own backtest (refreshed by every Improve run) priced from real option bars?
        "champion_real": _champion_real(score_dir),
        "champion_real_share": _champion_real_share(score_dir),
        "benchmarks": {"spy": _money_path(spy_curve), "cash": _money_path(cash_curve),
                       "spy_recent": _money_path(recent_of(spy_curve)), "cash_recent": _money_path(recent_of(cash_curve)),
                       "cash_rate": BACKTEST.risk_free_rate},
        "chart": {"champion": champ_curve, "spy": spy_curve, "cash": cash_curve,
                  "qqq": _qqq_curve(score_dir, spy_curve),
                  "starting_model": curves.get("logreg", [])},
        "champion_key": champ_key,
        "champion_title": title or {"logreg": "Simple statistics model (logistic regression)",
                                    "lightgbm": "Decision-tree model (LightGBM)",
                                    "tft": "Neural network (Temporal Fusion Transformer)",
                                    "trend": "Trend-and-regime model"}.get(champ_key, champ_key),
        "strategy_text": describe_strategy(champion.get("strategy") or champ_strategy),
        "backtest_model_key": bt_key,
        "backtest_version": bt_version,
        "backtest_stale": bt_stale,
        "backtest": _money_path(champ_curve),
        "backtest_recent": _money_path(recent) if len(recent) > 1 else None,
        "backtest_dip_pct": _dip_pct(champ_curve),
        "backtest_invested": days_invested(_read_csv(score_dir / "champion_backtest" / "trades.csv"),
                                           [d for d, _ in champ_curve]),
        "starting_model": _money_path(curves.get("logreg", [])),
        "live": _money_path(sorted(by_day.items()), float(sorted(by_day.items())[0][1])) if len(by_day) > 1 else None,
        "live_dip_pct": _dip_pct(sorted(by_day.items())),
        "live_days": len(by_day),
        "live_first_equity": float(sorted(by_day.items())[0][1]) if by_day else None,
    }
    try:
        magic = magic8(champ_curve, champion.get("champion"), spy_curve, five_pct, BACKTEST.real_prices_from)
    except Exception as e:  # the page must still build
        magic = {"error": repr(e)[:200]}
    try:
        from .analysis import build as analyse
        analysis = analyse(score_dir, attempts, title, backtest_key=bt_key if bt_stale else None,
                           backtest_version=bt_version)
    except Exception as e:  # the page must still build
        analysis = {"headline": f"(analysis unavailable: {e})", "sections": {}}
    return {
        "analysis": analysis,
        "summary": summary,
        "magic8": magic,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "live_model": _read_json(STATE_DIR / "live_model.json", {}).get("model_key"),
        "champion": {"key": champ_key, "version": champion.get("champion"),
                     "locked": champion.get("locked"), "locked_score": champion.get("locked_score")},
        "leaderboard": leaderboard(comparison, attempts, champ_key, champions),
        "champion_history": champions,
        "attempts": [
            {"id": a.get("id"), "started_at": a.get("started_at"), "title": (a.get("plan") or {}).get("title"),
             "change_type": (a.get("plan") or {}).get("change_type"),
             "roles": {r: v.get("vendor") for r, v in (a.get("roles") or {}).items()},
             "outcome": a.get("outcome"), "outcome_label": OUTCOME_LABELS.get(a.get("outcome"), a.get("outcome")),
             "tier": a.get("tier"), "windows_won": (a.get("gate") or {}).get("windows_won"),
             "windows": (a.get("gate") or {}).get("windows"),
             "reason": a.get("reason"), "delta": (a.get("gate") or {}).get("delta"),
             "margin": (a.get("gate") or {}).get("margin"),
             "adversary": (a.get("adversary") or {}).get("summary"), "cost_usd": a.get("cost_usd"),
             "coder_rounds": a.get("coder_rounds")}
            for a in reversed(attempts)
        ],
        "stats": role_stats(attempts),
        "curves": curves,
        "locked_test_period": lock_period,
        "locked_period_uses": sum(1 for a in attempts if a.get("gate")),
        "live": {"equity": sorted(by_day.items()), "trades": len(_read_csv(log_dir / "trades.csv"))},
        "account2": {**_account2(log_dir), "judge_report": _read_json(score_dir / "judge_report.json", {})},
        "kronos": {**{k: v for k, v in _read_json(score_dir / "kronos.json", {}).items() if k != "rows"},
                   "latest": list(reversed(_read_csv(log_dir / "kronos.csv")))[:10]},
        "calibration": _read_json(score_dir / "calibration.json", {}),
        "skips": _skips(log_dir),
        "live_check": lc,
        "cycle_reports": _cycle_reports(paths),
        "promising": _read_json(score_dir / "promising.json", [])[:40],
        "groups": _groups(score_dir),
        "regimes": {k: v for k, v in _read_json(score_dir / "regimes.json", {}).items()},
        "shadow": {k: v for k, v in _read_json(score_dir / "shadow.json", {}).items()},
        "scorecard": _read_json(score_dir / "scorecard.json", {}),
        "robustness": _robustness(score_dir),
        "quarter_blocks": _quarter_blocks(score_dir),
        "study": {"train": _read_json(score_dir / "regimes_train.json", {}).get("results", []),
                  "long": _read_json(score_dir / "regimes_long.json", {}).get("results", []),
                  "long_curves": _read_json(score_dir / "versions_long.json", {}),
                  "five_pct": _five_pct(score_dir, "12y", {"v8": _curve_of(score_dir, "versions_long.json", "risk5")})},
        "skim": _read_json(score_dir / "skim.json", {}),
        "five": {"results": _read_json(score_dir / "regimes_5y.json", {}).get("results", []),
                 "generated_at": _read_json(score_dir / "regimes_5y.json", {}).get("generated_at"),
                 **_five_view(score_dir),
                 "five_pct": _five_pct(score_dir, "5y")},
        "playbook": {k: v for k, v in _read_json(score_dir / "playbook.json", {}).items() if k != "month_table"},
        "week_forecast": _read_json(score_dir / "week_forecast.json", {}),   # agent/week_forecast.py
        "tiers": esc,
        "spend": {"month": month_key(), "this_month": spend.get(month_key(), {}),
                  "cap_usd": ai_caps(paths)[0], "total_usd": total_spend(paths),
                  "total_cap_usd": ai_caps(paths)[1], "history": spend},
        # the 3-year chart below the real-price one (the top chart shows only the stretch with real option prices)
        "three": {"spy": next((c for c in (_read_json(score_dir / f, {}).get("spy") for f in
                               ["versions.json"] + sorted((f.name for f in score_dir.glob("versions_pack*_3y.json")), reverse=True)) if c), []),
                  "generated_at": _read_json(score_dir / "versions.json", {}).get("generated_at")},
        "rules": {"real_from": BACKTEST.real_prices_from, "real_only": getattr(IMPROVE, "promote_on_real_prices_only", False),
                  "min_real_share": getattr(IMPROVE, "min_real_share", None), "gate_margin": IMPROVE.gate_margin, "min_windows_won": IMPROVE.min_windows_won,
                  "wf_windows": IMPROVE.wf_windows, "holdout_tolerance": IMPROVE.holdout_tolerance,
                  "drawdown_tolerance": IMPROVE.drawdown_tolerance, "window_tolerance": IMPROVE.window_tolerance, "years": BACKTEST.years,
                  "tier_hours": IMPROVE.tier_hours, "max_risk_per_trade_pct": RISK.max_risk_per_trade_pct,
                  "daily_loss_stop_pct": RISK.daily_loss_stop_pct},
    }


def _from(curve: list, start: str) -> list[list]:
    """The curve from `start` on, restarted at $100,000 there (like the top chart)."""
    pts = [p for p in (curve or []) if p[0] >= start and p[1]]
    return [[d, round(v / pts[0][1] * 100_000, 2)] for d, v in pts] if len(pts) > 1 else []


def magic8_periods(dates: list[str], stretches: list[dict]) -> list[dict]:
    """Split the trading days into periods: the losing stretches and the stretches of time around them.
    A stretch holds the days after its start date up to and including its end date, so its result runs from the close
    on the start date to the close on the end date (the same as research/magic8.py's study)."""
    st = sorted(stretches, key=lambda x: x["from"])
    def which(d):
        return next((x for x in st if x["from"] < d <= x["to"]), None)
    out = []
    for d in sorted(dates):
        s = which(d)
        key = s["id"] if s else None
        if out and out[-1]["_key"] == key and (s or out[-1]["kind"] == "normal"):
            out[-1]["to"] = d
            continue
        if s:
            out.append({"_key": key, "kind": "stretch", "name": s.get("name") or f"Stretch {s['id']}", "why": s.get("why", ""),
                        "from": d, "to": d, "label_from": s["from"], "label_to": s["to"]})
        else:
            before = next((x for x in st if x["from"] >= d), None)
            after = [x for x in st if x["to"] < d]
            name = ("Before " + (before.get("name") or before["id"]).replace("Stretch ", "") if before and not after else
                    "After " + (after[-1].get("name") or after[-1]["id"]).replace("Stretch ", "") if after and not before else
                    "Between " + after[-1]["id"] + " and " + before["id"] if after and before else "Whole time")
            out.append({"_key": None, "kind": "normal", "name": name, "from": d, "to": d})
    for i, p in enumerate(out):
        p["id"] = f"p{i}"
        p.pop("_key")
        p.setdefault("label_from", p["from"])
        p.setdefault("label_to", p["to"])
    return out


def _period_returns(curve: list, periods: list[dict]) -> dict:
    """Each period's result for one line: value at the period's last day over the value at the previous period's last
    day (the line's first value for the first period)."""
    if not curve:
        return {}
    val = dict((d, v) for d, v in curve)
    days = sorted(val)
    out, prev = {}, curve[0][1]
    for p in periods:
        inside = [d for d in days if p["from"] <= d <= p["to"]]
        if not inside:
            continue
        end = val[inside[-1]]
        out[p["id"]] = end / prev - 1
        prev = end
    out["whole"] = curve[-1][1] / curve[0][1] - 1
    st = [p["id"] for p in periods if p["kind"] == "stretch" and p["id"] in out]
    rest = [p["id"] for p in periods if p["kind"] == "normal" and p["id"] in out]
    out["stretches"] = math.prod(1 + out[k] for k in st) - 1 if st else None
    out["rest"] = math.prod(1 + out[k] for k in rest) - 1 if rest else None
    return out


def _dip(curve: list) -> float | None:
    peak, dip = 0.0, 0.0
    for _, v in curve:
        peak = max(peak, v)
        dip = min(dip, v / peak - 1)
    return dip if curve else None


def magic8(champ_curve: list, champ_version: str | None, spy_curve: list, five_pct: list[dict], real_from: str,
           path: Path | None = None) -> dict:
    """The Magic 8 Ball section: hindsight "perfect switching" candidates (research/results/magic8.json) next to the
    current version, the best "no brakes" line on real prices and the S&P, split by the losing stretches instead of
    3-month blocks. Every line restarts at $100,000 on the first day of real option prices."""
    m = _read_json(path or MAGIC8, {})
    cands = [c for c in m.get("candidates", []) if len(c.get("curve") or []) > 1]
    if not cands:
        return {}
    v = champ_version or "current version"
    lines = [{"id": "champ", "role": "current", "name": f"{v}: this program, the current version", "short": v,
              "curve": _from(champ_curve, real_from)}]
    best = None
    for r in five_pct or []:
        c = _from(r.get("curve"), real_from)
        if r.get("real") and c and (best is None or c[-1][1] > best[1][-1][1]):
            best = (r, c)
    if best:
        lines.append({"id": "nobrakes", "role": "no_brakes", "name": f"{best[0]['name']} (the best no-brakes line on real prices)",
                      "short": f"{best[0]['id']} at 5%", "curve": best[1]})
    lines.append({"id": "spy", "role": "spy", "name": "S&P 500 (SPY), bought and held", "short": "S&P 500",
                  "curve": _from(spy_curve, real_from)})
    for c in cands:
        lines.append({"id": "m8_" + c["id"], "role": "candidate", "name": c.get("name") or c["id"],
                      "short": c.get("short") or c["id"], "curve": _from(c["curve"], real_from),
                      **{k: c.get(k) for k in ("base", "inside", "description", "timing", "source", "real_share")}})
    lines = [x for x in lines if x["curve"]]
    dates = sorted({d for x in lines for d, _ in x["curve"]})
    periods = magic8_periods(dates, m.get("stretches", []))
    for x in lines:
        x["returns"] = _period_returns(x["curve"], periods)
        x["dip"] = _dip(x["curve"])
    return {"about": m.get("about", ""), "periods": periods, "lines": lines, "from": dates[0], "to": dates[-1],
            "champion": champ_version}


def _structure_study(score_dir: Path) -> list[dict]:
    """Lines from agent/structure_study.py (research): only the new trade shapes; v9/v10 as they trade now already
    have their own lines. A line is real only if at least 90% of its trades had both legs real at entry and exit."""
    out = []
    for r in _read_json(score_dir / "structure_study.json", {}).get("lines", []):
        if r.get("structure") == "single" or not r.get("curve"):
            continue
        share = r.get("real_share")          # this line's own run (the usual start date)
        real = share is not None and share >= 0.9
        name = r.get("name") or r.get("id")
        if not real:
            name += ESTIMATED if not share else f" (partly estimated prices: {share:.1%} of trades real)"
        out.append({"id": r.get("id"), "name": name, "short": name.split(" (")[0], "curve": r["curve"],
                    "real": real, "real_share": share})
    return out


def _quarter_blocks(score_dir: Path) -> dict:
    """3-month blocks for every saved line (agent/quarter_blocks.py); never lets a broken file stop the dashboard."""
    try:
        from .quarter_blocks import build
        return build(score_dir)
    except Exception as exc:
        return {"error": repr(exc)}


def _robustness(score_dir: Path) -> dict:
    """Robustness checks (agent/robustness.py); never lets a broken file stop the dashboard."""
    try:
        from .robustness import summary
        return summary(score_dir)
    except Exception as exc:
        return {"error": repr(exc)}


def build(out_dir: Path = DOCS, **kw) -> Path:
    data = build_data(**kw)
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, default=str)
    (out_dir / "data.json").write_text(json.dumps(data, indent=1, default=str))
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", blob.replace("</", "<\\/"))
    (out_dir / "index.html").write_text(html)
    (out_dir / ".nojekyll").write_text("")
    try:   # the Switcher page (agent/switcher.py) sits next to the dashboard; never stops the dashboard
        from .switcher import build as build_switcher
        build_switcher(out_dir)
    except Exception as e:
        print(f"switcher page failed: {e!r}")
    return out_dir / "index.html"


if __name__ == "__main__":
    print(build())
