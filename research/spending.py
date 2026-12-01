"""Plain-English page of what the AI has cost each month.

Reads scores/ai_spend.json (read only) and writes spending.md / spending.json.
Limits are imported from agent.config so this page can never disagree with the real cap.
Run: python -m research.spending [--file PATH] [--out DIR]
"""
import argparse
import calendar
import json
from pathlib import Path

from agent.config import IMPROVE

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "scores" / "ai_spend.json"
DEFAULT_OUT = ROOT / "research" / "results"


def limit_for(month: str) -> float:
    overrides = dict(IMPROVE.monthly_ai_budget_overrides)
    return float(overrides.get(month, IMPROVE.monthly_ai_budget_usd))


def _usd(x: float) -> str:
    return f"${x:,.2f}"


def _limit_txt(x: float) -> str:
    return f"${x:,.0f}" if float(x).is_integer() else _usd(x)


def _name(month: str) -> str:
    try:
        y, m = month.split("-")
        return f"{calendar.month_name[int(m)]} {y}"
    except (ValueError, IndexError):
        return month


def _calls(block: dict) -> int:
    return sum(int(v.get("calls", 0)) for v in (block or {}).values())


def _table(block: dict) -> list:
    rows = [{"name": k, "usd": float(v.get("usd", 0.0)), "calls": int(v.get("calls", 0))}
            for k, v in (block or {}).items()]
    return sorted(rows, key=lambda r: -r["usd"])


def build(data: dict) -> dict:
    months = []
    for month in sorted(data):
        rec = data[month] or {}
        total = float(rec.get("total_usd", 0.0))
        lim = limit_for(month)
        months.append({
            "month": month, "total_usd": total, "limit_usd": lim,
            "share_used_pct": round(100 * total / lim, 1) if lim else 0.0,
            "calls": _calls(rec.get("by_vendor")),
        })
    latest = months[-1]["month"] if months else None
    rec = (data.get(latest) or {}) if latest else {}
    return {"months": months, "latest": latest,
            "by_vendor": _table(rec.get("by_vendor")), "by_role": _table(rec.get("by_role"))}


def render(r: dict) -> str:
    if not r["months"]:
        return "# What the AI has cost\n\nThere is no spending recorded yet.\n"
    cur = r["months"][-1]
    summary = (f"In {_name(cur['month'])} the AI has cost {_usd(cur['total_usd'])} of its "
               f"{_limit_txt(cur['limit_usd'])} limit ({cur['share_used_pct']:g}%).")
    if r["by_vendor"] and r["by_vendor"][0]["usd"] > 0:
        v = r["by_vendor"][0]
        job = r["by_role"][0]["name"] if r["by_role"] else "n/a"
        summary += f" The biggest cost is {v['name']} at {_usd(v['usd'])}, mostly the {job} job."
    else:
        summary += " Nothing has been spent on any company or job yet."
    out = ["# What the AI has cost", "", summary, "", "## Month by month", "",
           "| Month | Spent | Limit | Share of limit used | AI calls |", "| --- | --- | --- | --- | --- |"]
    for m in r["months"]:
        out.append(f"| {_name(m['month'])} ({m['month']}) | {_usd(m['total_usd'])} | "
                   f"{_limit_txt(m['limit_usd'])} | {m['share_used_pct']:g}% | {m['calls']} |")
    for title, key, col in (("By company", "by_vendor", "Company"), ("By job", "by_role", "Job")):
        out += ["", f"## {title}, {_name(r['latest'])} (largest first)", "",
                f"| {col} | Spent | AI calls |", "| --- | --- | --- |"]
        out += [f"| {x['name']} | {_usd(x['usd'])} | {x['calls']} |" for x in r[key]]
    out += ["", "## Good to know", "",
            "A token is a small chunk of text, roughly three-quarters of a word. The AI is paid for by the "
            "token, both for what we send it and for what it writes back.", "",
            "This page covers the improvement loop and the live AI judges only. The coding pipeline has its "
            "own $10 limit, shown on the progress page.", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", default=str(DEFAULT_FILE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(a.file)
    msg = None
    data = {}
    if not path.exists():
        msg = f"Spending file not found: {path}. Nothing to report yet."
    else:
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict):
                raise ValueError("not a month-by-month record")
        except (ValueError, OSError):
            msg = f"Could not read the spending file {path}, so there is no report."
    if msg:
        print(msg)
        (out / "spending.md").write_text(f"# What the AI has cost\n\n{msg}\n")
        (out / "spending.json").write_text(json.dumps({"error": msg}, indent=2))
        return 0
    r = build(data)
    (out / "spending.md").write_text(render(r))
    (out / "spending.json").write_text(json.dumps(r, indent=2))
    print(f"Wrote {out / 'spending.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
