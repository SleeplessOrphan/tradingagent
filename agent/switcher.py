"""The Switcher page: docs/switcher.html (one self-contained page, built next to the dashboard).

Kirsten's design (1 Dec 2026): pick a BASE version and one or more GROWTH candidates. The page reads the base's own
day-by-day money curve, marks every stretch where it falls, goes flat or only rises slowly (the "gaps"), and fills
each gap with whichever growth candidate earned the most there. It also tries a same-day rule (no hindsight) and lets
you place your own switch dates on the chart. All the maths runs in the browser (agent/switcher_template.html), so
any base and any mix of candidates can be tried without a new build.

Data: research/results/switcher.json (made by research/switcher.py): day-by-day values of $100,000 for each version
and each growth candidate, from the first day of real option prices (2 Jan 2024). Only money curves are saved, never
option prices, so the file is safe for the public repo. The current champion's curve is read fresh from
scores/champion_backtest/equity.csv, so the page follows the champion automatically.

Display and research only: nothing here changes live trading.

    python -m agent.switcher
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from .config import BACKTEST, ROOT, SCORE_DIR

DOCS = ROOT / "docs"
TEMPLATE = Path(__file__).resolve().parent / "switcher_template.html"
DATA = ROOT / "research" / "results" / "switcher.json"


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _curve_csv(path: Path) -> list[list]:
    """[[date, value], ...] from a CSV with a date column and a value column."""
    try:
        with path.open() as fh:
            rows = list(csv.reader(fh))
    except OSError:
        return []
    out = []
    for r in rows[1:]:
        try:
            out.append([r[0][:10], round(float(r[1]), 2)])
        except (IndexError, ValueError):
            continue
    return out


def _from(curve: list, start: str) -> list[list]:
    """The curve from `start` on, restarted at $100,000 there."""
    pts = [p for p in (curve or []) if p[0] >= start and p[1]]
    return [[d, round(v / pts[0][1] * 100_000, 2)] for d, v in pts] if len(pts) > 1 else []


def build_data(score_dir: Path = SCORE_DIR, data_path: Path = DATA, spy_curve: list | None = None) -> dict:
    """Everything the page needs: the books (versions, ideas, cash) and the S&P, all from the first real-price day."""
    raw = _read_json(data_path, {})
    start = raw.get("from") or BACKTEST.real_prices_from
    champ = _read_json(score_dir / "champion.json", {}).get("champion")
    books = []
    for b in raw.get("books", []):
        curve = b.get("curve") or []
        if champ and b.get("id") == champ:          # the champion's own, always-fresh replay
            fresh = _curve_csv(score_dir / "champion_backtest" / "equity.csv")
            curve = fresh or curve
        curve = _from(curve, start)
        if curve:
            books.append({**{k: v for k, v in b.items() if k != "curve"}, "curve": curve,
                          "champion": bool(champ and b.get("id") == champ)})
    if champ and not any(b["id"] == champ for b in books):
        fresh = _from(_curve_csv(score_dir / "champion_backtest" / "equity.csv"), start)
        if fresh:
            books.insert(0, {"id": champ, "kind": "version", "name": f"{champ}: the current champion", "short": champ,
                             "description": "The current champion's own replay on real prices.", "curve": fresh,
                             "champion": True})
    if spy_curve is None:
        spy_curve = _curve_csv(score_dir / "champion_backtest" / "benchmark.csv")
    return {"about": raw.get("about", ""), "from": start, "champion": champ, "books": books,
            "spy": _from(spy_curve, start), "ideas_end": raw.get("ideas_end"),
            "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat()}


def build(out_dir: Path = DOCS, **kw) -> Path:
    data = build_data(**kw)
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, separators=(",", ":"), default=str)
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", blob.replace("</", "<\\/"))
    out = out_dir / "switcher.html"
    out.write_text(html)
    return out


if __name__ == "__main__":
    print(build())
