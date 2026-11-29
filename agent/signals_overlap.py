"""Do the other crowd-mood readings flag the same scary weeks as Google's 'stock market crash' searches?
(research only)   python -m agent.signals_overlap  ->  scores/signals_overlap.json

A trading week counts as flagged by a reading when the reading (as known at that day's close) crossed its
threshold on any day of the week. Compared from Jan 2024 (the real-price period) on Google's single-term series.
"""
from __future__ import annotations

import json

import pandas as pd

from .config import ROOT
from .signals import SIG_DIR, reading

CHECKS = {
    "google_weekly_2x": ("google_trends_single.csv", "stock market crash", 2.0, dict(how="ratio", win=1, base=26, lag=8)),
    "wiki_crash_2x": ("wiki_views.csv", "Stock_market_crash", 2.0, {}),
    "wiki_crash_1.5x": ("wiki_views.csv", "Stock_market_crash", 1.5, {}),
    "wiki_recession_2x": ("wiki_views.csv", "Recession", 2.0, {}),
    "news_crash_2x": ("gdelt_news.csv", "crash_share", 2.0, {}),
    "news_gloom_2sd": ("gdelt_news.csv", "market_tone", 2.0, dict(how="low")),
    "aaii_bear_50pct": ("aaii.csv", "bearish", 0.5, dict(how="level")),
    "aaii_bear_1.5x": ("aaii.csv", "bearish", 1.5, dict(win=1, base=26)),
}


def weeks(name: str) -> set | None:
    f, col, x, kw = CHECKS[name]
    r = reading(f, col, **kw)
    if r.empty:
        return None
    days = pd.bdate_range("2024-01-01", pd.Timestamp.today().normalize())
    v = r.reindex(r.index.union(days)).ffill(limit=12).reindex(days)
    hit = v[v >= x]
    return {str((d - pd.Timedelta(days=d.weekday())).date()) for d in hit.index}


def main() -> int:
    w = {k: weeks(k) for k in CHECKS}
    g = w["google_weekly_2x"] or set()
    out = {"google_weeks": sorted(g), "readings": {}}
    for k, s in w.items():
        if s is None:
            out["readings"][k] = "no data"
            continue
        both = s & g
        out["readings"][k] = {"weeks_flagged": len(s), "also_flagged_by_google": len(both),
                              "share_of_google_weeks_caught": round(len(both) / len(g), 2) if g else None,
                              "weeks": sorted(s)}
        print(f"{k:20s} flagged {len(s):3d} weeks, {len(both):2d} of Google's {len(g)}")
    (ROOT / "scores" / "signals_overlap.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
