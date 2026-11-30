"""Daily Wikipedia page views as a free measure of crowd interest.

Wikipedia publishes daily page views for every article. They jump when the public suddenly gets interested in a
company. A day's count is only published after the day ends, so each row carries an `available` date (the next
calendar day) and later studies must read the table through `known_by` to avoid peeking ahead.

Run:  python -m research.crowd_attention
"""
from __future__ import annotations

import datetime
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).parent / "results"
COLUMNS = ["ticker", "day", "views", "spike", "available"]
ARTICLES = {
    "NVDA": "Nvidia",
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft",
    "SPY": "S&P 500",
    "QQQ": "Nasdaq-100",
}
WINDOW = 28  # days of history the spike is measured against
API = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
       "{article}/daily/{start}/{end}")
START = "20150701"  # the API's first day
# Generic on purpose: names the project only, no personal details.
USER_AGENT = "tradingagent-research/1.0 (paper trading research project)"
PAUSE_SECONDS = 1.0


def _empty() -> pd.DataFrame:
    return pd.DataFrame({
        "ticker": pd.Series(dtype=object), "day": pd.Series(dtype="datetime64[ns]"),
        "views": pd.Series(dtype="int64"), "spike": pd.Series(dtype=float),
        "available": pd.Series(dtype="datetime64[ns]"),
    })[COLUMNS]


def parse(answer: dict, ticker: str) -> pd.DataFrame:
    """Turn one decoded API answer into rows of ticker, day, views, spike, available."""
    items = answer.get("items") or []
    if not items:
        return _empty()
    s = pd.Series(
        [int(i["views"]) for i in items],
        index=pd.to_datetime([str(i["timestamp"])[:8] for i in items], format="%Y%m%d"),
    )
    s = s[~s.index.duplicated(keep="last")].sort_index()
    # Put on a full calendar so a missing day stays a gap (never filled in), then shift so a day is
    # compared only with the 28 days before it.
    full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
    past_mean = full.shift(1).rolling(WINDOW, min_periods=WINDOW).mean()
    spike = (full / past_mean).reindex(s.index)
    out = pd.DataFrame({"ticker": ticker, "day": s.index, "views": s.values, "spike": spike.values})
    out["available"] = out["day"] + pd.Timedelta(days=1)
    return out[COLUMNS].reset_index(drop=True)


def load(path) -> pd.DataFrame:
    """Load a folder holding one <TICKER>.json API answer per ticker."""
    frames = []
    for ticker in ARTICLES:
        f = Path(path) / f"{ticker}.json"
        if f.exists():
            frames.append(parse(json.loads(f.read_text()), ticker))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return _empty()
    return pd.concat(frames, ignore_index=True)


def known_by(table: pd.DataFrame, day) -> pd.DataFrame:
    """Rows already published on `day` (available date on or before it)."""
    return table[table["available"] <= pd.Timestamp(day)].copy()


def _fetch(ticker: str, end: str) -> dict:
    article = urllib.parse.quote(ARTICLES[ticker].replace(" ", "_"), safe="")
    req = urllib.request.Request(API.format(article=article, start=START, end=end),
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())


def summary(table: pd.DataFrame, error: str | None = None) -> str:
    lines = [
        "# Crowd attention: Wikipedia page views", "",
        "A page view is one visit to a Wikipedia article. When the public suddenly gets interested in a "
        "company, visits to its Wikipedia article jump. A **spike** is a day's page views divided by the "
        f"average of the previous {WINDOW} days (only earlier days are used). A spike of 1.0 means a normal "
        "day; 4.0 means four times the usual interest.", "",
        "Each day's count is only published after the day ends, so it counts as known from the next day.", "",
    ]
    if error:
        lines.append(f"Wikipedia could not be reached, so nothing was saved this time ({error}).")
    if not table.empty:
        for ticker, g in table.dropna(subset=["spike"]).groupby("ticker"):
            lines += [f"## {ticker} ({ARTICLES[ticker]})", ""]
            for _, r in g.nlargest(5, "spike").iterrows():
                lines.append(f"- {r['day']:%Y-%m-%d}: {r['spike']:.1f}x the usual ({int(r['views'])} page views)")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    end = (datetime.date.today() - datetime.timedelta(days=1)).strftime("%Y%m%d")
    frames, error = [], None
    for n, ticker in enumerate(ARTICLES):
        if n:
            time.sleep(PAUSE_SECONDS)  # be polite to the free service
        try:
            frames.append(parse(_fetch(ticker, end), ticker))
        except (urllib.error.URLError, OSError, ValueError) as e:
            error = f"{ticker}: {e}"
            break
    RESULTS.mkdir(parents=True, exist_ok=True)
    if error or not any(len(f) for f in frames):
        (RESULTS / "crowd_attention.md").write_text(summary(_empty(), error or "no data came back"))
        return
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(RESULTS / "crowd_attention.csv", index=False)
    (RESULTS / "crowd_attention.md").write_text(summary(table))


if __name__ == "__main__":
    main()
