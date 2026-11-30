"""Trump's Truth Social posts about tariffs, chips and the stock market, dated by when they were posted.

Each post gets a `usable_day`: the first trading day we could have acted on it. Our trades are placed near the
close, so a post made at or after 3:30 pm New York time (or on a weekend or market holiday) only counts from the
next trading day. On the market's half days, which close at 1 pm, the cut-off is 12:30 pm instead. A later study
must read this table through `known_by` so it never peeks at a post too early.

Run:  python -m research.trump_posts
"""
from __future__ import annotations

import datetime
import http.client
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from agent import events

# Free public archives of the posts, tried in order. Change these if a source moves.
SOURCES = [
    "https://ix.cnn.io/data/truth-social/truth_archive.json",
]

# Word lists for each topic. Matching ignores letter case and needs whole words; plurals ("Tariffs", "Chips")
# count too. A post that matches two topics is one row, e.g. topic "tariff+chips".
TOPIC_WORDS = {
    "tariff": ["tariff", "tariffed", "reciprocal tax", "trade war"],
    "chips": ["chip", "chipmaker", "semiconductor", "nvidia"],
    "market": ["stock market", "market", "stocks", "dow jones", "nasdaq", "wall street"],
}

RESULTS = Path(__file__).parent / "results"
START = pd.Timestamp("2024-01-01", tz="America/New_York")
NY = "America/New_York"
CUTOFF = datetime.time(15, 30)  # our trades go in near the close; a post from 3:30 pm on is too late that day
# Half days close at 1 pm instead of 4 pm, so the cut-off moves to 30 minutes before that close.
HALF_DAY_CUTOFF = datetime.time(12, 30)
# Generic on purpose: names the project only, no personal details.
USER_AGENT = "tradingagent-research/1.0 (paper trading research project)"
COLUMNS = ["posted_at", "text", "url", "topic", "usable_day", "id"]


def _pattern(words: list[str]) -> re.Pattern:
    alts = [re.escape(w).replace(r"\ ", r"\s+") for w in words]
    return re.compile(r"\b(?:" + "|".join(alts) + r")(?:s|es)?\b", re.IGNORECASE)


TOPICS = {name: _pattern(words) for name, words in TOPIC_WORDS.items()}


def _empty() -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})
    out["posted_at"] = pd.Series(dtype=f"datetime64[ns, {NY}]")
    out["usable_day"] = pd.Series(dtype="datetime64[ns]")
    return out[COLUMNS]


def _topic(text: str) -> str:
    return "+".join(name for name, pat in TOPICS.items() if pat.search(text))


def _ny_time(value) -> pd.Timestamp | None:
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    if ts is pd.NaT:
        return None
    # A time with no zone is taken as New York time; the archive normally gives UTC.
    return ts.tz_localize(NY) if ts.tzinfo is None else ts.tz_convert(NY)


def _next_trading_day(day: datetime.date) -> datetime.date:
    """`day` itself if the market trades that day, otherwise the next day it does."""
    out = np.busday_offset(np.datetime64(day, "D"), 0, roll="forward", holidays=events.holidays())
    return pd.Timestamp(out).date()


def is_half_day(day: datetime.date) -> bool:
    """Days the stock market closes at 1 pm: the day after Thanksgiving, and Christmas Eve and July 3rd when the
    market is open on them. The shared holiday list has no early closes, so this small rule lives here."""
    if _next_trading_day(day) != day:
        return False
    if day.month == 11 and day.weekday() == 4:
        # Thanksgiving is the fourth Thursday of November, so the Friday after it falls on the 23rd to 29th.
        return 23 <= day.day <= 29
    return (day.month, day.day) in {(12, 24), (7, 3)}


def cutoff(day: datetime.date) -> datetime.time:
    return HALF_DAY_CUTOFF if is_half_day(day) else CUTOFF


def usable_day(posted: pd.Timestamp) -> datetime.date:
    """First trading day whose cut-off (3:30 pm, or 12:30 pm on a half day) comes after the post."""
    day = _next_trading_day(posted.date())
    if day == posted.date() and posted.time() >= cutoff(day):
        day = _next_trading_day(day + datetime.timedelta(days=1))
    return day


def parse(posts: list) -> pd.DataFrame:
    """One row per on-topic post that has text and a post time."""
    rows, seen = [], set()
    for post in posts or []:
        if not isinstance(post, dict):
            continue
        text = post.get("content") or ""
        posted = _ny_time(post.get("created_at")) if post.get("created_at") else None
        # Without an id, two posts are only the same if both their time and their text match.
        key = ("id", str(post["id"])) if post.get("id") else ("time+text", str(post.get("created_at")), text)
        if not text.strip() or posted is None or key in seen:
            continue
        topic = _topic(text)
        if not topic:
            continue
        seen.add(key)
        rows.append({"posted_at": posted, "text": text, "url": post.get("url") or "", "topic": topic,
                     "usable_day": pd.Timestamp(usable_day(posted)), "id": str(post.get("id") or "")})
    if not rows:
        return _empty()
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["posted_at"] = pd.to_datetime(out["posted_at"], utc=True).dt.tz_convert(NY)
    out["usable_day"] = pd.to_datetime(out["usable_day"])
    return out.sort_values("posted_at").reset_index(drop=True)


def load(path) -> pd.DataFrame:
    """Read a saved archive file (a JSON list of posts)."""
    return parse(json.loads(Path(path).read_text()))


def known_by(table: pd.DataFrame, day) -> pd.DataFrame:
    """Posts whose usable day is on or before `day` (a date, a Timestamp or "YYYY-MM-DD" text)."""
    day = pd.Timestamp(pd.Timestamp(day).date())
    usable = pd.to_datetime(table["usable_day"])
    return table[usable <= day].copy()


def _download() -> pd.DataFrame:
    errors = []
    for url in SOURCES:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                posts = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
            errors.append(f"{url}: {e}")
            continue
        if not isinstance(posts, list):
            errors.append(f"{url}: the answer was not a list of posts")
            continue
        return parse(posts)
    raise ValueError("; ".join(errors) or "no sources listed")


def summary(table: pd.DataFrame, error: str | None = None, today: datetime.date | None = None) -> str:
    today = today or datetime.date.today()
    lines = [
        "# Trump's Truth Social posts about tariffs, chips and the stock market", "",
        "These are Donald Trump's posts on **Truth Social** that mention tariffs (**tariff**), computer chips "
        "or semiconductors (**chips**), or the stock market (**market**), found by simple word matching. "
        "One post can be about two topics.", "",
        "## Why a post only counts from its usable day", "",
        "Our trades are placed near the close of the trading day. A post made at 3:30 pm New York time or later "
        "came too late to act on that day, so its **usable day** is the next trading day. On the market's half "
        "days (the day after Thanksgiving, Christmas Eve and July 3rd) the market shuts at 1 pm, so there the "
        "cut-off is 12:30 pm instead. A post made on a "
        "weekend (Saturday or Sunday) or a market holiday is also only usable on the next trading day. A post "
        "made before the cut-off on a trading day is usable the same day. A study must never use a post before its "
        "usable day, or it would be trading on news it could not yet have seen.", "",
    ]
    if error:
        lines += [f"The post archive could not be reached, so nothing new was saved this time ({error}).", ""]
        return "\n".join(lines)
    lines += [f"In total {len(table)} posts on these topics were found since January 2024.", "",
              "## Posts per topic per month since January 2024", "",
              "| Month | Tariff | Chips | Market |", "| --- | --- | --- | --- |"]
    month = pd.to_datetime(table["posted_at"], utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.to_period("M")
    topic = table["topic"].astype(str)
    for m in pd.period_range(pd.Period("2024-01", "M"), pd.Period(today, "M"), freq="M"):
        in_m = month == m
        counts = [int((in_m & topic.str.contains(t)).sum()) for t in ("tariff", "chips", "market")]
        lines.append(f"| {m.strftime('%B %Y')} | {counts[0]} | {counts[1]} | {counts[2]} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        table = _download()
    except ValueError as e:
        # Keep any earlier CSV: a failed download should not wipe good data.
        (RESULTS / "trump_posts.md").write_text(summary(_empty(), error=str(e)))
        return
    table = table[table["posted_at"] >= START].reset_index(drop=True)
    saved = table.assign(usable_day=table["usable_day"].dt.strftime("%Y-%m-%d"))
    saved.to_csv(RESULTS / "trump_posts.csv", index=False)
    (RESULTS / "trump_posts.md").write_text(summary(table))


if __name__ == "__main__":
    main()
