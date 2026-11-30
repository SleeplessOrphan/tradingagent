"""Task 71: Trump's Truth Social posts about tariffs, chips and markets, dated by when they were posted.

Expected module: research/trump_posts.py (run as `python -m research.trump_posts`) with
  SOURCES        a list (at the top of the file) of the archive web addresses (strings starting with "http"),
                 for example CNN's https://ix.cnn.io/data/truth-social/truth_archive.json. main() downloads SOURCES[0]
                 (it may fall back to later ones).
  TOPIC_WORDS    the word lists (at the top of the file), a dict with exactly the keys "tariff", "chips", "market",
                 each a non-empty list of words (any letter case); "tariff" is one of the tariff words.
  RESULTS        Path of the results folder (research/results); tests point it at a temporary folder.
  parse(posts)   -> DataFrame. `posts` is the decoded archive: a JSON list of post objects with the fields
                 id, created_at (UTC time, e.g. "2025-04-02T20:45:00.000Z"), content (the text; may be "" or null),
                 url, plus others to ignore. An empty list gives an empty table that still has the columns.
  load(path)     -> the same table, read from a saved archive file (str or Path).
  known_by(table, day) -> rows whose usable_day is on or before `day` (str, date or Timestamp). It must also work on
                 the table read back from the saved CSV (dates as text), must not change the table it is given,
                 and returns the same columns.
  main()         downloads with urllib.request.urlopen (called with a urllib.request.Request carrying a generic
                 User-Agent that names the project, "tradingagent", and has no email or personal name), keeps
                 on-topic posts from January 2024 onwards (by New York post time), and saves RESULTS/trump_posts.csv
                 and RESULTS/trump_posts.md. It may be called with no arguments (tests also set sys.argv).
                 If the source cannot be reached or sends back something that is not a list of posts, it writes a
                 plain message in RESULTS/trump_posts.md instead of crashing.

Table columns (others may be added):
  posted_at    the post time converted to New York time (a time-zone-aware time in America/New_York; a time with no
               time zone is read as New York time).
  text         the post's text.
  url          the post's web address.
  topic        "tariff", "chips" or "market" from word matching on the text, ignoring letter case and whole words
               (so plurals like "Tariffs", "Chips", "Semiconductors" count). A post matching two topics stays ONE row
               whose topic names at least one of them. Posts with no topic are left out of the table.
  usable_day   the first trading day we could have acted on the post: the same day if it was posted before 3:30 pm
               New York time on a trading day, otherwise the next trading day. Exactly 3:30:00 pm is NOT before
               3:30 pm. Trading days are Monday to Friday except NYSE market holidays (agent.events.holidays(), e.g.
               Good Friday). Any date-like value (a date, a midnight Timestamp or "YYYY-MM-DD" text) is accepted.
One row per post: a post listed twice (same id and url) is one row; a post with no created_at is left out (it can
never be dated); a post with empty or missing text is left out.

The saved sample is tests/fixtures/issue_71/truth_archive.json (made-up posts in the archive's format; the task asked
for one post after 3:30 pm and one on a Saturday, and it has several of each). On-topic posts (New York time):
  id ...01 tariff  Wed 2025-04-02 16:45  -> Thu 2025-04-03   (after 3:30 pm; listed twice)
  id ...02 tariff  Sat 2025-04-05 10:00  -> Mon 2025-04-07   (Saturday)
  id ...03 market  Wed 2025-04-09 13:18  -> Wed 2025-04-09
  id ...04 chips   Mon 2025-04-14 15:45  -> Tue 2025-04-15   (summer time: 19:45 UTC)
  id ...05 tariff  Thu 2025-04-17 16:00  -> Mon 2025-04-21   (next day is Good Friday, a market holiday)
  id ...06 market  Fri 2025-04-18 11:00  -> Mon 2025-04-21   (Good Friday)
  id ...07 tariff  Mon 2025-05-12 15:30:00 -> Tue 2025-05-13 (exactly 3:30 pm)
  id ...08 chips   Wed 2025-05-14 15:29:59 -> Wed 2025-05-14 (one second before 3:30 pm)
  id ...09 tariff  Wed 2025-01-15 15:15  -> Wed 2025-01-15   (winter time: 20:15 UTC)
  id ...10 market  Fri 2025-03-07 16:00  -> Mon 2025-03-10   (winter time, Friday after 3:30 pm)
  id ...11 tariff  Sun 2025-04-06 19:30  -> Mon 2025-04-07   (Sunday)
  id ...12 tariff  Mon 2025-04-07 21:30  -> Tue 2025-04-08   (already Tuesday in UTC)
  id ...13 tariff and chips  Wed 2025-08-06 14:00 -> Wed 2025-08-06
  id ...15 market  Tue 2024-01-02 11:00  -> Tue 2024-01-02
  id ...14 tariff  Wed 2023-11-15 10:00  -> Wed 2023-11-15   (before 2024: load may keep it, main must drop it)
Left out: ...20, ...21, ...25 (about other things), ...22 (empty text), ...23 (null text), ...24 (no created_at).
Posts per topic in April 2025: tariff 5, market 2, chips 1.
"""
from __future__ import annotations

import datetime
import io
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from agent import events
from research import trump_posts as tp   # expected module: research/trump_posts.py

SAMPLE = Path(__file__).parent / "fixtures" / "issue_71" / "truth_archive.json"
COLS = ["posted_at", "text", "url", "topic", "usable_day"]
NY = "America/New_York"
BASE = "https://truthsocial.com/@realDonaldTrump/1140000000000000"

# id suffix -> (topic, New York post time, usable day)
EXPECT = {
    "01": ("tariff", "2025-04-02 16:45:00", "2025-04-03"),
    "02": ("tariff", "2025-04-05 10:00:00", "2025-04-07"),
    "03": ("market", "2025-04-09 13:18:00", "2025-04-09"),
    "04": ("chips", "2025-04-14 15:45:00", "2025-04-15"),
    "05": ("tariff", "2025-04-17 16:00:00", "2025-04-21"),
    "06": ("market", "2025-04-18 11:00:00", "2025-04-21"),
    "07": ("tariff", "2025-05-12 15:30:00", "2025-05-13"),
    "08": ("chips", "2025-05-14 15:29:59", "2025-05-14"),
    "09": ("tariff", "2025-01-15 15:15:00", "2025-01-15"),
    "10": ("market", "2025-03-07 16:00:00", "2025-03-10"),
    "11": ("tariff", "2025-04-06 19:30:00", "2025-04-07"),
    "12": ("tariff", "2025-04-07 21:30:00", "2025-04-08"),
    "13": ("tariff+chips", "2025-08-06 14:00:00", "2025-08-06"),
    "15": ("market", "2024-01-02 11:00:00", "2024-01-02"),
}
OLD = "14"                                    # on topic but posted in 2023
OLD_EXPECT = ("tariff", "2023-11-15 10:00:00", "2023-11-15")
LEFT_OUT = ["20", "21", "22", "23", "24", "25"]


def U(suffix: str) -> str:
    return BASE + suffix


def _ny(v) -> pd.Timestamp:
    ts = pd.Timestamp(v)
    if ts.tzinfo is None:
        ts = ts.tz_localize(NY)               # a time without a zone is read as New York time
    return ts.tz_convert(NY)


def _day(v) -> datetime.date:
    return pd.Timestamp(v).date()


def _trading(d: datetime.date) -> bool:
    hol = set(pd.to_datetime(events.holidays()).date)
    return d.weekday() < 5 and d not in hol


@pytest.fixture(scope="module")
def table():
    return tp.load(SAMPLE)


@pytest.fixture(scope="module")
def recent(table):
    """The loaded table without the 2023 post (load may or may not keep it)."""
    return table[table["url"] != U(OLD)].reset_index(drop=True)


def _row(t, suffix):
    r = t[t["url"] == U(suffix)]
    assert len(r) == 1, suffix
    return r.iloc[0]


# ---------- loading the saved sample ----------

def test_columns_and_one_row_per_on_topic_post(table, recent):
    assert set(COLS) <= set(table.columns)
    assert table["url"].is_unique                       # the post listed twice is one row
    assert sorted(recent["url"]) == sorted(U(s) for s in EXPECT)
    assert len(table) in (len(EXPECT), len(EXPECT) + 1)  # + the 2023 post if load keeps it
    assert set(table["url"]) <= {U(s) for s in EXPECT} | {U(OLD)}


def test_off_topic_empty_and_undated_posts_are_left_out(table):
    urls = set(table["url"])
    for s in LEFT_OUT:
        assert U(s) not in urls, s
    text = " ".join(table["text"].astype(str)).lower()
    assert "thanksgiving" not in text and "stanley cup" not in text and "army navy" not in text


def test_load_accepts_str_path_and_parse_accepts_list(table):
    t1 = tp.load(str(SAMPLE))
    t2 = tp.parse(json.loads(SAMPLE.read_text()))
    assert sorted(t1["url"]) == sorted(t2["url"]) == sorted(table["url"])


def test_text_and_url_kept(table):
    r = _row(table, "01")
    assert "LIBERATION DAY" in str(r["text"])
    assert r["url"] == U("01")
    assert "Semiconductor plants" in str(_row(table, "04")["text"])


def test_post_time_is_converted_to_new_york_time(table, recent):
    for s, (_, when, _) in EXPECT.items():
        got = _ny(_row(table, s)["posted_at"])
        assert got == pd.Timestamp(when, tz=NY), s
        # the wall-clock hour is New York's, not UTC's
        assert got.tz_localize(None) == pd.Timestamp(when), s
    # a zone-aware column must be in New York time, not left in UTC
    col = recent["posted_at"]
    if isinstance(col.dtype, pd.DatetimeTZDtype):
        assert "New_York" in str(col.dt.tz)


def test_topics_from_word_matching(table):
    for s, (topic, _, _) in EXPECT.items():
        if "+" in topic:
            continue
        assert _row(table, s)["topic"] == topic, s
    both = str(_row(table, "13")["topic"]).lower()
    assert "tariff" in both or "chips" in both
    single = table[table["url"] != U("13")]
    assert set(single["topic"]) == {"tariff", "chips", "market"}


def test_topic_words_and_sources_at_top():
    assert isinstance(tp.TOPIC_WORDS, dict)
    assert set(tp.TOPIC_WORDS) == {"tariff", "chips", "market"}
    for name, words in tp.TOPIC_WORDS.items():
        assert len(words) >= 1, name
    assert "tariff" in [str(w).lower() for w in tp.TOPIC_WORDS["tariff"]]
    assert isinstance(tp.SOURCES, list) and tp.SOURCES
    assert all(isinstance(u, str) and u.startswith("http") for u in tp.SOURCES)


def test_empty_and_off_topic_only_give_empty_table_with_columns():
    t = tp.parse([])
    assert t.empty and set(COLS) <= set(t.columns)
    posts = json.loads(SAMPLE.read_text())
    off = [p for p in posts if p["id"].endswith(("20", "21", "22", "23", "24", "25"))]
    t = tp.parse(off)
    assert t.empty and set(COLS) <= set(t.columns)


def test_single_post():
    posts = json.loads(SAMPLE.read_text())
    one = [p for p in posts if p["id"].endswith("09")]
    t = tp.parse(one)
    assert len(t) == 1
    r = t.iloc[0]
    assert r["topic"] == "tariff" and r["url"] == U("09")
    assert _day(r["usable_day"]) == datetime.date(2025, 1, 15)


# ---------- usable_day: after 3:30 pm, weekends and holidays roll to the next trading day ----------

def test_usable_day_of_every_post(table):
    for s, (_, _, day) in EXPECT.items():
        assert _day(_row(table, s)["usable_day"]) == datetime.date.fromisoformat(day), s


def test_post_after_3_30_pm_is_usable_next_trading_day(table):
    # Wednesday 2 April 2025 at 4:45 pm New York time: too late for that day's trades
    assert _day(_row(table, "01")["usable_day"]) == datetime.date(2025, 4, 3)
    # Monday 14 April 2025 at 3:45 pm (19:45 UTC in summer time)
    assert _day(_row(table, "04")["usable_day"]) == datetime.date(2025, 4, 15)
    # Friday 7 March 2025 at 4:00 pm (winter time) -> the Monday after
    assert _day(_row(table, "10")["usable_day"]) == datetime.date(2025, 3, 10)
    # Monday 7 April 2025 at 9:30 pm New York, already Tuesday in UTC -> Tuesday
    assert _day(_row(table, "12")["usable_day"]) == datetime.date(2025, 4, 8)


def test_exactly_3_30_pm_is_too_late_but_one_second_before_is_not(table):
    assert _day(_row(table, "07")["usable_day"]) == datetime.date(2025, 5, 13)
    assert _day(_row(table, "08")["usable_day"]) == datetime.date(2025, 5, 14)


def test_winter_time_post_before_3_30_pm_is_same_day(table):
    # 20:15 UTC on 15 January 2025 is 3:15 pm in New York (5 hours behind in winter, not 4)
    assert _day(_row(table, "09")["usable_day"]) == datetime.date(2025, 1, 15)


def test_weekend_post_is_usable_on_monday(table):
    assert _day(_row(table, "02")["usable_day"]) == datetime.date(2025, 4, 7)   # Saturday morning
    assert _day(_row(table, "11")["usable_day"]) == datetime.date(2025, 4, 7)   # Sunday evening


def test_market_holiday_is_skipped(table):
    # Good Friday 18 April 2025: markets closed
    assert _day(_row(table, "06")["usable_day"]) == datetime.date(2025, 4, 21)
    # Thursday 17 April after 3:30 pm: the next day is Good Friday, so Monday
    assert _day(_row(table, "05")["usable_day"]) == datetime.date(2025, 4, 21)


def test_usable_day_is_always_a_trading_day_never_before_the_post(table):
    for _, r in table.iterrows():
        d = _day(r["usable_day"])
        posted = _ny(r["posted_at"])
        assert _trading(d), r["url"]
        assert d >= posted.date(), r["url"]
        cutoff = pd.Timestamp(d.isoformat() + " 15:30", tz=NY)
        assert posted < cutoff, r["url"]          # posted before 3:30 pm on its usable day
        # and it is the FIRST such day: on any earlier trading day the post did not exist before 3:30 pm
        prev = d - datetime.timedelta(days=1)
        while not _trading(prev):
            prev -= datetime.timedelta(days=1)
        assert posted >= pd.Timestamp(prev.isoformat() + " 15:30", tz=NY), r["url"]


# ---------- known_by: never a post before its usable day ----------

def test_known_by_hides_after_close_post_on_its_own_day(table):
    # posted Wednesday 2 April 2025 at 4:45 pm: not usable on the 2nd, even late that evening
    for day in ("2025-04-02", datetime.date(2025, 4, 2), pd.Timestamp("2025-04-02 23:59")):
        assert U("01") not in set(tp.known_by(table, day)["url"]), day
    assert U("01") in set(tp.known_by(table, "2025-04-03")["url"])         # boundary: usable day counts


def test_known_by_hides_weekend_and_holiday_posts_until_next_trading_day(table):
    for day in ("2025-04-05", "2025-04-06"):
        got = set(tp.known_by(table, day)["url"])
        assert U("02") not in got and U("11") not in got, day
    got = set(tp.known_by(table, "2025-04-07")["url"])
    assert U("02") in got and U("11") in got
    for day in ("2025-04-17", "2025-04-18", "2025-04-19", "2025-04-20"):
        got = set(tp.known_by(table, day)["url"])
        assert U("05") not in got and U("06") not in got, day
    got = set(tp.known_by(table, pd.Timestamp("2025-04-21"))["url"])
    assert U("05") in got and U("06") in got


def test_known_by_never_returns_a_post_before_its_usable_day(table):
    day = datetime.date(2023, 11, 1)
    while day <= datetime.date(2025, 9, 1):
        got = tp.known_by(table, day)
        want = {r["url"] for _, r in table.iterrows() if _day(r["usable_day"]) <= day}
        assert set(got["url"]) == want, day
        for _, r in got.iterrows():
            assert _day(r["usable_day"]) <= day
            # nothing returned was posted after 3:30 pm on `day` or later
            assert _ny(r["posted_at"]) < pd.Timestamp(day.isoformat() + " 15:30", tz=NY), (day, r["url"])
        day += datetime.timedelta(days=1)


def test_known_by_whole_range_and_types(table):
    assert tp.known_by(table, "2023-01-01").empty
    assert len(tp.known_by(table, "2030-01-01")) == len(table)
    early = tp.known_by(table, datetime.date(2025, 1, 15))
    assert set(early["url"]) - {U(OLD)} == {U("15"), U("09")}


def test_known_by_keeps_columns_does_not_change_table_and_handles_empty(table):
    before = table.copy()
    out = tp.known_by(table, "2025-04-10")
    pd.testing.assert_frame_equal(table, before)
    assert list(out.columns) == list(table.columns)
    assert tp.known_by(table.iloc[0:0], "2025-04-10").empty


def test_known_by_on_table_read_back_from_csv(table, tmp_path):
    f = tmp_path / "t.csv"
    table.to_csv(f, index=False)
    back = pd.read_csv(f)                       # dates come back as text
    assert U("01") not in set(tp.known_by(back, "2025-04-02")["url"])
    assert U("01") in set(tp.known_by(back, "2025-04-03")["url"])
    assert U("02") not in set(tp.known_by(back, "2025-04-06")["url"])
    assert U("02") in set(tp.known_by(back, "2025-04-07")["url"])


# ---------- python -m research.trump_posts ----------

@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(tp, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["trump_posts"])
    return tmp_path


def test_main_saves_csv_from_2024_and_plain_summary(offline, monkeypatch):
    out = offline
    body = SAMPLE.read_bytes()
    seen = []

    def fake(req, *a, **k):
        seen.append(req)
        return io.BytesIO(body)

    monkeypatch.setattr(tp.urllib.request, "urlopen", fake)
    assert tp.main() in (None, 0)

    saved = pd.read_csv(out / "trump_posts.csv")
    assert set(COLS) <= set(saved.columns)
    assert sorted(saved["url"]) == sorted(U(s) for s in EXPECT)    # 2023 post and off-topic posts dropped
    assert U(OLD) not in set(saved["url"])
    sat = saved[saved["url"] == U("02")].iloc[0]
    assert _day(sat["usable_day"]) == datetime.date(2025, 4, 7)
    assert _ny(sat["posted_at"]) == pd.Timestamp("2025-04-05 10:00", tz=NY)
    late = saved[saved["url"] == U("01")].iloc[0]
    assert _day(late["usable_day"]) == datetime.date(2025, 4, 3)
    assert saved[saved["url"] == U("03")].iloc[0]["topic"] == "market"

    # it asked one of the listed sources, with a generic User-Agent naming the project only
    assert seen
    for req in seen:
        assert isinstance(req, urllib.request.Request)
        assert req.full_url in tp.SOURCES
        ua = req.get_header("User-agent") or ""
        assert "tradingagent" in ua.lower()
        assert "@" not in ua and "kirsten" not in ua.lower()

    md = (out / "trump_posts.md").read_text()
    low = md.lower()
    assert "truth social" in low
    assert "tariff" in low and "chip" in low and "market" in low
    # why a post only counts from its usable day, in plain English
    assert "usable day" in low
    assert "3:30" in low
    assert "next trading day" in low
    assert "weekend" in low or "saturday" in low
    assert any(w in low for w in ("close", "closing", "end of the day", "end of the trading day"))
    # posts per topic per month: April 2025 had 5 tariff posts, 2 market posts and 1 chip post
    month = re.compile(r"april 2025|apr 2025|2025-04")
    lines = [ln for ln in low.splitlines() if month.search(ln)]
    assert lines, "no line for April 2025"
    for n in (5, 2, 1):
        assert any(re.search(rf"(?<![\d.]){n}(?![\d.])", month.sub(" ", ln)) for ln in lines), n
    assert re.search(r"january 2024|jan 2024|2024-01", low)


@pytest.mark.parametrize("error", [urllib.error.URLError("no network"), TimeoutError("timed out")])
def test_main_unreachable_source_writes_plain_message(offline, monkeypatch, error):
    out = offline

    def boom(*a, **k):
        raise error

    monkeypatch.setattr(tp.urllib.request, "urlopen", boom)
    assert tp.main() in (None, 0)                              # no crash, no error exit
    md = (out / "trump_posts.md").read_text().lower()
    assert any(w in md for w in ("could not", "unreachable", "unable", "not reach", "couldn't"))
    assert not (out / "trump_posts.csv").exists() or len(pd.read_csv(out / "trump_posts.csv")) == 0


@pytest.mark.parametrize("body", [b"<html>Service unavailable</html>", b'{"error": "not found"}'])
def test_main_survives_a_page_that_is_not_a_list_of_posts(offline, monkeypatch, body):
    out = offline
    monkeypatch.setattr(tp.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(body))
    assert tp.main() in (None, 0)
    assert (out / "trump_posts.md").exists()
    assert not (out / "trump_posts.csv").exists() or len(pd.read_csv(out / "trump_posts.csv")) == 0


def test_runs_as_a_module():
    src = Path(tp.__file__).read_text()
    assert 'if __name__ == "__main__"' in src or "if __name__ == '__main__'" in src
