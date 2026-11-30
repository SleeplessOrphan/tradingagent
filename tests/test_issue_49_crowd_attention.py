"""Task 49: daily Wikipedia page views as a free measure of crowd interest.

Expected module: research/crowd_attention.py with
  ARTICLES                    dict ticker -> Wikipedia article title, exactly the 5 WATCHLIST tickers
  RESULTS                     Path of the results folder (tests point it at a temporary folder)
  parse(answer, ticker)       -> DataFrame from the decoded JSON answer (a dict with "items") of the Wikimedia
                              per-article daily page-views API, for one ticker
  load(path)                  -> DataFrame for a folder holding one <TICKER>.json answer per ticker
  known_by(table, day)        -> rows whose `available` date is on or before `day`
  main()                      downloads with urllib.request.urlopen, saves crowd_attention.csv / .md
Columns, in this order: ticker, day, views, spike, available.
  day        the date the views happened; available = day + 1 calendar day
  spike      views / mean of views of the 28 days BEFORE `day` (never the day itself or later);
             NaN when fewer than 28 earlier days exist
The sample answers are built here in a temporary folder (the coder cannot add files under tests/, so the
"tests/data/crowd_sample/" of the task is replaced by tmp folders made by these tests).
"""
from __future__ import annotations

import datetime
import io
import json
import urllib.parse
import urllib.error

import pandas as pd
import pytest

from agent.config import WATCHLIST
from research import crowd_attention as ca

COLS = ["ticker", "day", "views", "spike", "available"]
START = datetime.date(2024, 1, 1)
NAMES = {"SPY": "S&P_500", "QQQ": "Nasdaq-100", "AAPL": "Apple_Inc.", "MSFT": "Microsoft", "NVDA": "Nvidia"}


def _views(ticker, i):
    if ticker == "NVDA":
        return 400 if i == 30 else 100  # a spike on day index 30 (31 January)
    return 100 + (i % 2) * 10


def _answer(ticker, n=35, order=1, extra=()):
    items = []
    for i in range(n):
        day = START + datetime.timedelta(i)
        items.append({"project": "en.wikipedia", "article": NAMES[ticker], "granularity": "daily",
                      "timestamp": day.strftime("%Y%m%d") + "00", "access": "all-access", "agent": "user",
                      "views": _views(ticker, i)})
    items = items[::order] + list(extra)
    return {"items": items}


@pytest.fixture()
def sample(tmp_path):
    for t in NAMES:
        # NVDA: newest first and one repeated row, to catch implementations that assume tidy input
        extra = []
        order = 1
        if t == "NVDA":
            order = -1
            extra = [_answer("NVDA")["items"][3]]
        (tmp_path / (t + ".json")).write_text(json.dumps(_answer(t, order=order, extra=extra)))
    return tmp_path


def test_articles_cover_exactly_the_five_tickers():
    assert set(ca.ARTICLES) == set(WATCHLIST)
    assert ca.ARTICLES["NVDA"] == "Nvidia" and ca.ARTICLES["AAPL"] == "Apple Inc."
    assert ca.ARTICLES["MSFT"] == "Microsoft"
    assert "500" in ca.ARTICLES["SPY"] and "100" in ca.ARTICLES["QQQ"]


def test_one_row_per_ticker_and_day(sample):
    t = ca.load(sample)
    assert list(t.columns) == COLS
    assert len(t) == 5 * 35
    assert not t.duplicated(["ticker", "day"]).any()
    assert set(t["ticker"]) == set(WATCHLIST)
    assert pd.api.types.is_datetime64_any_dtype(t["day"])
    assert pd.api.types.is_datetime64_any_dtype(t["available"])
    for _, g in t.groupby("ticker"):
        assert g["day"].min() == pd.Timestamp("2024-01-01") and g["day"].max() == pd.Timestamp("2024-02-04")


def test_available_is_next_calendar_day(sample):
    t = ca.load(sample)
    assert ((t["available"] - t["day"]) == pd.Timedelta(days=1)).all()
    # also over a weekend and a month end: calendar days, not trading days
    r = t[(t["ticker"] == "AAPL") & (t["day"] == pd.Timestamp("2024-01-31"))].iloc[0]
    assert r["available"] == pd.Timestamp("2024-02-01")


def test_parse_values_and_duplicates(sample):
    t = ca.load(sample)
    n = t[t["ticker"] == "NVDA"].set_index("day")
    assert n.loc[pd.Timestamp("2024-01-01"), "views"] == 100
    assert n.loc[pd.Timestamp("2024-01-31"), "views"] == 400
    assert len(n) == 35  # repeated row dropped


def test_spike_hand_checked(sample):
    t = ca.load(sample)
    n = t[t["ticker"] == "NVDA"].set_index("day")
    # 31 Jan: 400 views against a flat 100 over the 28 days before it -> 4.0
    assert n.loc[pd.Timestamp("2024-01-31"), "spike"] == pytest.approx(4.0)
    # the day after: the 28 earlier days now include the spike: (27*100 + 400) / 28
    assert n.loc[pd.Timestamp("2024-02-01"), "spike"] == pytest.approx(100 / ((27 * 100 + 400) / 28))
    # flat days give exactly 1
    assert n.loc[pd.Timestamp("2024-01-29"), "spike"] == pytest.approx(1.0)


def test_spike_needs_28_earlier_days(sample):
    t = ca.load(sample)
    n = t[t["ticker"] == "NVDA"].set_index("day")
    assert n.loc[:pd.Timestamp("2024-01-28"), "spike"].isna().all()  # indices 0..27 have < 28 earlier days
    assert n.loc[pd.Timestamp("2024-01-29"), "spike"] == pytest.approx(1.0)  # index 28: exactly 28 earlier days


def test_spike_uses_only_earlier_days_alternating_series(sample):
    t = ca.load(sample)
    a = t[t["ticker"] == "AAPL"].set_index("day")["views"]
    s = t[t["ticker"] == "AAPL"].set_index("day")["spike"]
    for i in (28, 29, 33):
        day = pd.Timestamp(START + datetime.timedelta(i))
        prev = a[day - pd.Timedelta(days=28): day - pd.Timedelta(days=1)]
        assert len(prev) == 28
        assert s[day] == pytest.approx(a[day] / prev.mean())


def test_spike_does_not_change_when_later_days_are_added(tmp_path):
    short, longer = tmp_path / "s", tmp_path / "l"
    short.mkdir()
    longer.mkdir()
    for t in NAMES:
        (short / (t + ".json")).write_text(json.dumps(_answer(t, n=32)))
        full = _answer(t, n=35)
        # make the later days wild so any peeking would show
        for it in full["items"][32:]:
            it["views"] = 100000
        (longer / (t + ".json")).write_text(json.dumps(full))
    a = ca.load(short).set_index(["ticker", "day"])["spike"]
    b = ca.load(longer).set_index(["ticker", "day"])["spike"]
    common = a.index
    pd.testing.assert_series_equal(a, b.loc[common], check_names=False)
    assert a.notna().sum() > 0


def test_spike_with_future_change_to_one_day(sample, tmp_path):
    base = ca.load(sample).set_index(["ticker", "day"])["spike"]
    ans = _answer("MSFT")
    ans["items"][34]["views"] = 9999  # last day only
    t = ca.parse(ans, "MSFT").set_index("day")["spike"]
    before = base.loc["MSFT"].drop(pd.Timestamp("2024-02-04"))
    pd.testing.assert_series_equal(t.drop(pd.Timestamp("2024-02-04")), before, check_names=False)


def test_known_by_never_returns_a_day_before_the_next_day(sample):
    t = ca.load(sample)
    for d in ("2024-01-10", "2024-01-31", "2024-02-01"):
        k = ca.known_by(t, d)
        assert (k["day"] < pd.Timestamp(d)).all(), d  # that day's own views are not yet published
        assert (k["available"] <= pd.Timestamp(d)).all()
    k = ca.known_by(t, "2024-01-31")
    assert pd.Timestamp("2024-01-30") in set(k["day"]) and pd.Timestamp("2024-01-31") not in set(k["day"])
    # boundary: the spike day is hidden on 31 Jan, visible on 1 Feb
    assert 4.0 not in [round(x, 6) for x in k[k["ticker"] == "NVDA"]["spike"].dropna()]
    assert pd.Timestamp("2024-01-31") in set(ca.known_by(t, "2024-02-01")["day"])


def test_known_by_types_empty_and_no_mutation(sample):
    t = ca.load(sample)
    before = t.copy()
    assert ca.known_by(t, datetime.date(2024, 1, 1)).empty
    assert ca.known_by(t, pd.Timestamp("2024-01-02")).shape[0] == 5  # only 1 Jan, one row per ticker
    assert ca.known_by(t, "2030-01-01").shape[0] == len(t)
    assert ca.known_by(t.iloc[0:0], "2024-01-25").empty
    pd.testing.assert_frame_equal(t, before)


def test_parse_single_row_and_empty():
    one = {"items": [{"article": "Nvidia", "timestamp": "2024010100", "views": 7}]}
    t = ca.parse(one, "NVDA")
    assert list(t.columns) == COLS and len(t) == 1
    assert t.iloc[0]["views"] == 7 and pd.isna(t.iloc[0]["spike"])
    assert t.iloc[0]["available"] == pd.Timestamp("2024-01-02")
    e = ca.parse({"items": []}, "NVDA")
    assert list(e.columns) == COLS and e.empty


def test_missing_day_is_not_invented(tmp_path):
    ans = _answer("SPY")
    del ans["items"][10]
    t = ca.parse(ans, "SPY")
    assert len(t) == 34 and pd.Timestamp("2024-01-11") not in set(t["day"])


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _by_article(url):
    u = urllib.parse.unquote(url)
    for tk, name in NAMES.items():
        if "/" + name + "/" in u.replace(" ", "_"):
            return tk
    raise AssertionError("unexpected url " + url)


def test_main_saves_csv_and_plain_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(ca, "RESULTS", tmp_path)
    seen, sleeps = [], []

    def fake(req, *a, **k):
        url = getattr(req, "full_url", req)
        seen.append(req)
        return _Resp(json.dumps(_answer(_by_article(url))).encode())

    monkeypatch.setattr(ca.urllib.request, "urlopen", fake)
    monkeypatch.setattr(ca.time, "sleep", lambda s=0, *_: sleeps.append(s), raising=False)
    ca.main()
    assert len(seen) >= 5 and len(sleeps) >= 4 and all(s > 0 for s in sleeps)
    urls = [getattr(r, "full_url", r) for r in seen]
    assert all(u.startswith("https://wikimedia.org/api/rest_v1/") or "wikimedia.org" in u for u in urls)
    assert all("20150701" in u for u in urls)  # the API starts in July 2015
    yesterday = (datetime.date.today() - datetime.timedelta(days=1)).strftime("%Y%m%d")
    assert all(yesterday in u for u in urls)

    saved = pd.read_csv(tmp_path / "crowd_attention.csv")
    assert list(saved.columns) == COLS
    assert set(saved["ticker"]) == set(WATCHLIST) and len(saved) == 5 * 35
    md = (tmp_path / "crowd_attention.md").read_text()
    low = md.lower()
    assert "spike" in low and "page view" in low
    assert "wikipedia" in low
    assert "average" in low and "28" in low  # explains how a spike is measured
    for tk in WATCHLIST:
        assert tk in md
    assert "2024-01-31" in md  # the biggest NVDA spike, with its date
    assert "4.0" in md or "4x" in low or "4 times" in low or "400" in md


def test_user_agent_is_generic(tmp_path, monkeypatch):
    monkeypatch.setattr(ca, "RESULTS", tmp_path)
    seen = []

    def fake(req, *a, **k):
        seen.append(req)
        return _Resp(json.dumps(_answer(_by_article(getattr(req, "full_url", req)))).encode())

    monkeypatch.setattr(ca.urllib.request, "urlopen", fake)
    monkeypatch.setattr(ca.time, "sleep", lambda *_: None, raising=False)
    ca.main()
    for r in seen:
        ua = r.get_header("User-agent")
        assert ua and "@" not in ua and "python-urllib" not in ua.lower()


def test_main_unreachable_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(ca, "RESULTS", tmp_path)

    def boom(*a, **k):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(ca.urllib.request, "urlopen", boom)
    monkeypatch.setattr(ca.time, "sleep", lambda *_: None, raising=False)
    ca.main()  # must not raise
    md = (tmp_path / "crowd_attention.md").read_text().lower()
    assert "could not" in md or "unreachable" in md or "unable" in md
    assert not (tmp_path / "crowd_attention.csv").exists() or len(pd.read_csv(tmp_path / "crowd_attention.csv")) == 0
