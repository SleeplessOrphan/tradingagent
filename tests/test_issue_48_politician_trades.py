"""Task 48: Congress members' stock trades loaded by the day they were published.

Expected module: research/politician_trades.py with
  SOURCES                   list of (chamber, url) tuples at the top, chamber "House" or "Senate"
  RESULTS                   Path of the results folder (tests point it at a temporary folder)
  load(path, tickers=None)  -> DataFrame; path is a folder holding house.json and/or senate.json
                            (House / Senate Stock Watcher format)
  known_by(table, day)      -> rows whose published_date <= day
  main()                    downloads with urllib.request.urlopen, saves politician_trades.csv / .md
Columns: person, chamber, ticker, trade_date, published_date, side, amount_low, amount_high.
The sample files are in tests/fixtures/issue_48/ (not tests/data/, the coder cannot add files under tests/).
"""
from __future__ import annotations

import io
import urllib.error
from pathlib import Path

import pandas as pd
import pytest

from agent.config import TRAIN_UNIVERSE
from research import politician_trades as pt

SAMPLE = Path(__file__).parent / "fixtures" / "issue_48"
COLS = ["person", "chamber", "ticker", "trade_date", "published_date", "side", "amount_low", "amount_high"]


@pytest.fixture(scope="module")
def table():
    return pt.load(SAMPLE)


def _row(t, ticker):
    r = t[t["ticker"] == ticker]
    assert len(r) == 1, ticker
    return r.iloc[0]


def test_columns_and_one_row_per_trade(table):
    assert list(table.columns) == COLS
    # 5 real trades: the duplicate AAPL line, the ticker-less bond and the senate "Exchange" are not trades we use
    assert sorted(table["ticker"]) == ["AAPL", "MSFT", "NVDA", "TSLA", "ZZZZ"]
    assert table["trade_date"].notna().all() and table["published_date"].notna().all()
    assert pd.api.types.is_datetime64_any_dtype(table["trade_date"])
    assert pd.api.types.is_datetime64_any_dtype(table["published_date"])


def test_values_parsed(table):
    a = _row(table, "AAPL")
    assert a["person"] == "Hon. Ann Example" and a["chamber"] == "House" and a["side"] == "buy"
    assert a["trade_date"] == pd.Timestamp("2024-01-05") and a["published_date"] == pd.Timestamp("2024-01-20")
    assert (a["amount_low"], a["amount_high"]) == (1001, 15000)
    n = _row(table, "NVDA")
    assert n["side"] == "sell"
    assert n["trade_date"] == pd.Timestamp("2024-01-10") and n["published_date"] == pd.Timestamp("2024-02-19")
    assert (n["amount_low"], n["amount_high"]) == (15001, 50000)
    m = _row(table, "MSFT")
    assert m["person"] == "Eve Sample" and m["chamber"] == "Senate" and m["side"] == "sell"
    assert m["trade_date"] == pd.Timestamp("2024-01-12") and m["published_date"] == pd.Timestamp("2024-01-30")
    assert (m["amount_low"], m["amount_high"]) == (1000001, 5000000)


def test_open_ended_range(table):
    t = _row(table, "TSLA")
    assert t["amount_low"] == 50000001
    assert pd.isna(t["amount_high"]) or t["amount_high"] >= t["amount_low"]


def test_late_trade_has_40_day_gap(table):
    n = _row(table, "NVDA")
    assert (n["published_date"] - n["trade_date"]).days == 40


def test_known_by_hides_late_trade_until_published(table):
    # NVDA traded 10 Jan but only became public on 19 Feb
    for day in ("2024-01-10", "2024-01-31", "2024-02-18"):
        assert "NVDA" not in set(pt.known_by(table, day)["ticker"]), day
    assert "NVDA" in set(pt.known_by(table, "2024-02-19")["ticker"])  # boundary: same day counts
    assert "NVDA" in set(pt.known_by(table, "2024-03-01")["ticker"])


def test_known_by_other_rows_and_types(table):
    assert set(pt.known_by(table, "2024-01-19")["ticker"]) == set()
    assert set(pt.known_by(table, "2024-01-20")["ticker"]) == {"AAPL"}
    assert set(pt.known_by(table, pd.Timestamp("2024-01-30"))["ticker"]) == {"AAPL", "ZZZZ", "MSFT"}
    import datetime
    assert set(pt.known_by(table, datetime.date(2024, 2, 10))["ticker"]) == {"AAPL", "ZZZZ", "MSFT", "TSLA"}
    assert (pt.known_by(table, "2030-01-01").shape[0]) == len(table)
    assert (pt.known_by(table, "2000-01-01").shape[0]) == 0


def test_known_by_does_not_change_table_and_handles_empty(table):
    before = table.copy()
    pt.known_by(table, "2024-01-25")
    pd.testing.assert_frame_equal(table, before)
    empty = table.iloc[0:0]
    assert pt.known_by(empty, "2024-01-25").empty


def test_ticker_filter_keeps_only_universe():
    t = pt.load(SAMPLE, tickers=TRAIN_UNIVERSE)
    assert sorted(t["ticker"]) == ["AAPL", "MSFT", "NVDA", "TSLA"]
    assert set(t["ticker"]) <= set(TRAIN_UNIVERSE)


def test_load_single_chamber_folder(tmp_path):
    (tmp_path / "senate.json").write_text((SAMPLE / "senate.json").read_text())
    t = pt.load(tmp_path)
    assert list(t["ticker"]) == ["MSFT"] and list(t["chamber"]) == ["Senate"]


def test_sources_list_at_top():
    assert len(pt.SOURCES) >= 2
    assert {c for c, _ in pt.SOURCES} == {"House", "Senate"}
    assert all(u.startswith("https://") for _, u in pt.SOURCES)


class _Resp(io.BytesIO):
    pass


def test_main_saves_universe_only_csv_and_plain_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "RESULTS", tmp_path)
    by_url = {u: (SAMPLE / ("house.json" if c == "House" else "senate.json")).read_bytes() for c, u in pt.SOURCES}
    seen = []

    def fake(req, *a, **k):
        url = getattr(req, "full_url", req)
        seen.append(req)
        return _Resp(by_url[url])

    monkeypatch.setattr(pt.urllib.request, "urlopen", fake)
    monkeypatch.setattr(pt.time, "sleep", lambda *_: None, raising=False)
    pt.main()
    saved = pd.read_csv(tmp_path / "politician_trades.csv")
    assert list(saved.columns) == COLS
    assert sorted(saved["ticker"]) == ["AAPL", "MSFT", "NVDA", "TSLA"]
    assert set(saved["ticker"]) <= set(TRAIN_UNIVERSE)
    assert saved["trade_date"].notna().all() and saved["published_date"].notna().all()
    md = (tmp_path / "politician_trades.md").read_text().lower()
    assert "published" in md and "45 days" in md
    assert "disclosed" in md or "disclosure" in md
    assert "typical delay" in md or "median" in md or "typically" in md
    for t in ("AAPL", "NVDA", "MSFT", "TSLA"):
        assert t.lower() in md
    assert "zzzz" not in md
    # generic user agent: names the project only, no email or personal name
    for req in seen:
        ua = req.get_header("User-agent") or ""
        assert ua and "@" not in ua


def test_main_unreachable_source_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "RESULTS", tmp_path)

    def boom(*a, **k):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(pt.urllib.request, "urlopen", boom)
    monkeypatch.setattr(pt.time, "sleep", lambda *_: None, raising=False)
    pt.main()  # must not raise or SystemExit with an error
    md = (tmp_path / "politician_trades.md").read_text().lower()
    assert "could not" in md or "unreachable" in md or "unable" in md
    assert not (tmp_path / "politician_trades.csv").exists() or \
        len(pd.read_csv(tmp_path / "politician_trades.csv")) == 0
