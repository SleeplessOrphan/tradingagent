"""Task 141: the Congress trades loader tries backup addresses and says why each one failed.

Expected module: research/politician_trades.py, with
  SOURCES  still a list of (chamber, url) tuples, now several per chamber, tried in list order
  RESULTS  Path of the results folder (tests point it at a temporary folder)
  main()   downloads with urllib.request.urlopen, writes politician_trades.csv and politician_trades.md
Everything is faked in memory (no network); samples are built here, nothing is read from data/.
"""
from __future__ import annotations

import io
import json
import urllib.error

import pandas as pd

from research import politician_trades as pt


def _house(*rows):
    return json.dumps([
        {"representative": "Hon. Ann Example", "ticker": t, "type": "purchase", "amount": "$1,001 - $15,000",
         "transaction_date": td, "disclosure_date": dd}
        for t, td, dd in rows
    ]).encode()


def _senate(*rows):
    return json.dumps([
        {"senator": "Eve Sample", "ticker": t, "type": "Sale (Full)", "amount": "$1,001 - $15,000",
         "transaction_date": td, "disclosure_date": dd}
        for t, td, dd in rows
    ]).encode()


NEW_HOUSE = _house(("AAPL", "2024-01-05", "2024-01-20"), ("NVDA", "2024-02-01", "2024-03-05"))
NEW_SENATE = _senate(("MSFT", "01/12/2024", "01/30/2024"), ("TSLA", "2024-04-01", "2024-04-20"))
OLD_HOUSE = _house(("AAPL", "2021-02-01", "2021-02-15"), ("NVDA", "2021-05-01", "2021-06-10"))


def _urls(chamber):
    return [u for c, u in pt.SOURCES if c == chamber]


class _Resp(io.BytesIO):
    pass


def _run(tmp_path, monkeypatch, behaviour):
    """behaviour(url) -> bytes to return, or an exception to raise. Returns the urls asked for, in order."""
    monkeypatch.setattr(pt, "RESULTS", tmp_path)
    asked = []

    def fake(req, *a, **k):
        url = getattr(req, "full_url", req)
        asked.append(url)
        out = behaviour(url)
        if isinstance(out, BaseException):
            raise out
        return _Resp(out)

    monkeypatch.setattr(pt.urllib.request, "urlopen", fake)
    monkeypatch.setattr(pt.time, "sleep", lambda *_: None, raising=False)
    pt.main()
    return asked


def _md(tmp_path):
    return (tmp_path / "politician_trades.md").read_text()


def _http(url, code):
    return urllib.error.HTTPError(url, code, "x", {}, None)


def test_sources_have_backups_in_order():
    for chamber in ("House", "Senate"):
        assert len(_urls(chamber)) >= 2, chamber
        assert len(set(_urls(chamber))) == len(_urls(chamber))
    assert all(u.startswith("https://") for _, u in pt.SOURCES)
    # the current addresses stay first, the community's GitHub copy comes after
    assert "s3-us-west-2.amazonaws.com" in _urls("House")[0]
    assert "s3-us-west-2.amazonaws.com" in _urls("Senate")[0]
    assert any("raw.githubusercontent.com/timothycarambat/senate-stock-watcher-data" in u
               for u in _urls("Senate")[1:])


def test_backup_used_when_first_not_found(tmp_path, monkeypatch):
    first, backup = _urls("House")[0], _urls("House")[1]

    def behave(url):
        if url == first:
            return _http(url, 404)
        if url == backup:
            return NEW_HOUSE
        return NEW_SENATE

    asked = _run(tmp_path, monkeypatch, behave)
    saved = pd.read_csv(tmp_path / "politician_trades.csv")
    assert sorted(saved["ticker"]) == ["AAPL", "MSFT", "NVDA", "TSLA"]
    assert set(saved.loc[saved["ticker"] == "AAPL", "chamber"]) == {"House"}
    assert list(saved.columns) == pt.COLUMNS
    assert asked.index(first) < asked.index(backup)
    md = _md(tmp_path)
    assert "Downloads" in md
    assert first in md and backup in md
    assert "not found" in md.lower()


def test_stops_at_first_address_that_works(tmp_path, monkeypatch):
    def behave(url):
        return NEW_HOUSE if url in _urls("House") else NEW_SENATE

    asked = _run(tmp_path, monkeypatch, behave)
    assert _urls("House")[0] in asked and _urls("Senate")[0] in asked
    for chamber in ("House", "Senate"):
        for later in _urls(chamber)[1:]:
            assert later not in asked, later


def test_covered_dates_reported_for_the_copy_that_worked(tmp_path, monkeypatch):
    # House copy covers published 2024-01-20 .. 2024-03-05; Senate (US-style dates) 2024-01-30 .. 2024-04-20
    def behave(url):
        return NEW_HOUSE if url in _urls("House") else NEW_SENATE

    _run(tmp_path, monkeypatch, behave)
    md = _md(tmp_path)
    for d in ("2024-01-20", "2024-03-05", "2024-01-30", "2024-04-20"):
        assert d in md, d
    assert "ends before" not in md.lower()  # data reaches into 2024: no warning


def test_each_failure_reason_in_plain_words(tmp_path, monkeypatch):
    urls = [u for _, u in pt.SOURCES]
    assert len(urls) >= 4
    kinds = [_http("x", 404), _http("x", 403), TimeoutError("timed out"), b'{"message": "gone"}']
    want = ["not found", "refused", "timed out", "expected shape"]
    plan = {u: kinds[i % 4] for i, u in enumerate(urls)}

    asked = _run(tmp_path, monkeypatch, lambda u: plan[u])
    md = _md(tmp_path)
    low = md.lower()
    assert "Downloads" in md
    for u in urls:
        assert u in md, u
    for w in want:
        assert w in low, w
    for bad in ("traceback", "HTTPError", "URLError", "Errno", "JSONDecodeError"):
        assert bad not in md, bad
    assert set(asked) == set(urls)  # none worked, so every address was tried
    assert "no trades" in low
    csv = tmp_path / "politician_trades.csv"
    assert not csv.exists() or len(pd.read_csv(csv)) == 0


def test_all_fail_by_network_error_still_writes_summary(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, lambda u: urllib.error.URLError("no network"))
    md = _md(tmp_path)
    for _, u in pt.SOURCES:
        assert u in md


def test_invalid_json_falls_through_to_backup(tmp_path, monkeypatch):
    house = _urls("House")

    def behave(url):
        if url == house[0]:
            return b"<html>oops</html>"
        return NEW_HOUSE if url in house else NEW_SENATE

    asked = _run(tmp_path, monkeypatch, behave)
    assert house[1] in asked
    assert "AAPL" in set(pd.read_csv(tmp_path / "politician_trades.csv")["ticker"])
    assert "expected shape" in _md(tmp_path).lower()


def test_empty_list_is_not_usable_rows(tmp_path, monkeypatch):
    house = _urls("House")

    def behave(url):
        if url == house[0]:
            return b"[]"
        return NEW_HOUSE if url in house else NEW_SENATE

    asked = _run(tmp_path, monkeypatch, behave)
    assert house[1] in asked
    assert "AAPL" in set(pd.read_csv(tmp_path / "politician_trades.csv")["ticker"])


def test_one_chamber_failing_keeps_the_other(tmp_path, monkeypatch):
    def behave(url):
        return NEW_SENATE if url in _urls("Senate") else _http(url, 404)

    _run(tmp_path, monkeypatch, behave)
    saved = pd.read_csv(tmp_path / "politician_trades.csv")
    assert set(saved["chamber"]) == {"Senate"} and sorted(saved["ticker"]) == ["MSFT", "TSLA"]
    md = _md(tmp_path)
    for u in _urls("House"):
        assert u in md
    assert "not found" in md.lower()


def test_old_data_says_it_ends_before_test_period(tmp_path, monkeypatch):
    def behave(url):
        return OLD_HOUSE if url in _urls("House") else _http(url, 404)

    _run(tmp_path, monkeypatch, behave)
    md = _md(tmp_path)
    low = md.lower()
    assert "ends before" in low and "2024" in md
    assert "2021-06-10" in md  # its last published date
    assert "2021-02-15" in md  # its first published date
    assert "real option prices" in low
    # the trades that did load are still saved
    assert sorted(pd.read_csv(tmp_path / "politician_trades.csv")["ticker"]) == ["AAPL", "NVDA"]


def test_data_reaching_2024_is_not_flagged(tmp_path, monkeypatch):
    edge = _house(("AAPL", "2023-12-20", "2024-01-01"))
    _run(tmp_path, monkeypatch, lambda u: edge if u in _urls("House") else _http(u, 404))
    assert "ends before" not in _md(tmp_path).lower()


def test_stale_csv_removed_when_everything_fails(tmp_path, monkeypatch):
    (tmp_path / "politician_trades.csv").write_text("person\nold\n")
    _run(tmp_path, monkeypatch, lambda u: _http(u, 404))
    csv = tmp_path / "politician_trades.csv"
    assert not csv.exists() or len(pd.read_csv(csv)) == 0
    assert (tmp_path / "politician_trades.md").exists()


def test_known_by_still_hides_until_published():
    t = pd.DataFrame({
        "person": ["a"], "chamber": ["House"], "ticker": ["AAPL"],
        "trade_date": [pd.Timestamp("2024-01-10")], "published_date": [pd.Timestamp("2024-02-19")],
        "side": ["buy"], "amount_low": [1], "amount_high": [2],
    })
    assert pt.known_by(t, "2024-02-18").empty
    assert len(pt.known_by(t, "2024-02-19")) == 1
