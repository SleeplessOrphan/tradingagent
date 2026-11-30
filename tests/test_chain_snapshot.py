"""Offline tests for research/chain_snapshot.py (no network, no real prices)."""
import datetime as dt
import gzip
import csv

from research import chain_snapshot as cs

NY = cs.NY


def ny(h, m, day=dt.date(2026, 12, 1)):
    return dt.datetime.combine(day, dt.time(h, m), tzinfo=NY)


def test_slots_follow_new_york_time():
    assert cs.slot_for(ny(9, 40)) == "open"
    assert cs.slot_for(ny(10, 5)) == "open"
    assert cs.slot_for(ny(12, 45)) == "mid"
    assert cs.slot_for(ny(15, 52)) == "close"
    assert cs.slot_for(ny(9, 0)) is None
    assert cs.slot_for(ny(16, 0)) is None
    # a summer and a winter UTC cron time both land in the same New York slot
    summer = dt.datetime(2026, 7, 1, 13, 40, tzinfo=dt.timezone.utc).astimezone(NY)
    winter = dt.datetime(2026, 12, 1, 14, 40, tzinfo=dt.timezone.utc).astimezone(NY)
    assert cs.slot_for(summer) == cs.slot_for(winter) == "open"


def test_parse_occ():
    c = cs.parse_occ("SPY261218C00700000")
    assert c == {"expiry": dt.date(2026, 12, 18), "type": "call", "strike": 700.0}
    assert cs.parse_occ("AAPL261218P00357500")["strike"] == 357.5
    assert cs.parse_occ("nonsense") is None


def test_keep_fridays_near_the_money_within_60_days():
    today = dt.date(2026, 12, 1)
    fri = {"expiry": dt.date(2026, 12, 18), "type": "call", "strike": 100.0}
    assert cs.keep(fri, 100.0, today)
    assert not cs.keep({**fri, "expiry": dt.date(2026, 12, 17)}, 100.0, today)   # a Thursday daily
    assert not cs.keep({**fri, "strike": 115.0}, 100.0, today)                   # 15% away
    assert not cs.keep({**fri, "expiry": dt.date(2027, 3, 19)}, 100.0, today)    # over 60 days


def _snaps():
    return {
        "SPY261218C00700000": {"latestQuote": {"bp": 9.5, "ap": 9.7, "bs": 10, "as": 12, "t": "x"},
                               "latestTrade": {"p": 9.6, "s": 1, "t": "y"}, "impliedVolatility": 0.18,
                               "greeks": {"delta": 0.45}, "dailyBar": {"v": 1234}},
        "SPY261217C00700000": {"latestQuote": {"bp": 9.0, "ap": 9.2}},    # Thursday: left out
        "SPY261218P00500000": {"latestQuote": {"bp": 0.1, "ap": 0.2}},    # far from the money: left out
    }


def test_rows_from_and_summary_have_no_prices():
    now = dt.datetime(2026, 12, 1, 14, 40, tzinfo=dt.timezone.utc)
    stock = {"latestTrade": {"p": 690.0}, "latestQuote": {"bp": 689.9, "ap": 690.1}}
    rows = cs.rows_from("SPY", stock, _snaps(), now, "open")
    assert [r["option"] for r in rows] == ["SPY261218C00700000"]
    r = rows[0]
    assert (r["bid"], r["ask"], r["iv"], r["delta"], r["day_volume"]) == (9.5, 9.7, 0.18, 0.45, 1234)
    assert set(r) == set(cs.COLUMNS)
    assert round(cs.spread_pct(r), 4) == round(0.2 / 9.6, 4)
    text = cs.summary(rows, "2026-12-01", "open")
    assert "| SPY | 1 | 1 | 2.1% |" in text
    assert "9.5" not in text and "9.7" not in text


def test_spread_needs_both_sides():
    assert cs.spread_pct({"bid": None, "ask": 1.0}) is None
    assert cs.spread_pct({"bid": 0, "ask": 1.0}) is None
    assert cs.spread_pct({"bid": 1.2, "ask": 1.0}) is None


def test_main_outside_the_slots_does_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(cs, "slot_for", lambda now: None)
    monkeypatch.setattr(cs, "PLAIN", tmp_path / "plain")
    assert cs.main([]) == 0
    assert not (tmp_path / "plain").exists()


def test_main_saves_plain_gz_and_summary(monkeypatch, tmp_path):
    class Fake:
        def market_open(self):
            return True

        def stocks(self, syms):
            return {"SPY": {"latestTrade": {"p": 690.0}, "latestQuote": {"bp": 689.9, "ap": 690.1}}}

        def chain(self, u, spot, today):
            return _snaps() if u == "SPY" else {}

    monkeypatch.setattr(cs, "Alpaca", Fake)
    monkeypatch.setattr(cs, "names", lambda: ["SPY", "AAPL"])
    monkeypatch.setattr(cs, "PLAIN", tmp_path / "plain")
    monkeypatch.setattr(cs, "VENDOR", tmp_path / "vendor")
    monkeypatch.setattr(cs, "SUMMARY", tmp_path / "option_spreads.md")
    monkeypatch.setattr(cs, "keep", lambda c, spot, today: c["expiry"].weekday() == 4 and abs(c["strike"] / spot - 1) <= 0.1)
    assert cs.main(["--slot", "mid"]) == 0
    files = list((tmp_path / "plain").glob("*_mid.csv.gz"))
    assert len(files) == 1
    with gzip.open(files[0], "rt") as f:
        got = list(csv.DictReader(f))
    assert [r["option"] for r in got] == ["SPY261218C00700000"]
    assert "| SPY | 1 | 1 |" in (tmp_path / "option_spreads.md").read_text()
    # a slot already saved (encrypted copy exists) is skipped
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / (files[0].name + ".enc")).write_text("x")
    files[0].unlink()
    assert cs.main(["--slot", "mid"]) == 0
    assert not list((tmp_path / "plain").glob("*_mid.csv.gz"))
