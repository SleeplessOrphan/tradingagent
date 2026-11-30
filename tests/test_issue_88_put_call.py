"""Task 88: daily put/call ratio from Cboe's free statistics.

Expected module: research/put_call.py with
  SOURCES                  list of address strings at the top of the file; exactly one contains "total" and one
                           contains "equity" (case-insensitive) in the address
  RESULTS                  Path of the results folder (tests point it at a temporary folder)
  USER_AGENT               generic string, no personal names or emails
  PAUSE                    seconds to wait between requests (> 0), done with time.sleep
  parse(total_csv, equity_csv) -> DataFrame, from the TEXT of Cboe's two daily csv files (total and equity-only).
      Each file: a few header lines, then `DATE,CALL,PUT,TOTAL,P/C Ratio` with dates like 1/2/2024.
      Columns, in this order: trade_date, public_date, total_pc, equity_pc, put_volume, call_volume, spike
        public_date  next trading day after trade_date (weekends AND NYSE holidays skipped)
        total_pc / equity_pc  the P/C Ratio column of the total / equity file
        put_volume / call_volume  PUT / CALL columns of the total file
        spike  equity_pc / mean(equity_pc of the 20 trading days BEFORE); NaN with fewer than 20 earlier days
      Junk, empty or wrongly shaped text -> empty table (same columns) or ValueError; never anything else.
  known_by(table, day) -> rows whose public_date <= day
  main()  downloads with urllib.request.urlopen, saves put_call.csv and put_call.md in RESULTS
Sample answers live in tests/fixtures/issue_88/ (totalpc.csv, equitypc.csv): 26 trading days from 2024-01-02
(2024-01-15 is a holiday); equity ratio is 0.50 every day except 1.00 on 2024-02-06.
"""
from __future__ import annotations

import io
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import put_call as pc

FIX = Path(__file__).parent / "fixtures" / "issue_88"
COLS = ["trade_date", "public_date", "total_pc", "equity_pc", "put_volume", "call_volume", "spike"]
TOTAL = (FIX / "totalpc.csv").read_text()
EQUITY = (FIX / "equitypc.csv").read_text()


def table():
    return pc.parse(TOTAL, EQUITY)


def row(t, day):
    r = t[pd.to_datetime(t["trade_date"]) == pd.Timestamp(day)]
    assert len(r) == 1, day
    return r.iloc[0]


def ts(x):
    return pd.Timestamp(x)


# ---- table shape ----

def test_columns_and_one_row_per_trading_day():
    t = table()
    assert list(t.columns) == COLS
    assert len(t) == 26
    assert pd.to_datetime(t["trade_date"]).is_monotonic_increasing
    assert not pd.to_datetime(t["trade_date"]).duplicated().any()
    assert ts(t["trade_date"].iloc[0]) == ts("2024-01-02")
    assert ts(t["trade_date"].iloc[-1]) == ts("2024-02-07")


def test_values_come_from_the_right_columns():
    r = row(table(), "2024-01-10")
    assert r["total_pc"] == pytest.approx(0.80)
    assert r["equity_pc"] == pytest.approx(0.50)
    assert r["put_volume"] == 800000
    assert r["call_volume"] == 1000000
    assert row(table(), "2024-02-06")["equity_pc"] == pytest.approx(1.0)


def test_header_lines_are_skipped():
    t = table()
    assert t["total_pc"].notna().all() and t["equity_pc"].notna().all()


# ---- public date = next trading day ----

def test_public_date_is_next_trading_day():
    t = table()
    assert ts(row(t, "2024-01-02")["public_date"]) == ts("2024-01-03")
    assert ts(row(t, "2024-01-05")["public_date"]) == ts("2024-01-08")  # Friday -> Monday
    assert ts(row(t, "2024-01-12")["public_date"]) == ts("2024-01-16")  # Friday before MLK day -> Tuesday
    assert ts(row(t, "2024-02-02")["public_date"]) == ts("2024-02-05")


def test_public_date_after_last_row_still_set():
    assert ts(row(table(), "2024-02-07")["public_date"]) == ts("2024-02-08")


def test_public_date_always_strictly_after_trade_date_and_a_weekday():
    t = table()
    td, pdt = pd.to_datetime(t["trade_date"]), pd.to_datetime(t["public_date"])
    assert (pdt > td).all()
    assert (pdt.dt.weekday < 5).all()
    assert not (pdt == ts("2024-01-15")).any()


def test_holiday_skipped_when_rows_missing_from_file():
    # Same sample, but with the 2024-01-12 row removed: its neighbours keep correct public dates
    drop = lambda s: "".join(l + "\n" for l in s.splitlines() if not l.startswith("1/12/2024"))
    t = pc.parse(drop(TOTAL), drop(EQUITY))
    assert len(t) == 25
    assert ts(row(t, "2024-01-11")["public_date"]) == ts("2024-01-12")


# ---- known_by ----

def test_known_by_never_returns_future_public_dates():
    t = table()
    for day in pd.date_range("2024-01-01", "2024-02-12"):
        k = pc.known_by(t, day)
        assert (pd.to_datetime(k["public_date"]) <= day).all()


def test_known_by_boundaries():
    t = table()
    assert len(pc.known_by(t, "2024-01-02")) == 0  # nothing public on the very first trading day
    k = pc.known_by(t, "2024-01-03")
    assert list(pd.to_datetime(k["trade_date"])) == [ts("2024-01-02")]
    # Saturday and Sunday see only Friday's predecessors
    assert ts(pc.known_by(t, "2024-01-06")["trade_date"].max()) == ts("2024-01-04")
    assert ts(pc.known_by(t, "2024-01-08")["trade_date"].max()) == ts("2024-01-05")
    # Day of the holiday and the day after
    assert ts(pc.known_by(t, "2024-01-15")["trade_date"].max()) == ts("2024-01-11")
    assert ts(pc.known_by(t, "2024-01-16")["trade_date"].max()) == ts("2024-01-12")
    assert len(pc.known_by(t, "2024-12-31")) == len(t)


def test_known_by_accepts_date_and_string_and_keeps_columns():
    import datetime
    t = table()
    a = pc.known_by(t, datetime.date(2024, 1, 16))
    b = pc.known_by(t, "2024-01-16")
    c = pc.known_by(t, ts("2024-01-16"))
    assert len(a) == len(b) == len(c) == 9
    assert list(a.columns) == COLS


def test_known_by_does_not_change_the_table():
    t = table()
    before = t.copy()
    pc.known_by(t, "2024-01-20")
    pd.testing.assert_frame_equal(t, before)


# ---- spike uses only earlier days ----

def test_spike_values():
    t = table()
    assert row(t, "2024-02-06")["spike"] == pytest.approx(2.0)
    assert row(t, "2024-02-05")["spike"] == pytest.approx(1.0)
    # the spike day itself is inside the next day's 20-day window: 0.5 / (19*0.5 + 1.0)/20
    assert row(t, "2024-02-07")["spike"] == pytest.approx(0.5 / 0.525)


def test_spike_needs_20_earlier_days():
    t = table()
    first = t.iloc[:20]            # rows 0..19 have at most 19 earlier days
    assert first["spike"].isna().all()
    assert t.iloc[20:]["spike"].notna().all()
    assert ts(t.iloc[20]["trade_date"]) == ts("2024-01-31")
    assert row(t, "2024-01-31")["spike"] == pytest.approx(1.0)


def test_spike_ignores_today_and_later_days():
    base = table()

    def edit(text, day, new):
        out = []
        for l in text.splitlines():
            if l.startswith(day + ","):
                parts = l.split(",")
                parts[-1] = new
                l = ",".join(parts)
            out.append(l)
        return "\n".join(out) + "\n"

    # Changing a LATER day (2/7) must not change the spike of 2/6 or any earlier day
    later = pc.parse(TOTAL, edit(EQUITY, "2/7/2024", "9.00"))
    for day in ["2024-01-31", "2024-02-05", "2024-02-06"]:
        assert row(later, day)["spike"] == pytest.approx(row(base, day)["spike"])
    # Changing an EARLIER day inside the window (1/31) changes the later spike: 19*0.5+... check exact value
    earlier = pc.parse(TOTAL, edit(EQUITY, "1/31/2024", "1.50"))
    assert row(earlier, "2024-02-06")["spike"] != pytest.approx(row(base, "2024-02-06")["spike"])
    # and a change dated 1/31 does not move 1/31's own spike (today is never in its own average)
    assert row(earlier, "2024-01-31")["spike"] == pytest.approx(1.0)
    # Changing today's value scales only today's spike: 2/6 equity 1.0 -> 0.75 gives 1.5
    today = pc.parse(TOTAL, edit(EQUITY, "2/6/2024", "0.75"))
    assert row(today, "2024-02-06")["spike"] == pytest.approx(1.5)


def test_spike_uses_equity_not_total():
    t = table()
    # total ratio is flat 0.80 everywhere; a spike of 2.0 can only come from the equity ratio
    assert t["spike"].max() == pytest.approx(2.0)


def test_input_order_and_duplicate_rows_do_not_matter():
    def shuffled(text):
        lines = text.splitlines()
        head, body = lines[:4], lines[4:]
        return "\n".join(head + body[::-1] + body[:3]) + "\n"   # reversed, plus 3 duplicated rows

    t = pc.parse(shuffled(TOTAL), shuffled(EQUITY))
    pd.testing.assert_frame_equal(t.reset_index(drop=True), table().reset_index(drop=True))


def test_single_row_gives_nan_spike():
    one = lambda s: "\n".join(s.splitlines()[:5]) + "\n"
    t = pc.parse(one(TOTAL), one(EQUITY))
    assert len(t) == 1
    assert np.isnan(t["spike"].iloc[0])
    assert ts(t["public_date"].iloc[0]) == ts("2024-01-03")


def test_missing_volumes_are_blank_not_a_crash():
    # A file with only the ratio (no CALL/PUT columns) still parses; volumes are NaN.
    ratio_only = "\n".join(
        ["DATE,P/C Ratio"] + [f"{l.split(',')[0]},{l.split(',')[-1]}" for l in TOTAL.splitlines()[5:]]) + "\n"
    t = pc.parse(ratio_only, EQUITY)
    assert len(t) == 26
    assert t["put_volume"].isna().all() and t["call_volume"].isna().all()
    assert t["total_pc"].notna().all()


# ---- junk input ----

JUNK = ["", "   \n", "<html><body>Access Denied</body></html>", "not,a,table\n1,2,3\n",
        "DATE,CALL,PUT,TOTAL,P/C Ratio\nnot-a-date,x,y,z,w\n", "\x00\x01\x02"]


@pytest.mark.parametrize("junk", JUNK)
def test_junk_never_crashes_in_odd_ways(junk):
    try:
        t = pc.parse(junk, junk)
    except ValueError:
        return
    assert list(t.columns) == COLS and len(t) == 0


@pytest.mark.parametrize("junk", JUNK)
def test_junk_for_one_file_gives_no_made_up_rows(junk):
    try:
        t = pc.parse(TOTAL, junk)
    except ValueError:
        return
    # nothing may claim an equity ratio that was never downloaded
    assert t.empty or t["equity_pc"].isna().all()


# ---- main ----

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _request_info(req):
    url = req if isinstance(req, str) else req.full_url
    headers = {} if isinstance(req, str) else {k.lower(): v for k, v in req.header_items()}
    return url, headers


def _patch(monkeypatch, tmp_path, answer):
    monkeypatch.setattr(pc, "RESULTS", tmp_path)
    seen, sleeps = [], []

    def fake(req, *a, **k):
        url, headers = _request_info(req)
        seen.append((url, headers))
        return _Resp(answer(url).encode())

    monkeypatch.setattr(pc.urllib.request, "urlopen", fake)
    monkeypatch.setattr(pc.time, "sleep", lambda s=0, *_: sleeps.append(s), raising=False)
    return seen, sleeps


def _good(url):
    return EQUITY if "equity" in url.lower() else TOTAL


def test_sources_are_a_list_of_free_addresses():
    assert isinstance(pc.SOURCES, list) and len(pc.SOURCES) >= 2
    assert all(isinstance(s, str) and s.startswith("https://") for s in pc.SOURCES)
    low = [s.lower() for s in pc.SOURCES]
    assert sum("total" in s for s in low) >= 1 and sum("equity" in s for s in low) >= 1
    assert not any("key" in s or "token" in s for s in low)


def test_main_saves_csv_and_plain_report(tmp_path, monkeypatch):
    seen, sleeps = _patch(monkeypatch, tmp_path, _good)
    pc.main()
    assert len(seen) >= 2
    assert len(sleeps) >= len(seen) - 1 and all(s > 0 for s in sleeps)
    saved = pd.read_csv(tmp_path / "put_call.csv")
    assert list(saved.columns) == COLS
    assert len(saved) == 26
    md = (tmp_path / "put_call.md").read_text()
    low = md.lower()
    for word in ("put", "call", "ratio"):
        assert word in low
    assert "2024-02-06" in md                     # the biggest spike, with its date
    assert md.count("2024-02-06") >= 1


def test_report_lists_at_most_10_biggest_spikes_in_order(tmp_path, monkeypatch):
    # 60 rows with distinct equity ratios; every spike gets a date, the report names the 10 largest only
    days = pd.bdate_range("2024-03-01", periods=60)
    rows_t, rows_e, ratios = [], [], []
    for i, d in enumerate(days):
        r = 0.5 + (0.01 * i if i % 3 == 0 else 0.0)
        ratios.append(r)
        rows_t.append(f"{d.month}/{d.day}/{d.year},1000000,800000,1800000,0.80")
        rows_e.append(f"{d.month}/{d.day}/{d.year},600000,{int(600000 * r)},0,{r:.2f}")
    head = "Cboe\nX\n\nDATE,CALL,PUT,TOTAL,P/C Ratio\n"
    text_t, text_e = head + "\n".join(rows_t) + "\n", head + "\n".join(rows_e) + "\n"
    _patch(monkeypatch, tmp_path, lambda u: text_e if "equity" in u.lower() else text_t)
    pc.main()
    t = pd.read_csv(tmp_path / "put_call.csv").dropna(subset=["spike"])
    top = t.nlargest(10, "spike")
    rest = t.drop(top.index).nlargest(10, "spike")
    md = (tmp_path / "put_call.md").read_text()
    for d in top["trade_date"]:
        assert str(d)[:10] in md
    for d in rest["trade_date"]:
        assert str(d)[:10] not in md


def test_only_2024_onwards_in_report(tmp_path, monkeypatch):
    old = "12/29/2023,1000000,800000,1800000,0.80\n"
    olde = "12/29/2023,600000,900000,1500000,3.00\n"
    seen, _ = _patch(monkeypatch, tmp_path,
                     lambda u: (EQUITY.replace("1/2/2024", olde + "1/2/2024", 1) if "equity" in u.lower()
                                else TOTAL.replace("1/2/2024", old + "1/2/2024", 1)))
    pc.main()
    md = (tmp_path / "put_call.md").read_text()
    assert "2023-12-29" not in md


def test_user_agent_is_generic(tmp_path, monkeypatch):
    seen, _ = _patch(monkeypatch, tmp_path, _good)
    pc.main()
    ua = pc.USER_AGENT
    assert ua and "@" not in ua and "project" in ua.lower() or "tradingagent" in ua.lower()
    assert "@" not in ua
    for url, headers in seen:
        assert headers.get("user-agent") == ua
    import getpass
    assert getpass.getuser().lower() not in ua.lower() or getpass.getuser().lower() in ("runner",)


@pytest.mark.parametrize("answer", [
    lambda url: "",
    lambda url: "<html>Service unavailable</html>",
    lambda url: "a,b,c\n1,2,3\n",
])
def test_main_junk_download_writes_plain_message(tmp_path, monkeypatch, answer):
    _patch(monkeypatch, tmp_path, answer)
    pc.main()  # must not raise
    md = (tmp_path / "put_call.md").read_text()
    assert md.strip()
    low = md.lower()
    assert "traceback" not in low and "valueerror" not in low and "keyerror" not in low
    assert any(w in low for w in ("could not", "couldn't", "unreachable", "not in the expected", "no data", "unexpected"))
    assert "put" in low and "call" in low         # still explains the idea
    assert not (tmp_path / "put_call.csv").exists()


def test_main_unreachable_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "RESULTS", tmp_path)

    def boom(*a, **k):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(pc.urllib.request, "urlopen", boom)
    monkeypatch.setattr(pc.time, "sleep", lambda *_: None, raising=False)
    pc.main()
    md = (tmp_path / "put_call.md").read_text()
    low = md.lower()
    assert "traceback" not in low and "urlerror" not in low
    assert any(w in low for w in ("could not", "couldn't", "unreachable", "no data"))
    assert not (tmp_path / "put_call.csv").exists()


def test_main_http_error_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "RESULTS", tmp_path)

    def boom(*a, **k):
        raise urllib.error.HTTPError("https://x", 403, "Forbidden", {}, None)

    monkeypatch.setattr(pc.urllib.request, "urlopen", boom)
    monkeypatch.setattr(pc.time, "sleep", lambda *_: None, raising=False)
    pc.main()
    assert (tmp_path / "put_call.md").read_text().strip()


def test_main_one_good_one_junk_file_saves_no_bad_table(tmp_path, monkeypatch):
    _patch(monkeypatch, tmp_path, lambda u: "<html>nope</html>" if "equity" in u.lower() else TOTAL)
    pc.main()
    md = (tmp_path / "put_call.md").read_text().lower()
    assert "traceback" not in md
    csv = tmp_path / "put_call.csv"
    if csv.exists():
        assert pd.read_csv(csv)["equity_pc"].isna().all()
