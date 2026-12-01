"""Task 124: the put/call loader must find a Cboe source that covers 2024 onwards.

Expected module: research/put_call.py (existing names kept: SOURCES list of str, RESULTS, USER_AGENT, PAUSE,
parse, known_by, main) plus a new constant
  DAILY_URL   address pattern for Cboe's daily market statistics, ONE constant at the top of the file, with a
              "{date}" placeholder that is filled with an ISO date such as 2024-01-02 (str.format(date=...)).
Tests only go through main() with urllib.request.urlopen and time.sleep faked (no network, no sleeping):
  * old archive addresses are the ones in SOURCES (fake tells them apart by "pc.csv" in the address)
  * everything else is treated as a daily request; its ISO date is found in the address
  * a daily answer is JSON; entries are dicts {"name": "...PUT/CALL RATIO", "value": "0.85"} found anywhere
Report expectations (put_call.md in a temporary folder), all lower-cased before matching:
  * archive that ends before 2024: mentions its last date as ISO (e.g. 2019-12-31), the word "before" and 2024,
    and never says "not in the expected shape"
  * daily source used: the word "daily" and first and last day covered (ISO)
  * archive source used: the word "archive" and the range covered
  * a daily answer without both entries is "skipped" and the count is given
  * 10 failures in a row: the run "stopped" and the report says 10
  * everything refused: the word "refused"
"""
from __future__ import annotations

import io
import json
import re
import urllib.error

import pandas as pd
import pytest

from research import put_call as pc

COLS = ["trade_date", "public_date", "total_pc", "equity_pc", "put_volume", "call_volume", "spike"]
HEAD = "Cboe\nX\n\nDATE,CALL,PUT,TOTAL,P/C Ratio\n"
OLD = HEAD + "12/30/2019,1000000,800000,1800000,0.80\n12/31/2019,1000000,900000,1900000,0.90\n"


def ts(x):
    return pd.Timestamp(x)


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def day_json(total, equity, shape=0):
    """A made-up daily answer; extra ratio entries are distractors that must be ignored."""
    entries = [
        {"name": "SPX + SPXW PUT/CALL RATIO", "value": "7.77"},
        {"name": "TOTAL PUT/CALL RATIO", "value": str(total)},
        {"name": "INDEX PUT/CALL RATIO", "value": "8.88"},
        {"name": "EQUITY PUT/CALL RATIO", "value": str(equity)},
        {"name": "CBOE VOLATILITY INDEX (VIX) PUT/CALL RATIO", "value": "9.99"},
        {"name": "TOTAL VOLUME", "value": "12345"},
    ]
    if shape == 0:
        return json.dumps({"ratios": entries})
    if shape == 1:
        return json.dumps({"data": {"stats": {"ratios": entries[:4]}}, "other": entries[4:], "date": "x"})
    return json.dumps([{"title": "x", "items": entries}])


def fake_world(monkeypatch, tmp_path, daily, archive=OLD):
    """daily: function(iso_date) -> JSON text, or an exception instance to raise, or None for HTTP 404."""
    monkeypatch.setattr(pc, "RESULTS", tmp_path)
    seen, sleeps = [], []

    def fake(req, *a, **k):
        url = req if isinstance(req, str) else req.full_url
        seen.append(url)
        if "pc.csv" in url.lower():
            if isinstance(archive, Exception):
                raise archive
            return _Resp(archive.encode())
        m = re.search(r"\d{4}-\d{2}-\d{2}", url)
        assert m, f"daily address without an ISO date: {url}"
        out = daily(m.group(0))
        if isinstance(out, Exception):
            raise out
        if out is None:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return _Resp(out.encode())

    monkeypatch.setattr(pc.urllib.request, "urlopen", fake)
    monkeypatch.setattr(pc.time, "sleep", lambda s=0, *_: sleeps.append(s), raising=False)
    return seen, sleeps


def daily_seen(seen):
    return [u for u in seen if "pc.csv" not in u.lower()]


def dates_of(seen):
    return [re.search(r"\d{4}-\d{2}-\d{2}", u).group(0) for u in daily_seen(seen)]


def report(tmp_path):
    return (tmp_path / "put_call.md").read_text()


def saved(tmp_path):
    return pd.read_csv(tmp_path / "put_call.csv")


def three_days(d):
    return {
        "2024-01-02": day_json(0.80, 0.55, 0),
        "2024-01-03": day_json("0.90", "0.60", 1),
        "2024-01-04": day_json(1.0, 0.65, 2),
    }.get(d)


# ---- the constant ----

def test_daily_url_constant():
    assert isinstance(pc.DAILY_URL, str) and pc.DAILY_URL.startswith("https://")
    assert "{date}" in pc.DAILY_URL
    assert "cboe" in pc.DAILY_URL.lower()
    low = pc.DAILY_URL.lower()
    assert "key" not in low and "token" not in low
    assert "2024-01-02" in pc.DAILY_URL.format(date="2024-01-02")
    # old archive addresses stay
    assert any("totalpc" in s for s in pc.SOURCES) and any("equitypc" in s for s in pc.SOURCES)


# ---- old archive that stops before 2024 ----

def test_old_archive_report_gives_last_date_not_wrong_shape(tmp_path, monkeypatch):
    fake_world(monkeypatch, tmp_path, lambda d: None)
    pc.main()
    low = report(tmp_path).lower()
    assert "2019-12-31" in low
    assert "before" in low and "2024" in low
    assert "not in the expected shape" not in low
    assert "traceback" not in low


def test_old_archive_alone_gives_no_csv_when_daily_refused(tmp_path, monkeypatch):
    fake_world(monkeypatch, tmp_path, lambda d: urllib.error.HTTPError("u", 403, "Forbidden", {}, None))
    pc.main()
    low = report(tmp_path).lower()
    assert not (tmp_path / "put_call.csv").exists()
    assert "refused" in low
    assert "2019-12-31" in low and "before" in low
    assert "stopped" in low and "10" in low
    assert "traceback" not in low and "httperror" not in low
    assert "put" in low and "call" in low          # still explains the idea


def test_archive_that_covers_2024_is_used_without_daily_requests(tmp_path, monkeypatch):
    days = pd.bdate_range("2024-03-04", periods=5)
    rows_t = [f"{d.month}/{d.day}/{d.year},1000000,800000,1800000,0.80" for d in days]
    rows_e = [f"{d.month}/{d.day}/{d.year},600000,300000,900000,0.50" for d in days]
    text_t, text_e = HEAD + "\n".join(rows_t) + "\n", HEAD + "\n".join(rows_e) + "\n"
    monkeypatch.setattr(pc, "RESULTS", tmp_path)
    seen = []

    def fake(req, *a, **k):
        url = req if isinstance(req, str) else req.full_url
        seen.append(url)
        return _Resp((text_e if "equity" in url.lower() else text_t).encode())

    monkeypatch.setattr(pc.urllib.request, "urlopen", fake)
    monkeypatch.setattr(pc.time, "sleep", lambda *_: None, raising=False)
    pc.main()
    assert daily_seen(seen) == []
    assert len(saved(tmp_path)) == 5
    low = report(tmp_path).lower()
    assert "archive" in low
    assert "2024-03-04" in low and "2024-03-08" in low


# ---- daily source ----

def test_daily_answers_make_one_row_per_day(tmp_path, monkeypatch):
    fake_world(monkeypatch, tmp_path, three_days)
    pc.main()
    t = saved(tmp_path)
    assert list(t.columns) == COLS
    assert list(t["trade_date"]) == ["2024-01-02", "2024-01-03", "2024-01-04"]
    assert list(t["total_pc"]) == pytest.approx([0.80, 0.90, 1.0])
    assert list(t["equity_pc"]) == pytest.approx([0.55, 0.60, 0.65])   # distractors 7.77/8.88/9.99 ignored
    assert list(t["public_date"]) == ["2024-01-03", "2024-01-04", "2024-01-05"]
    assert t["spike"].isna().all()                                      # fewer than 20 earlier days
    low = report(tmp_path).lower()
    assert "daily" in low
    assert "2024-01-02" in low and "2024-01-04" in low
    assert "not in the expected shape" not in low


def test_public_date_skips_weekend_for_friday(tmp_path, monkeypatch):
    fake_world(monkeypatch, tmp_path, lambda d: day_json(0.8, 0.5) if d in ("2024-01-04", "2024-01-05") else None)
    pc.main()
    t = saved(tmp_path)
    assert list(t["trade_date"]) == ["2024-01-04", "2024-01-05"]
    assert list(t["public_date"]) == ["2024-01-05", "2024-01-08"]


def test_requests_are_one_day_each_in_range_and_polite(tmp_path, monkeypatch):
    seen, sleeps = fake_world(monkeypatch, tmp_path, three_days)
    pc.main()
    ds = dates_of(seen)
    assert ds == sorted(ds) and len(ds) == len(set(ds))
    assert "2024-01-01" <= ds[0] <= "2024-01-02"
    assert {"2024-01-02", "2024-01-03", "2024-01-04"} <= set(ds)
    assert len(sleeps) >= len(seen) - 1 and all(s > 0 for s in sleeps)
    assert all(u.startswith("https://") for u in daily_seen(seen))
    assert daily_seen(seen)[0].startswith(pc.DAILY_URL.split("{date}")[0])


def test_stops_after_ten_failures_in_a_row_with_plain_message(tmp_path, monkeypatch):
    seen, _ = fake_world(monkeypatch, tmp_path, three_days)
    pc.main()
    n = len(daily_seen(seen))
    assert 13 <= n <= 25, n                         # 3 good days + 10 failures (+ a holiday or weekend or two)
    low = report(tmp_path).lower()
    assert "stopped" in low and "10" in low
    assert "traceback" not in low


def test_failures_in_a_row_counter_resets_after_a_good_day(tmp_path, monkeypatch):
    good = {"2024-01-02", "2024-01-10", "2024-01-18", "2024-01-26"}     # gaps of 7 days; 21+ failures in total
    fake_world(monkeypatch, tmp_path, lambda d: day_json(0.8, 0.5) if d in good else None)
    pc.main()
    assert list(saved(tmp_path)["trade_date"]) == sorted(good)


def test_url_errors_count_as_failures_too(tmp_path, monkeypatch):
    seen, _ = fake_world(monkeypatch, tmp_path,
                         lambda d: three_days(d) or urllib.error.URLError("no network"))
    pc.main()
    assert len(saved(tmp_path)) == 3
    assert 13 <= len(daily_seen(seen)) <= 25


def test_never_asks_before_2024_or_after_yesterday(tmp_path, monkeypatch):
    seen, _ = fake_world(monkeypatch, tmp_path, lambda d: day_json(0.8, 0.5))
    pc.main()
    ds = dates_of(seen)
    yesterday = (pd.Timestamp.today().normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert "2024-01-01" <= ds[0] <= "2024-01-02"
    assert max(ds) <= yesterday
    assert max(ds) >= (pd.Timestamp(yesterday) - pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    assert len(ds) == len(set(ds))
    t = saved(tmp_path)
    assert (pd.to_datetime(t["trade_date"]) >= ts("2024-01-01")).all()
    assert (pd.to_datetime(t["trade_date"]) <= ts(yesterday)).all()
    assert not pd.to_datetime(t["trade_date"]).duplicated().any()


# ---- skipped answers ----

def test_answer_without_the_entries_is_skipped_and_counted(tmp_path, monkeypatch):
    def daily(d):
        if d == "2024-01-03":
            return json.dumps({"ratios": [{"name": "SPX PUT/CALL RATIO", "value": "1.1"},
                                          {"name": "VOLUME", "value": "5"}]})
        return three_days(d)

    fake_world(monkeypatch, tmp_path, daily)
    pc.main()
    assert list(saved(tmp_path)["trade_date"]) == ["2024-01-02", "2024-01-04"]
    low = report(tmp_path).lower()
    assert re.search(r"skipped\D{0,30}\b1\b|\b1\b\D{0,30}skipped", low), low
    assert "traceback" not in low


@pytest.mark.parametrize("bad", [
    "<html>Not json</html>", "", "null", "[]", "{}", '"text"', "42",
    json.dumps({"ratios": [{"name": "TOTAL PUT/CALL RATIO", "value": "0.8"}]}),          # equity missing
    json.dumps({"ratios": [{"name": "EQUITY PUT/CALL RATIO", "value": "0.5"}]}),         # total missing
    json.dumps({"ratios": [{"name": "TOTAL PUT/CALL RATIO", "value": "n/a"},
                           {"name": "EQUITY PUT/CALL RATIO", "value": ""}]}),            # not numbers
    json.dumps({"ratios": [{"value": "0.8"}, {"name": None}, "x", 3]}),                  # odd entries
])
def test_odd_daily_answers_never_crash(tmp_path, monkeypatch, bad):
    fake_world(monkeypatch, tmp_path, lambda d: bad if d == "2024-01-03" else three_days(d))
    pc.main()  # must not raise
    assert list(saved(tmp_path)["trade_date"]) == ["2024-01-02", "2024-01-04"]
    low = report(tmp_path).lower()
    assert "skipped" in low
    assert "traceback" not in low and "keyerror" not in low and "typeerror" not in low


# ---- spike and public dates still use no later day ----

def _long_daily(d):
    days = [x for x in pd.bdate_range("2024-01-02", "2024-02-06") if x != ts("2024-01-15")]
    if ts(d) not in days:
        return None
    return day_json(0.8, 1.0 if d == "2024-02-06" else 0.5)


def test_spike_and_known_by_from_daily_data(tmp_path, monkeypatch):
    fake_world(monkeypatch, tmp_path, _long_daily)
    pc.main()
    t = saved(tmp_path)
    assert len(t) == 25
    assert t.iloc[:20]["spike"].isna().all()
    assert t[t["trade_date"] == "2024-02-06"].iloc[0]["spike"] == pytest.approx(2.0)
    assert t[t["trade_date"] == "2024-01-12"].iloc[0]["public_date"] == "2024-01-16"   # MLK day skipped
    k = pc.known_by(t, "2024-01-16")
    assert (pd.to_datetime(k["public_date"]) <= ts("2024-01-16")).all()
    assert ts(k["trade_date"].max()) == ts("2024-01-12")
    assert len(pc.known_by(t, "2024-01-02")) == 0


def test_old_csv_removed_when_nothing_usable(tmp_path, monkeypatch):
    (tmp_path / "put_call.csv").write_text("stale")
    fake_world(monkeypatch, tmp_path, lambda d: urllib.error.HTTPError("u", 403, "F", {}, None))
    pc.main()
    assert not (tmp_path / "put_call.csv").exists()
    assert report(tmp_path).strip()


def test_user_agent_sent_on_daily_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "RESULTS", tmp_path)
    agents = []

    def fake(req, *a, **k):
        url = req.full_url
        agents.append(req.get_header("User-agent"))
        if "pc.csv" in url.lower():
            return _Resp(OLD.encode())
        d = re.search(r"\d{4}-\d{2}-\d{2}", url).group(0)
        out = three_days(d)
        if out is None:
            raise urllib.error.HTTPError(url, 404, "x", {}, None)
        return _Resp(out.encode())

    monkeypatch.setattr(pc.urllib.request, "urlopen", fake)
    monkeypatch.setattr(pc.time, "sleep", lambda *_: None, raising=False)
    pc.main()
    assert agents and all(a == pc.USER_AGENT for a in agents)
