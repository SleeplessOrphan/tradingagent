"""Practice books for the Magic 8 Ball ideas #45, #54 and #62: log only, never touch a broker."""
import json

import numpy as np
import pandas as pd

from agent import shadow_crazy as sc


def _prices(n=160, seed=1, loner="ORCL"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2026-03-02", periods=n)
    common = rng.normal(0.001, 0.01, n)
    out = {}
    for s in sc.NAMES:
        own = rng.normal(0, 0.01, n)
        moves = own if s == loner else common + 0.3 * own
        out[s] = pd.DataFrame({"close": 100 * np.exp(np.cumsum(moves))}, index=idx)
    return out, idx


def test_odd_one_out_picks_the_loner_and_holds_one_call_at_a_time():
    prices, idx = _prices()
    r = sc.simulate(prices, idx[100].date().isoformat(), "odd45")
    assert r["trades"] >= 1 and r["entries"][0]["symbol"] == "ORCL"
    opened = sorted((t["date"], t.get("exit_date") or "9999") for t in r["entries"])
    assert all(a[1] <= b[0] for a, b in zip(opened, opened[1:]))   # never two at once


def test_left_behind_buys_the_one_name_that_fell_on_a_good_day():
    prices, idx = _prices()
    d = idx[120]
    for s in sc.NAMES:   # everything up 1% that day, except TSLA down 3%
        f = 0.97 if s == "TSLA" else 1.01
        prices[s].loc[d:, "close"] *= f
    r = sc.simulate(prices, d.date().isoformat(), "left54")
    first = [t for t in r["entries"] if t["date"] == d.date().isoformat()]
    assert [t["symbol"] for t in first] == ["TSLA"]


def test_round_number_buys_the_strike_just_above_a_calm_name():
    prices, idx = _prices()
    d = idx[140]
    rng = np.random.default_rng(3)
    wild = rng.normal(0, 0.03, len(idx))   # big swings early on, calm in the last 60 days
    wild[-60:] = rng.normal(0, 0.002, 60)
    path = np.exp(np.cumsum(wild + 0.002))
    for s in sc.NAMES:   # AAPL ends day d at 199.2, just under 200; the others sit at 155, far from a round number
        target = 199.2 if s == "AAPL" else 155.0
        prices[s] = pd.DataFrame({"close": path / path[140] * target}, index=idx)
    r = sc.simulate(prices, d.date().isoformat(), "round62")
    today = [t for t in r["entries"] if t["date"] == d.date().isoformat()]
    assert any(t["symbol"] == "AAPL" and t["strike"] == 200 for t in today)


def test_run_gives_three_books_with_plain_numbers_and_no_orders():
    src = open(sc.__file__).read()
    assert "broker" not in src.split('"""')[2] and "alpaca" not in src.lower().split('"""')[2]   # no order path at all
    prices, idx = _prices()
    r = sc.run(prices, idx[100].date().isoformat())
    json.dumps(r)   # saved as plain JSON
    assert [t["id"] for t in r["ideas"]] == ["odd45", "left54", "round62", "split138"]
    for t in r["ideas"]:
        assert not t.get("error") and t["curve"][0][0] == idx[100].date().isoformat()
        assert isinstance(t["return"], float) and t["curve"][0][1] <= sc.BOOK


def test_nothing_to_do_before_the_start_date():
    prices, _ = _prices()
    r = sc.run(prices, "2999-01-01")
    assert all(t["curve"] == [] and t["return"] is None and t["trades"] == 0 for t in r["ideas"])


def test_earlier_versions_are_practice_traded_and_follow_the_champion():
    from agent import shadow
    assert shadow.practice_versions("v12") == ["v9", "v10", "v11"]
    assert shadow.practice_versions("v13")[-1] == "v12" or "v12" not in __import__("agent.regimes").regimes.VERSIONS
    assert shadow.practice_versions("c900") == ["v9", "v10"]   # not a plain version: v9 and v10 only
    for v in shadow.PRACTICE:
        assert v in shadow.TRACKS
    assert "risk5" in shadow.TRACKS   # the champion at 5% per trade, no brakes


def test_three_way_split_is_the_average_of_the_three_books():
    prices, idx = _prices()
    r = sc.run(prices, idx[100].date().isoformat())
    books = {t["id"]: t for t in r["ideas"]}
    s = books["split138"]
    assert not s.get("error") and len(s["curve"]) == len(books["odd45"]["curve"])
    last = [books[k]["curve"][-1][1] for k in ("odd45", "left54", "round62")]
    assert abs(s["curve"][-1][1] - sum(last) / 3) < 0.02
    assert s["trades"] == sum(books[k]["trades"] for k in ("odd45", "left54", "round62"))


def test_race_holds_whichever_did_better_over_the_last_ten_days():
    days = [d.date().isoformat() for d in pd.bdate_range("2026-12-01", periods=30)]
    champ = [[d, 100000.0 * (1.01 ** k)] for k, d in enumerate(days)]          # rises 1% a day
    idea = {"id": "round62", "name": "#62 round-number magnet",
            "curve": [[d, 100000.0 * (0.99 ** k)] for k, d in enumerate(days)]}  # falls 1% a day
    r = sc.race(champ, idea, "v12")
    assert r["holding"] == "v12" and r["switches"] == 0
    assert abs(r["curve"][-1][1] - champ[-1][1]) < 1   # always with the champion, so it matches it
    flipped = sc.race(idea["curve"], {**idea, "curve": champ}, "v12")
    assert flipped["holding"] == "#62 round-number magnet"
    assert flipped["curve"][-1][1] < champ[-1][1]      # first 10 days with the falling book, no peeking


def test_races_are_added_for_62_and_138():
    prices, idx = _prices()
    crazy = sc.run(prices, idx[100].date().isoformat())
    champ = [[d, 100000.0] for d, _ in crazy["ideas"][0]["curve"]]
    sc.add_races(crazy, champ, "v12")
    ids = [t["id"] for t in crazy["ideas"]]
    assert ids[-2:] == ["race_round62", "race_split138"]
    assert all(not t.get("error") and t["curve"] for t in crazy["ideas"][-2:])
