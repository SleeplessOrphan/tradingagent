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
    assert [t["id"] for t in r["ideas"]] == ["odd45", "left54", "round62", "loner113", "split138"]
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


def test_tech_books_178_and_187_trade_on_their_signals_only():
    from agent import shadow_tech as st
    idx = pd.bdate_range("2025-01-01", periods=140)
    rng = np.random.default_rng(5)
    prices = {s: pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0.001, 0.015, len(idx))))}, index=idx)
              for s in st.CYBER}
    calm = pd.Series(100.0, index=pd.date_range("2024-11-01", "2025-07-30"))
    hack = calm.copy()
    hack[pd.Timestamp("2025-05-05")] = 400.0          # one day of very high 'Data breach' reads
    books = st.run(prices, "2025-04-01", {"hack_wiki": hack, "hack_hn": pd.Series(dtype=float), "ai_wiki": calm})
    b = {x["id"]: x for x in books}
    assert not b["cyber178"].get("error") and not b["cyber187"].get("error")
    dates = [t["date"] for t in b["cyber178"]["entries"]]
    assert dates and dates[0] == "2025-05-06" and dates[-1] <= "2025-05-09"   # known the next day, for a few days
    launches = {t["date"] for t in b["cyber187"]["entries"]}
    assert launches == {"2025-04-07", "2025-04-17", "2025-05-23"}   # first trading day after 5 Apr, 16 Apr, 22 May
    assert all(t["symbol"] in st.LAUNCH_BUYS for t in b["cyber187"]["entries"])
    json.dumps(books)


def test_tech_books_find_nothing_when_downloads_fail():
    from agent import shadow_tech as st
    idx = pd.bdate_range("2026-11-02", periods=25)
    prices = {s: pd.DataFrame({"close": np.linspace(100, 110, len(idx))}, index=idx) for s in st.CYBER}
    empty = {"hack_wiki": pd.Series(dtype=float), "hack_hn": pd.Series(dtype=float), "ai_wiki": pd.Series(dtype=float)}
    books = st.run(prices, "2026-11-20", empty)
    assert all(x["trades"] == 0 and x["curve"][-1][1] == st.sc.BOOK for x in books)


def test_gap_switch_moves_to_an_idea_when_the_champion_slips_and_back_when_it_recovers():
    prices, idx = _prices(n=200)
    start = idx[120].date().isoformat()
    days = [d.date().isoformat() for d in idx]
    # the champion fell 5% over the 20 days before the start, then climbs 0.5% a day
    history = [[d, 100.0 - 0.25 * max(0, k - 100)] for k, d in enumerate(days[:121])]
    live = [[d, 100000 * 1.005 ** k] for k, d in enumerate(days[120:])]
    r = sc.gap_switch(prices, start, live, history, "v14")
    json.dumps(r)
    assert r["curve"][0] == [start, sc.BOOK] and r["switches"] >= 2
    assert r["switch_log"][0]["date"] == start and r["switch_log"][0]["to"] in ("#138 three-way split", "#113 loner going up", "#62 round-number magnet")
    assert r["switch_log"][1]["to"] == "v14" and r["holding"] == "v14"


def test_gap_switch_stays_with_the_champion_while_it_does_well():
    prices, idx = _prices(n=200)
    start = idx[120].date().isoformat()
    days = [d.date().isoformat() for d in idx]
    history = [[d, 100 * 1.003 ** k] for k, d in enumerate(days[:121])]
    live = [[d, 100000 * 1.003 ** k] for k, d in enumerate(days[120:])]
    r = sc.gap_switch(prices, start, live, history, "v14")
    assert r["switches"] == 0 and r["holding"] == "v14"
    assert abs(r["curve"][-1][1] / sc.BOOK - 1.003 ** (len(live) - 1)) < 1e-6


def test_gap_switch_treats_a_flat_champion_as_a_gap():
    prices, idx = _prices(n=200)
    start = idx[120].date().isoformat()
    days = [d.date().isoformat() for d in idx]
    history = [[d, 150.0] for d in days[:121]]                 # sat out: no change at all
    live = [[d, 100000.0] for d in days[120:]]
    r = sc.gap_switch(prices, start, live, history, "v15")
    assert r["switch_log"] and r["switch_log"][0]["date"] == start and r["holding"] != "v15"
