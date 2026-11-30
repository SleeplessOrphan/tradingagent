"""Task 109: where the champion wins and loses in jumpy markets (research/jumpy_losses.py).

Expected module: research.jumpy_losses with
  tag_trades(trades, spy)  -> list of dicts, one per input trade, in the same order. Each input trade is a dict like
        the ones agent.regimes.run_one keeps: {"date" (entry day), "symbol", "kind" ("call"/"put"), "pnl", ...}.
        Each output dict keeps those keys and adds "label" (smooth/flat/jumpy), "fast_moves", "slide", "not_quiet"
        (bools: warning on at the last S&P close BEFORE the entry day).
  build(per_start, out_md=..., out_json=...) -> dict; per_start is a list (one entry per start date) of tagged-trade
        lists. Writes both files and returns the result dict (see the shape asserted below).
  main(argv) with --source and --years; writes to OUT_MD / OUT_JSON (module constants).
"""
import json
import re

import numpy as np
import pandas as pd
import pytest

from agent import quarter_blocks as qb
from research import jumpy_warning
from research import jumpy_losses as jl


def make_spy(n=420, seed=3):
    """Made-up SPY: calm drift, then a violent stretch (so all labels / warnings can differ)."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0006, 0.004, n)
    r[200:260] = rng.normal(-0.004, 0.025, 60)
    idx = pd.bdate_range("2023-01-02", periods=n)
    return pd.Series(100 * np.cumprod(1 + r), index=idx)


def trade(day, sym="AAPL", kind="call", pnl=10.0):
    return {"date": str(pd.Timestamp(day).date()), "symbol": sym, "kind": kind, "pnl": pnl,
            "price": 1.0, "qty": 1, "exit_date": None, "reason": "x", "exit_price": 1.0}


def test_tags_match_independent_computation():
    spy = make_spy()
    days = [spy.index[i] for i in (30, 150, 210, 240, 300, 400)]
    trades = [trade(d, sym=s, kind=k) for d, s, k in zip(days, "ABCDEF", ["call", "put"] * 3)]
    out = jl.tag_trades(trades, spy)
    assert len(out) == len(trades)
    flags = jumpy_warning.warning_flags(spy)
    seen_labels = set()
    for t, o in zip(trades, out):
        d = pd.Timestamp(t["date"])
        assert o["symbol"] == t["symbol"] and o["kind"] == t["kind"] and o["pnl"] == t["pnl"]
        prior = flags[flags.index < d].iloc[-1]
        for w in jumpy_warning.WARNINGS:
            assert o[w] is bool(prior[w]) or o[w] == bool(prior[w]), w
        assert o["label"] == qb.kind(spy, d.to_period("Q"))["kind"]
        seen_labels.add(o["label"])
    assert len(seen_labels) >= 2   # the sample really exercises different labels


def test_warning_uses_no_close_from_entry_day_or_later():
    spy = make_spy()
    for i in (215, 230, 250):
        entry = spy.index[i]
        base = jl.tag_trades([trade(entry)], spy)[0]
        for bump in (0.5, 1.6):   # wildly different closes from the entry day onward
            spy2 = spy.copy()
            spy2.iloc[i:] = spy2.iloc[i:] * bump
            alt = jl.tag_trades([trade(entry)], spy2)[0]
            for w in jumpy_warning.WARNINGS:
                assert alt[w] == base[w], (i, w)


def test_warning_is_the_evening_before_not_the_entry_close():
    # A crash on the entry day itself must not switch the warning on for that trade; the next day's trade sees it.
    idx = pd.bdate_range("2023-01-02", periods=150)
    spy = pd.Series(np.linspace(100, 130, 150), index=idx)
    spy.iloc[100:] = spy.iloc[100:] * 0.7   # crash on day 100
    on_crash_day = jl.tag_trades([trade(idx[100])], spy)[0]
    next_day = jl.tag_trades([trade(idx[101])], spy)[0]
    assert not on_crash_day["slide"]
    assert next_day["slide"]


def test_entry_before_any_close_is_warning_off():
    spy = make_spy()
    o = jl.tag_trades([trade(spy.index[0])], spy)[0]
    assert not any(o[w] for w in jumpy_warning.WARNINGS)


def test_entry_on_a_weekend_uses_last_earlier_close():
    spy = make_spy()
    sat = spy.index[220] + pd.Timedelta(days=(5 - spy.index[220].weekday()) % 7 or 7)
    mon = sat + pd.Timedelta(days=2)
    a = jl.tag_trades([trade(sat)], spy)[0]
    b = jl.tag_trades([trade(mon)], spy)[0]
    for w in jumpy_warning.WARNINGS:
        assert a[w] == b[w], w   # Saturday and Monday both see Friday's close as the last one
    assert a["label"] == b["label"]


def test_empty_trade_list():
    assert jl.tag_trades([], make_spy()) == []


def test_reuses_the_warning_module_not_a_copy():
    src = open(jl.__file__).read()
    assert "jumpy_warning" in src
    assert "rolling(" not in src and "SLIDE_DROP" not in src.replace("jumpy_warning.SLIDE_DROP", "")


# ---------- report ----------

def group(n, sym, label="jumpy", kind="put", on=True, wins=None, pnl_win=5.0, pnl_loss=-8.0):
    wins = n // 2 if wins is None else wins
    rows = []
    for i in range(n):
        rows.append({"date": "2024-02-01", "symbol": sym, "kind": kind, "pnl": pnl_win if i < wins else pnl_loss,
                     "label": label, "fast_moves": on, "slide": on, "not_quiet": on})
    return rows


def five(rows):
    return [list(rows) for _ in range(5)]


def lines_for(md, name):
    return [ln for ln in md.splitlines()
            if ln.startswith("|") and ln.strip("| ").split("|")[0].strip().lower() == name.lower()]


def build_sample(tmp_path, rows):
    md, js = tmp_path / "o.md", tmp_path / "o.json"
    res = jl.build(five(rows), out_md=md, out_json=js)
    return res, md.read_text(), json.loads(js.read_text())


def test_report_has_all_tables(tmp_path):
    rows = (group(12, "AAA", "jumpy", "put", True) + group(12, "BBB", "smooth", "call", False)
            + group(12, "CCC", "flat", "call", True))
    _, md, data = build_sample(tmp_path, rows)
    low = md.lower()
    for word in ("smooth", "flat", "jumpy", "fast moves", "slide", "not quiet", "call", "put", "aaa", "ccc"):
        assert word in low, word
    # tables for: labels, three warnings, and in "warning on" calls vs puts and ticker => at least 6 markdown tables
    tables = len(re.findall(r"^\|\s*-{3,}", md, flags=re.M))
    assert tables >= 6
    for h in ("number of trades", "trades"):
        if h in low:
            break
    else:
        pytest.fail("no trade count column")
    assert "profit" in low and ("made money" in low or "win" in low or "share" in low)
    assert json.loads(json.dumps(data)) == data


def test_json_numbers(tmp_path):
    # 12 trades per start date, 7 winners at +5, 5 losers at -8 => pnl 35-40 = -5 per start date
    rows = group(12, "AAA", "jumpy", "put", True, wins=7)
    res, _, data = build_sample(tmp_path, rows)
    for r in (res, data):
        g = r["labels"]["jumpy"]
        assert g["trades"] == 12
        assert g["win_share"] == pytest.approx(7 / 12, abs=1e-3)
        assert g["pnl"] == pytest.approx(-5.0)
        assert g["per_start_trades"] == [12] * 5
        assert r["warnings"]["slide"]["on"]["trades"] == 12
        assert "off" not in r["warnings"]["slide"] or r["warnings"]["slide"]["off"]["trades"] == 0
        assert r["warning_on"]["kind"]["put"]["trades"] == 12
        assert r["warning_on"]["ticker"]["AAA"]["trades"] == 12


def test_average_over_start_dates_and_per_start_counts(tmp_path):
    counts = [10, 20, 10, 20, 10]
    per_start = [group(c, "AAA", "jumpy", "put", True, wins=c, pnl_win=2.0) for c in counts]
    md, js = tmp_path / "o.md", tmp_path / "o.json"
    res = jl.build(per_start, out_md=md, out_json=js)
    g = res["labels"]["jumpy"]
    assert g["per_start_trades"] == counts
    assert g["trades"] == pytest.approx(14.0)
    assert g["pnl"] == pytest.approx(28.0)   # mean of 20,40,20,40,20
    assert g["win_share"] == pytest.approx(1.0)


def test_too_few_trades_marker_boundary(tmp_path):
    rows = group(9, "NINE", "jumpy", "put", True) + group(10, "TEN", "smooth", "call", True)
    _, md, _ = build_sample(tmp_path, rows)
    nine, ten = lines_for(md, "NINE"), lines_for(md, "TEN")
    assert nine and ten
    assert all("too few trades to trust" in ln for ln in nine)
    assert not any("too few trades to trust" in ln for ln in ten)
    # whole-label groups: jumpy has 9 (marked), smooth has 10 (not marked)
    assert all("too few trades to trust" in ln for ln in lines_for(md, "jumpy"))
    assert not any("too few trades to trust" in ln for ln in lines_for(md, "smooth"))


def test_no_marker_when_everything_is_big(tmp_path):
    rows = group(30, "AAA", "jumpy", "put", True) + group(30, "BBB", "smooth", "call", False)
    _, md, _ = build_sample(tmp_path, rows)
    for name in ("AAA", "BBB", "jumpy", "smooth"):
        assert not any("too few trades to trust" in ln for ln in lines_for(md, name))


def first_paragraph(md):
    paras = [p.strip() for p in re.split(r"\n\s*\n", md.strip())]
    paras = [p for p in paras if not p.startswith("#") and not p.startswith("|")]
    return paras[0]


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s]


def test_two_sentence_summary_names_biggest_loser(tmp_path):
    rows = (group(15, "LOSER", "jumpy", "put", True, wins=0, pnl_loss=-50.0)
            + group(15, "GOOD", "smooth", "call", False, wins=15, pnl_win=9.0)
            + group(15, "FINE", "flat", "call", False, wins=15, pnl_win=9.0))
    _, md, _ = build_sample(tmp_path, rows)
    # the report starts with a title, then the summary before any table
    assert md.lstrip().startswith("#")
    body = [ln for ln in md.splitlines() if ln.strip() and not ln.startswith("#")]
    assert not body[0].startswith("|")
    summary = first_paragraph(md)
    assert len(sentences(summary)) == 2
    low = summary.lower()
    assert "loser" in low or "jumpy" in low or "put" in low


def test_summary_still_two_sentences_with_no_trades(tmp_path):
    md, js = tmp_path / "o.md", tmp_path / "o.json"
    jl.build([[], [], [], [], []], out_md=md, out_json=js)
    assert len(sentences(first_paragraph(md.read_text()))) == 2
    json.loads(js.read_text())


def test_summary_with_no_losing_group(tmp_path):
    rows = group(15, "AAA", "smooth", "call", False, wins=15, pnl_win=4.0)
    _, md, _ = build_sample(tmp_path, rows)
    assert len(sentences(first_paragraph(md))) == 2


# ---------- end to end, offline ----------

def test_synthetic_short_run_writes_both_files(tmp_path, monkeypatch):
    md, js = tmp_path / "jumpy_losses.md", tmp_path / "jumpy_losses.json"
    monkeypatch.setattr(jl, "OUT_MD", md)
    monkeypatch.setattr(jl, "OUT_JSON", js)
    assert jl.main(["--source", "synthetic", "--years", "1"]) == 0
    assert md.exists() and js.exists()
    json.loads(js.read_text())
    assert len(sentences(first_paragraph(md.read_text()))) == 2
    assert md.read_text().lstrip().startswith("#")


def test_cli_options_exist():
    import argparse
    src = open(jl.__file__).read()
    assert "--source" in src and "--years" in src and '"auto"' in src
    assert isinstance(argparse.ArgumentParser, type)
