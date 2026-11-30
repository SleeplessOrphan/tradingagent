"""Task 67: does pausing new trades while a jumpy-market warning is on help the champion?

Expected module: research/jumpy_switch.py (run as `python -m research.jumpy_switch`) with
  OUT_DIR   Path of the results folder (research/results); main() writes OUT_DIR / "jumpy_switch.md".
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Its constructor takes the warning
            name, one of research.jumpy_warning.WARNINGS ("fast_moves", "slide", "not_quiet"), as its first
            positional argument, keeps it as `.warning`, and rejects any other name (ValueError or KeyError).
            setup(strategy, data) reads the S&P closes from the backtest's long table `data` (columns "date",
            "symbol", "close"; rows for SPY and other symbols, in any order).
            adjust(i, day, fc) returns None (skip the new trade) when the chosen warning, worked out by
            research.jumpy_warning.warning_flags from the SPY closes up to the evening of fc.date (the forecast's
            evening; the trade would open the next morning, `day`), is on; otherwise it returns fc unchanged.
            If SPY has no close on fc.date, the latest SPY close before it counts. Before any SPY close, or with no
            SPY rows at all, nothing is skipped. Calls and puts are treated alike.
            Open trades are left alone: only_extra is False, extra() adds nothing, and the overlay never asks for
            an early exit (no should_exit, or one that always says no).
  main(argv=None)  argv: --source (default "auto"), --years. Calls research.signal_test.compare (looked up as
            signal_test.compare at call time) once per warning, with a zero-argument callable that builds a fresh
            overlay, and a different name/out per warning. Then writes one combined report OUT_DIR/jumpy_switch.md:
            a two-sentence plain-English summary first (the best warning and its verdict), a "switch rules"
            section (measure, threshold, what happens when it trips and when it switches back) for every warning,
            then for each warning its verdict followed by its 5 start-date rows.
No saved samples: every price here is made up inside the tests.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent import quarter_blocks as qb
from agent.model import Forecast, ForecastModel
from agent.overlays import QUIET, Overlay
from agent.strategy import for_model
from research import jumpy_switch as js
from research import jumpy_warning as jw
from research import signal_test as st
from research.multi_start import START_DATES

NAMES = ("fast_moves", "slide", "not_quiet")
OUTCOMES = ("keep", "drop", "needs more data")
LABEL_RE = {"fast_moves": r"fast[ _-]?moves?", "slide": r"\bslide\b", "not_quiet": r"not[ _-]?quiet"}


# ---- helpers ------------------------------------------------------------------------------------------------

def _cls():
    found = [c for c in vars(js).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == js.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/jumpy_switch.py, found {found}"
    return found[0]


def _strategy():
    return for_model(ForecastModel)


def _calm_crash_calm(n_before=100, n_after=130, start="2024-01-02"):
    """A gentle, steady climb (every warning off once there is enough history), a crash (-8%, -5%, -5% on three
    days in a row; returned: the first crash day), then a long gentle climb again (every warning off by the end)."""
    idx = pd.bdate_range(start, periods=n_before + 3 + n_after)
    r = np.where(np.arange(len(idx)) % 2 == 0, 0.0015, 0.0005)
    r[n_before:n_before + 3] = [-0.08, -0.05, -0.05]
    close = pd.Series(100 * np.exp(np.log1p(r).cumsum()), index=idx)
    return close, idx[n_before]


def _jumpy_other(idx):
    """A wild stock (AAPL) that would set off every warning on calm S&P days: only SPY may be read."""
    r = np.where(np.arange(len(idx)) % 2 == 0, 0.06, -0.07)
    return pd.Series(100 * np.exp(np.log1p(r).cumsum()), index=idx)


def _frame(spy: pd.Series, other: bool = True, shuffle: bool = False, dup: bool = False) -> pd.DataFrame:
    """The backtest's long table: one row per (date, symbol)."""
    parts = [pd.DataFrame({"date": spy.index, "symbol": "SPY", "close": spy.values, "open": spy.values})]
    if other:
        o = _jumpy_other(spy.index)
        parts.append(pd.DataFrame({"date": o.index, "symbol": "AAPL", "close": o.values, "open": o.values}))
    d = pd.concat(parts, ignore_index=True)
    if dup:
        d = pd.concat([d, d[d["symbol"] == "SPY"].iloc[::7]], ignore_index=True)
    d = d.sort_values(["date", "symbol"]).reset_index(drop=True)
    if shuffle:
        d = d.sample(frac=1.0, random_state=5).reset_index(drop=True)
    return d


def _built(warning, spy, **kw):
    o = _cls()(warning)
    o.setup(_strategy(), _frame(spy, **kw))
    return o


def _ask(o, d, next_day=None, symbol="AAPL", p_up=0.7, i=0):
    d = pd.Timestamp(d)
    nxt = pd.Timestamp(next_day) if next_day is not None else d + pd.offsets.BDay(1)
    fc = Forecast(symbol, d, p_up)
    return fc, o.adjust(i, nxt, fc)


def _blocked(o, d, **kw):
    return _ask(o, d, **kw)[1] is None


def _passed(o, d, **kw):
    fc, out = _ask(o, d, **kw)
    return (out is not None and out.symbol == fc.symbol and out.p_up == fc.p_up
            and pd.Timestamp(out.date) == pd.Timestamp(fc.date))


def _expected(spy: pd.Series, w: str, d) -> bool:
    """The warning as research.jumpy_warning works it out from the SPY closes up to evening d."""
    s = spy.loc[:pd.Timestamp(d)]
    if s.empty:
        return False
    return bool(jw.warning_flags(s)[w].iloc[-1])


# ---- the overlay: shape -------------------------------------------------------------------------------------

def test_one_overlay_per_warning_that_only_filters():
    assert tuple(jw.WARNINGS) == NAMES
    spy, _ = _calm_crash_calm()
    for w in NAMES:
        o = _cls()(w)
        assert isinstance(o, Overlay)
        assert o.warning == w
        assert o.only_extra is False
        o.setup(_strategy(), _frame(spy))
        day = spy.index[-1]
        assert list(o.extra(0, day, [Forecast("AAPL", day, 0.8)])) == []


def test_unknown_warning_is_rejected():
    with pytest.raises((ValueError, KeyError)):
        _cls()("panic")


def test_open_trades_are_never_closed_early():
    spy, crash = _calm_crash_calm()
    for w in NAMES:
        o = _built(w, spy)
        if not hasattr(o, "should_exit"):
            continue

        class T:   # an open trade, as the backtest would show it
            symbol, kind, style, entry_date, entry_idx = "AAPL", "call", "", spy.index[90], 90
        for k in range(95, 140):
            assert not o.should_exit(T(), k, spy.index[k]), (w, spy.index[k])


# ---- the overlay: blocks on a warning day, passes on a calm day ---------------------------------------------

def test_fixture_really_has_calm_and_warning_days():
    """Guard for the made-up prices themselves (checked with research.jumpy_warning, not the new code)."""
    spy, crash = _calm_crash_calm()
    for w in NAMES:
        assert not _expected(spy, w, spy.index[90]), w      # calm, long enough history
        assert _expected(spy, w, crash), w                  # the first crash day
        assert _expected(spy, w, spy.index[105]), w         # a few days after the crash
        assert not _expected(spy, w, spy.index[-1]), w      # calm again at the end
        assert not _expected(spy, w, crash - pd.offsets.BDay(1)), w


def test_blocks_on_a_warning_day_and_lets_through_on_a_calm_day():
    spy, crash = _calm_crash_calm()
    for w in NAMES:
        o = _built(w, spy)
        for p in (0.8, 0.2):   # a call and a put alike
            assert _passed(o, spy.index[90], p_up=p), (w, p)
            assert _blocked(o, crash, p_up=p), (w, p)
            assert _blocked(o, spy.index[105], p_up=p), (w, p)
        for sym in ("SPY", "QQQ", "MSFT", "NVDA"):
            assert _blocked(o, crash, symbol=sym), (w, sym)
            assert _passed(o, spy.index[90], symbol=sym), (w, sym)


def test_switches_back_once_the_warning_is_off_again():
    spy, crash = _calm_crash_calm()
    for w in NAMES:
        o = _built(w, spy)
        assert _blocked(o, crash), w
        assert _passed(o, spy.index[-2]), w
        assert _passed(o, spy.index[-1]), w


def test_every_day_follows_the_imported_warning():
    spy, _ = _calm_crash_calm()
    for w in NAMES:
        o = _built(w, spy)
        flags = jw.warning_flags(spy)[w]
        assert flags.any() and not flags.all(), w
        for k, d in enumerate(spy.index[:-1]):
            assert _blocked(o, d, next_day=spy.index[k + 1], i=k) == bool(flags.loc[d]), (w, d)


def test_uses_the_warning_formulas_from_jumpy_warning(monkeypatch):
    """The study imports the warnings from research/jumpy_warning.py instead of copying their formulas: when
    those are swapped for a stand-in, the overlay follows the stand-in."""
    original = jw.warning_flags

    def fake(close):
        ix = pd.DatetimeIndex(close.index)
        return pd.DataFrame({"fast_moves": ix.day_of_week == 0, "slide": ix.day_of_week == 2,
                             "not_quiet": ix.day_of_week == 4}, index=close.index)

    monkeypatch.setattr(jw, "warning_flags", fake)
    for k, v in list(vars(js).items()):
        if v is original:
            monkeypatch.setattr(js, k, fake)
    spy, _ = _calm_crash_calm()
    calm = spy.index[60:95]
    weekday_of = {"fast_moves": 0, "slide": 2, "not_quiet": 4}
    for w in NAMES:
        o = _built(w, spy)
        for d in calm:
            assert _blocked(o, d) == (d.day_of_week == weekday_of[w]), (w, d)


def test_reads_spy_only_not_other_symbols():
    spy, _ = _calm_crash_calm()
    for w in NAMES:
        o = _built(w, spy, other=True)
        for d in spy.index[60:95]:
            assert not _expected(spy, w, d), (w, d)          # the S&P itself is calm on these days
            assert _passed(o, d), (w, d)


def test_row_order_and_duplicate_rows_change_nothing():
    spy, crash = _calm_crash_calm()
    for w in NAMES:
        a = _built(w, spy)
        b = _built(w, spy, shuffle=True, dup=True)
        for k in range(50, len(spy) - 1):
            d = spy.index[k]
            assert _blocked(a, d) == _blocked(b, d) == _expected(spy, w, d), (w, d)


def test_missing_spy_days_use_the_last_known_close():
    spy, crash = _calm_crash_calm()
    full_days = spy.index
    gone = [spy.index[80], crash + pd.offsets.BDay(3), spy.index[150]]
    thin = spy.drop(gone)
    data = _frame(spy)
    data = data[~((data["symbol"] == "SPY") & data["date"].isin(gone))]   # AAPL still trades those days
    for w in NAMES:
        o = _cls()(w)
        o.setup(_strategy(), data.reset_index(drop=True))
        for d in gone:
            assert _blocked(o, d) == _expected(thin, w, d), (w, d)
        # no S&P close on the evening of crash + 3 trading days: the reading from the evening before still stands
        assert _expected(thin, w, crash + pd.offsets.BDay(3)), w
        assert _blocked(o, crash + pd.offsets.BDay(3)), w
        assert _passed(o, spy.index[80]), w
        for k in range(50, len(full_days) - 1):
            assert _blocked(o, full_days[k]) == _expected(thin, w, full_days[k]), (w, full_days[k])


def test_before_any_spy_close_nothing_is_skipped():
    spy, _ = _calm_crash_calm()
    for w in NAMES:
        o = _built(w, spy)
        early = spy.index[0] - pd.Timedelta(days=10)
        assert _passed(o, early), w


def test_no_spy_rows_at_all_skips_nothing():
    spy, crash = _calm_crash_calm()
    data = _frame(spy)
    data = data[data["symbol"] != "SPY"].reset_index(drop=True)
    for w in NAMES:
        o = _cls()(w)
        o.setup(_strategy(), data)
        assert _passed(o, crash), w
        assert _passed(o, spy.index[90]), w


def test_short_history_single_row():
    spy, _ = _calm_crash_calm()
    one = spy.iloc[:1]
    for w in NAMES:
        o = _built(w, one)
        assert _blocked(o, one.index[0]) == _expected(one, w, one.index[0]), w


# ---- no peeking ---------------------------------------------------------------------------------------------

def test_decision_does_not_change_when_later_prices_are_added():
    spy, crash = _calm_crash_calm()
    k = spy.index.get_loc(crash)          # the short history ends the evening before the first crash day
    short = spy.iloc[:k]
    for w in NAMES:
        a = _built(w, short)
        b = _built(w, spy)
        for j in range(len(short)):
            d = short.index[j]
            nxt = spy.index[j + 1]
            assert _blocked(a, d, next_day=nxt) == _blocked(b, d, next_day=nxt), (w, d)
        assert _passed(a, short.index[-1]) and _passed(b, short.index[-1]), w


def test_trade_opening_on_the_crash_morning_uses_the_evening_before():
    """A forecast made the evening before the first crash day is traded the next morning, before that day's close
    is known: it must go through. The forecast made on the crash evening is skipped."""
    spy, crash = _calm_crash_calm()
    before = crash - pd.offsets.BDay(1)
    for w in NAMES:
        o = _built(w, spy)
        assert _passed(o, before, next_day=crash), w
        assert _blocked(o, crash, next_day=crash + pd.offsets.BDay(1)), w


def test_answer_does_not_depend_on_the_order_of_questions():
    spy, crash = _calm_crash_calm()
    for w in NAMES:
        o = _built(w, spy)
        assert _blocked(o, spy.index[105]), w
        assert _passed(o, spy.index[90]), w
        assert _passed(o, spy.index[-1]), w
        assert _blocked(o, crash), w
        assert _passed(o, crash - pd.offsets.BDay(1)), w


# ---- in a real backtest: new trades stop while the warning is on, open trades run on -------------------------

def test_backtest_blocks_new_trades_but_lets_open_ones_run(prices, monkeypatch):
    from agent.backtest import run_backtest
    from agent.config import BACKTEST

    bt = replace(BACKTEST, years=0.5)
    strat = replace(_strategy(), up_threshold=0.5, down_threshold=0.5)   # trade on any lean, as signal_test does offline
    days = prices["SPY"].index
    switch_on = days[-60]
    original = jw.warning_flags

    def fake(close):
        ix = pd.DatetimeIndex(close.index)
        on = ix >= switch_on
        return pd.DataFrame({n: on for n in NAMES}, index=close.index)

    monkeypatch.setattr(jw, "warning_flags", fake)
    for k, v in list(vars(js).items()):
        if v is original:
            monkeypatch.setattr(js, k, fake)

    plain = run_backtest(prices, model_factory=ForecastModel, strategy=strat, bt=bt)["_trades"]
    sig = run_backtest(prices, model_factory=ForecastModel, strategy=strat, bt=bt, overlay=_cls()("slide"))["_trades"]
    pe = pd.to_datetime(plain["entry_date"])
    se = pd.to_datetime(sig["entry_date"]) if len(sig) else pd.Series(dtype="datetime64[ns]")
    assert (pe > switch_on).sum() > 0, "the plain run must open trades after the switch, or this test proves nothing"
    assert (pe <= switch_on).sum() > 0
    # no new trade once the evening's warning is on (the last allowed entry is the morning of switch_on)
    assert (se <= switch_on).all()
    # the trades opened before the warning are the same, and none was closed by the switch
    def key(df, e):
        if not len(df):
            return set()
        return {(str(pd.Timestamp(a).date()), s, k) for a, s, k in zip(e, df["symbol"], df["kind"])}

    assert key(sig, se) == key(plain[pe <= switch_on], pe[pe <= switch_on])
    assert not len(sig) or "overlay exit" not in set(sig["reason"])


# ---- main() with a stand-in for the with-and-without test (fast, fixed numbers) -----------------------------

PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
ROWS_BY_OUTCOME = {
    # 5 wins, higher average, every run real, 25 trades changed -> keep
    "keep": ([0.151, 0.162, 0.173, 0.184, 0.195], 0.95, [3, 4, 5, 6, 7]),
    # 3 wins, higher average, but one run under 90% real -> needs more data
    "needs more data": ([0.121, 0.132, 0.143, 0.094, 0.085], 0.80, [2, 2, 2, 2, 2]),
    # no wins -> drop
    "drop": ([0.071, 0.072, 0.073, 0.074, 0.075], 0.95, [1, 1, 1, 1, 1]),
}
ALL_DROP = {   # every warning dropped; "not quiet" lost least (won once, highest average)
    "fast_moves": [0.061, 0.062, 0.063, 0.064, 0.065],
    "slide": [0.081, 0.082, 0.083, 0.084, 0.085],
    "not_quiet": [0.091, 0.092, 0.093, 0.094, 0.110],
}


def _rows(sig, share=0.95, changed=(1, 1, 1, 1, 1)):
    return [{"start": s, "plain_return": PLAIN[i], "signal_return": sig[i], "spy_return": 0.05,
             "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 33,
             "plain_real_share": 0.95, "signal_real_share": share, "trades_changed": changed[i]}
            for i, s in enumerate(START_DATES)]


def _scenario(outcome_by_warning: dict) -> dict:
    out = {}
    for w, o in outcome_by_warning.items():
        sig, share, changed = ROWS_BY_OUTCOME[o]
        out[w] = {"verdict": o, "rows": _rows(sig, share, changed)}
    return out


def _all_drop() -> dict:
    return {w: {"verdict": "drop", "rows": _rows(sig)} for w, sig in ALL_DROP.items()}


SCENARIOS = {
    "slide_best": (_scenario({"fast_moves": "needs more data", "slide": "keep", "not_quiet": "drop"}), "slide"),
    "fast_best": (_scenario({"fast_moves": "keep", "slide": "drop", "not_quiet": "needs more data"}), "fast_moves"),
    "all_drop": (_all_drop(), "not_quiet"),
}


def test_made_up_results_match_the_signal_test_rules():
    """Guard for the stand-in numbers below: they give the verdicts signal_test.decide would."""
    for name, (scn, _) in SCENARIOS.items():
        for w, r in scn.items():
            assert st.decide(r["rows"])["verdict"] == r["verdict"], (name, w)


@pytest.fixture()
def stage(tmp_path, monkeypatch):
    """Point every path at a temporary folder and replace signal_test.compare with a fixed stand-in."""
    assert hasattr(js, "OUT_DIR"), "research/jumpy_switch.py must name its results folder OUT_DIR"
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(js, "OUT_DIR", out)
    monkeypatch.setattr(st, "OUT_DIR", out)
    calls = []
    current = {}

    def fake(make_overlay, name, *a, **kw):
        source = kw.get("source", a[0] if a else "auto")
        years = kw.get("years", a[1] if len(a) > 1 else None)
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        o1, o2 = make_overlay(), make_overlay()
        calls.append({"overlay": o1, "overlay2": o2, "name": name, "source": source, "years": years, "out": dest})
        r = current["scn"][o1.warning]
        res = {"name": name, "verdict": r["verdict"], "reason": f"Made-up reason ({r['verdict']}).", "rows": r["rows"]}
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text(f"# Signal test: {name}\n\nA generic report.\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(js, "compare"):
        monkeypatch.setattr(js, "compare", fake)

    def run(scenario="slide_best", argv=("--source", "synthetic", "--years", "0.5")):
        current["scn"] = SCENARIOS[scenario][0]
        calls.clear()
        code = js.main(list(argv))
        assert code in (0, None)
        return (out / "jumpy_switch.md").read_text()

    return run, calls, out


def _paragraphs(md):
    """Blank-line separated blocks of text, with heading lines left out."""
    out = []
    for block in re.split(r"\n\s*\n", md.strip()):
        text = "\n".join(ln for ln in block.splitlines() if not re.match(r"^#{1,6}\s", ln)).strip()
        if text:
            out.append(text)
    return out


def _first_paragraph(md):
    return _paragraphs(md)[0]


def _sentences(text):
    return len(re.findall(r"[.!?](?:\s|$)", text.strip()))


def _outcome_after_verdict(line):
    low = line.lower()
    if "verdict" not in low:
        return None
    after = low[low.index("verdict"):]
    hits = [(m.start(), o) for o in OUTCOMES for m in [re.search(rf"\b{o}\b", after)] if m]
    return min(hits)[1] if hits else None


def _pct(x):
    return f"{x * 100:.1f}"


def _row_line(lines, start, value):
    v = re.escape(_pct(value))
    for k, ln in enumerate(lines):
        if re.match(rf"\|\s*{re.escape(str(start))}\b", ln) and re.search(rf"(?<![\d.]){v}(?![\d])", ln):
            return k
    return None


def _headings(lines):
    out = []
    for k, ln in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            out.append((k, len(m.group(1)), m.group(2)))
    return out


def _rule_units(md):
    """Text of every section (with its subsections) whose heading, or a heading above it, names the switch rules.
    Each unit starts with the headings above it, so "## fast moves / ### Switch rule" counts as a fast-moves unit."""
    lines = md.splitlines()
    hs = _headings(lines)
    units = []
    for n, (k, lvl, text) in enumerate(hs):
        chain, need = [text], lvl
        for k2, lvl2, text2 in reversed(hs[:n]):
            if lvl2 < need:
                chain.insert(0, text2)
                need = lvl2
        if not any(re.search(r"switch(ing)? rules?", c, re.I) for c in chain):
            continue
        end = next((k2 for k2, lvl2, _ in hs[n + 1:] if lvl2 <= lvl), len(lines))
        units.append(" ".join(chain) + "\n" + "\n".join(lines[k:end]))
    return units


def _num(n):
    return rf"(?<![\d.]){n}(?!\d)"


def _pctre(x):
    p = f"{x * 100:.0f}"
    return rf"(?<![\d.]){p}\s?(%|per ?cent)"


THRESHOLDS = {
    "fast_moves": [_num(jw.VOL_DAYS), _pctre(qb.JUMPY_VOL)],
    "slide": [_num(jw.SLIDE_DAYS), _pctre(jw.SLIDE_DROP)],
    "not_quiet": [_num(QUIET["sma_days"]), _pctre(QUIET["max_vol"])],
}
TRIPS = r"\b(skip|skips|skipped|stop|stops|stopped|pause|pauses|paused|block|blocks|blocked|halt|halts|hold off|no new|not open)"
NEW = r"\bnew (trades?|positions?|bets?)\b"
BACK = r"(switch(es|ed)? back|turns? off|goes off|is off|resum|again|calm|back on|lifts)"


def _check_report(md, scn, best):
    lines = md.splitlines()
    assert "Traceback" not in md
    # 1. a two-sentence plain-English summary first (only a title may come before it): the best warning, its verdict
    first = _first_paragraph(md)
    summary_end = len(md[:md.find(first) + len(first)].splitlines())   # lines up to the summary's last one
    assert _sentences(first) == 2, first
    assert re.search(LABEL_RE[best], first, re.I), f"the summary must name the best warning ({best}): {first}"
    assert re.search(rf"\b{scn[best]['verdict']}\b", first, re.I), first
    assert "_" not in first and "`" not in first, "plain English: no code names in the summary"
    # 2. switch rules for every warning: measure, threshold, what happens when it trips, when it switches back
    units = _rule_units(md)
    assert units, "the report needs a 'switch rules' section"
    rule_heads = [k for k, _, t in _headings(lines) if re.search(r"switch(ing)? rules?", t, re.I)]
    assert min(rule_heads) >= summary_end, "the summary comes before the switch rules"
    for w in NAMES:
        ok = [u for u in units
              if re.search(LABEL_RE[w], u, re.I) and re.search(r"S&P|SPY", u)
              and all(re.search(t, u, re.I) for t in THRESHOLDS[w])
              and re.search(NEW, u, re.I) and re.search(TRIPS, u, re.I) and re.search(BACK, u, re.I)]
        assert ok, f"no switch rule for {w} giving the measure, its threshold, what happens and when it switches back"
    # 3. for each warning: its verdict, then its 5 start-date rows
    blocks = {}
    for w in NAMES:
        ks = []
        for r in scn[w]["rows"]:
            k = _row_line(lines, r["start"], r["signal_return"])
            assert k is not None, f"{w}: no row for {r['start']} with {_pct(r['signal_return'])}%"
            assert re.search(rf"(?<![\d.]){re.escape(_pct(r['plain_return']))}(?!\d)", lines[k]), lines[k]
            ks.append(k)
        blocks[w] = (min(ks), max(ks))
    order = sorted(NAMES, key=lambda w: blocks[w][0])
    prev_end = summary_end      # the summary itself never counts as a warning's verdict
    for w in order:
        a, b = blocks[w]
        assert a > prev_end, f"the rows of {w} are mixed up with another warning's rows"
        window = lines[prev_end:a]
        assert re.search(LABEL_RE[w], "\n".join(window), re.I), f"{w}: its rows need its name above them"
        said = [o for o in (_outcome_after_verdict(ln) for ln in window) if o]
        assert said, f"{w}: no verdict before its 5 start-date rows"
        assert said[-1] == scn[w]["verdict"], f"{w}: verdict {said[-1]!r}, expected {scn[w]['verdict']!r}"
        prev_end = b


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_report_summary_rules_verdicts_and_rows(stage, scenario):
    run, calls, out = stage
    md = run(scenario)
    scn, best = SCENARIOS[scenario]
    _check_report(md, scn, best)


def test_runs_the_with_and_without_test_once_per_warning(stage):
    run, calls, out = stage
    run("slide_best")
    assert len(calls) == 3
    assert {c["overlay"].warning for c in calls} == set(NAMES)
    for c in calls:
        assert isinstance(c["overlay"], _cls())
        assert c["overlay"] is not c["overlay2"], "each run needs a fresh overlay"
        assert c["overlay2"].warning == c["overlay"].warning
        assert c["source"] == "synthetic"
        assert c["years"] is not None and float(c["years"]) == pytest.approx(0.5)
    assert len({(c["name"], str(c["out"])) for c in calls}) == 3, "each warning needs its own result files"


def test_source_defaults_to_auto(stage):
    run, calls, out = stage
    run("slide_best", argv=())
    assert len(calls) == 3
    assert all(c["source"] == "auto" for c in calls)


def test_combined_report_replaces_any_generic_one(stage):
    run, calls, out = stage
    md = run("fast_best")
    assert "A generic report." not in md
    _check_report(md, SCENARIOS["fast_best"][0], "fast_moves")


# ---- the real with-and-without test on synthetic prices, short history ---------------------------------------

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("jumpy_switch")
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    mp.setattr(js, "OUT_DIR", out)
    mp.setattr(st, "OUT_DIR", out)
    results = []
    real = st.compare

    def spy(make_overlay, *a, **kw):
        warning = make_overlay().warning
        r = real(make_overlay, *a, **kw)
        results.append((warning, r))
        return r

    mp.setattr(st, "compare", spy)
    if hasattr(js, "compare"):
        mp.setattr(js, "compare", spy)
    try:
        code = js.main(["--source", "synthetic", "--years", "0.3"])
    finally:
        mp.undo()
    assert code in (0, None)
    return out, results


def test_synthetic_run_writes_a_verdict_for_each_warning_backed_by_five_rows(real_run):
    out, results = real_run
    assert len(results) == 3
    assert {w for w, _ in results} == set(NAMES)
    md = (out / "jumpy_switch.md").read_text()
    lines = md.splitlines()
    first = _first_paragraph(md)
    assert _sentences(first) == 2, first
    for w, res in results:
        assert res["verdict"] in OUTCOMES
        assert len(res["rows"]) == 5
        for r in res["rows"]:
            assert _row_line(lines, r["start"], r["signal_return"]) is not None, (w, r["start"])
    starts = {str(r["start"]) for _, res in results for r in res["rows"]}
    for s in starts:
        n = sum(1 for ln in lines if re.match(rf"\|\s*{re.escape(s)}\b", ln))
        assert n >= sum(1 for _, res in results for r in res["rows"] if str(r["start"]) == s), s
    rest = md[md.find(first) + len(first):].splitlines()
    said = [o for o in (_outcome_after_verdict(ln) for ln in rest) if o]
    for o in OUTCOMES:
        assert said.count(o) >= sum(1 for _, res in results if res["verdict"] == o), (o, said)
    assert _rule_units(md), "the report needs a 'switch rules' section"
    for w in NAMES:
        assert re.search(LABEL_RE[w], md, re.I), w
