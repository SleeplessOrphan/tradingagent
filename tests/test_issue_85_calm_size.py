"""Task 85: bigger bets on the champion only while no jumpy-market warning is on.

Expected module: research/calm_size.py (run as `python -m research.calm_size`) with
  OUT_DIR   Path of the results folder (research/results); main() writes OUT_DIR / "calm_size.md".
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Its constructor takes
            (warning, size): warning is one of research.jumpy_warning.WARNINGS, size the bet size on calm days as a
            fraction of the account (0.03 = 3%). It keeps them as `.warning` and `.size`. An unknown warning
            raises ValueError/KeyError. A size above the contest's 5% (agent.config.RISK.max_risk_per_trade_pct)
            either raises ValueError or is capped: no strategy it hands out ever has risk_per_trade_pct above 5%.
            setup(strategy, data) gets the champion's strategy and the backtest's long table (columns "date",
            "symbol", "close"); the warning is worked out by research.jumpy_warning.warning_flags from the SPY
            closes up to the evening of fc.date (latest earlier SPY close if none that day; no SPY close: not on).
            only_extra is True; adjust() returns fc unchanged; extra(i, day, forecasts) returns a list of
            (forecast, strategy) pairs: every forecast it was given, unchanged, in the same order, each with
            dataclasses.replace(base, risk_per_trade_pct=...) where only that field differs from the champion's
            strategy: the champion's own size on warning days, `size` on calm days.
  main(argv=None)  --source (default "auto"), --years. Calls research.signal_test.compare (looked up as
            signal_test.compare at call time) once per variant (3% slide, 4% slide, 3% fast_moves), with a
            zero-argument callable that builds a fresh overlay and a different name/out per variant; then writes one
            combined OUT_DIR/calm_size.md: a two-sentence plain-English summary first (best variant and its verdict),
            then per variant the rule (what is measured, threshold, calm and warned bet sizes), the verdict and the
            5 start-date rows including the worst dip with and without.
No saved samples: every price here is made up inside the tests (tests/fixtures/issue_85/ is not used).
"""
from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent import quarter_blocks as qb
from agent.config import RISK
from agent.model import Forecast, ForecastModel
from agent.overlays import Overlay
from agent.strategy import for_model
from research import calm_size as cs
from research import jumpy_warning as jw
from research import signal_test as st
from research.multi_start import START_DATES

OUTCOMES = ("keep", "drop", "needs more data")
VARIANTS = [("slide", 0.03), ("slide", 0.04), ("fast_moves", 0.03)]
LABEL_RE = {"fast_moves": r"fast[ _-]?moves?", "slide": r"\bslide\b"}
CAP = 0.05


def _cls():
    found = [c for c in vars(cs).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == cs.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/calm_size.py, found {found}"
    return found[0]


def _champ():
    return replace(for_model(ForecastModel), risk_per_trade_pct=0.02)


def _calm_crash_calm(n_before=100, n_after=130, start="2024-01-02"):
    idx = pd.bdate_range(start, periods=n_before + 3 + n_after)
    r = np.where(np.arange(len(idx)) % 2 == 0, 0.0015, 0.0005)
    r[n_before:n_before + 3] = [-0.08, -0.05, -0.05]
    close = pd.Series(100 * np.exp(np.log1p(r).cumsum()), index=idx)
    return close, idx[n_before]


def _frame(spy, shuffle=False, dup=False):
    r = np.where(np.arange(len(spy)) % 2 == 0, 0.06, -0.07)
    o = pd.Series(100 * np.exp(np.log1p(r).cumsum()), index=spy.index)
    d = pd.concat([pd.DataFrame({"date": spy.index, "symbol": "SPY", "close": spy.values, "open": spy.values}),
                   pd.DataFrame({"date": o.index, "symbol": "AAPL", "close": o.values, "open": o.values})],
                  ignore_index=True)
    if dup:
        d = pd.concat([d, d[d["symbol"] == "SPY"].iloc[::7]], ignore_index=True)
    d = d.sort_values(["date", "symbol"]).reset_index(drop=True)
    if shuffle:
        d = d.sample(frac=1.0, random_state=3).reset_index(drop=True)
    return d


def _built(warning, size, spy, strat=None, **kw):
    o = _cls()(warning, size)
    o.setup(strat or _champ(), _frame(spy, **kw))
    return o


def _expected(spy, w, d):
    s = spy.loc[:pd.Timestamp(d)]
    return False if s.empty else bool(jw.warning_flags(s)[w].iloc[-1])


def _fcs(d, n=3):
    d = pd.Timestamp(d)
    pairs = list(zip(["AAPL", "QQQ", "MSFT", "SPY"], [0.8, 0.2, 0.65, 0.35]))[:n]
    return [Forecast(s, d, p) for s, p in pairs]


def _sizes(o, d, fcs=None):
    out = o.extra(0, pd.Timestamp(d) + pd.offsets.BDay(1), fcs or _fcs(d))
    return [sp.risk_per_trade_pct for _, sp in out]


def _near(x, n):
    return [pytest.approx(x)] * n


# ---- the overlay -----------------------------------------------------------------------------------------

def test_shape():
    spy, _ = _calm_crash_calm()
    for w, size in VARIANTS:
        o = _built(w, size, spy)
        assert o.warning == w and o.size == pytest.approx(size)
        assert o.only_extra is True
        fc = Forecast("AAPL", spy.index[90], 0.8)
        assert o.adjust(0, spy.index[91], fc) == fc


def test_unknown_warning_rejected():
    with pytest.raises((ValueError, KeyError)):
        _cls()("panic", 0.03)


def test_champion_size_on_warning_days_bigger_on_calm_days():
    spy, crash = _calm_crash_calm()
    for w, size in VARIANTS:
        o = _built(w, size, spy)
        for d in (crash, spy.index[105]):
            assert _expected(spy, w, d)
            assert _sizes(o, d) == _near(0.02, 3), (w, d)
        for d in (spy.index[90], spy.index[-1]):
            assert not _expected(spy, w, d)
            assert _sizes(o, d) == _near(size, 3), (w, d)


def test_every_day_follows_the_imported_warning():
    spy, _ = _calm_crash_calm()
    for w, size in VARIANTS:
        o = _built(w, size, spy)
        flags = jw.warning_flags(spy)[w]
        assert flags.any() and not flags.all()
        for d in spy.index[:-1]:
            want = 0.02 if flags.loc[d] else size
            assert _sizes(o, d, _fcs(d, 1)) == _near(want, 1), (w, d)


def test_forecasts_handed_back_unchanged_and_strategy_only_differs_in_size():
    spy, crash = _calm_crash_calm()
    base = _champ()
    for w, size in VARIANTS:
        o = _built(w, size, spy, base)
        for d in (crash, spy.index[90]):
            fcs = _fcs(d, 4)
            out = o.extra(0, d + pd.offsets.BDay(1), fcs)
            assert len(out) == len(fcs)
            for fc, (f2, sp) in zip(fcs, out):
                assert f2 == fc
                assert replace(sp, risk_per_trade_pct=base.risk_per_trade_pct) == base
            assert out[0][1] is not base, "a copy, not the champion's own object"
        assert list(o.extra(0, crash, [])) == []
    assert base.risk_per_trade_pct == 0.02, "the champion's strategy must not be changed"


def test_uses_champions_own_size_whatever_it_is():
    spy, crash = _calm_crash_calm()
    for own in (0.01, 0.025):
        o = _built("slide", 0.04, spy, replace(_champ(), risk_per_trade_pct=own))
        assert _sizes(o, crash) == _near(own, 3)
        assert _sizes(o, spy.index[90]) == _near(0.04, 3)


def test_never_more_than_five_percent():
    spy, crash = _calm_crash_calm()
    assert CAP == pytest.approx(RISK.max_risk_per_trade_pct)
    for w, size in VARIANTS:
        for d in (crash, spy.index[90]):
            assert max(_sizes(_built(w, size, spy), d)) <= CAP + 1e-12
    for big in (0.05, 0.08, 0.5):
        try:
            o = _built("slide", big, spy)
        except ValueError:
            continue
        for d in spy.index[60:140]:
            assert max(_sizes(o, d, _fcs(d, 1))) <= CAP + 1e-12, (big, d)


def test_no_peeking_at_later_closes():
    spy, crash = _calm_crash_calm()
    k = spy.index.get_loc(crash)
    short = spy.iloc[:k]
    for w, size in VARIANTS:
        a, b = _built(w, size, short), _built(w, size, spy)
        for d in short.index:
            assert _sizes(a, d) == _sizes(b, d), (w, d)
        assert _sizes(b, short.index[-1]) == _near(size, 3)
        assert _sizes(b, crash) == _near(0.02, 3)


def test_reads_spy_only_and_ignores_row_order_and_duplicates():
    spy, crash = _calm_crash_calm()
    for w, size in VARIANTS:
        a, b = _built(w, size, spy), _built(w, size, spy, shuffle=True, dup=True)
        for d in spy.index[50:-1]:
            want = 0.02 if _expected(spy, w, d) else size
            assert _sizes(a, d) == _sizes(b, d) == _near(want, 3), (w, d)


def test_missing_spy_day_uses_last_known_close_and_no_spy_means_calm():
    spy, crash = _calm_crash_calm()
    gone = crash + pd.offsets.BDay(3)
    thin = spy.drop([gone])
    data = _frame(spy)
    data = data[~((data["symbol"] == "SPY") & (data["date"] == gone))].reset_index(drop=True)
    for w, size in VARIANTS:
        o = _cls()(w, size)
        o.setup(_champ(), data)
        assert _expected(thin, w, gone) and _sizes(o, gone) == _near(0.02, 3)
        early = spy.index[0] - pd.Timedelta(days=10)
        assert _sizes(o, early) == _near(size, 3)
        nospy = _cls()(w, size)
        nospy.setup(_champ(), data[data["symbol"] != "SPY"].reset_index(drop=True))
        assert _sizes(nospy, crash) == _near(size, 3)


def test_uses_the_warning_formulas_from_jumpy_warning(monkeypatch):
    original = jw.warning_flags

    def fake(close):
        ix = pd.DatetimeIndex(close.index)
        return pd.DataFrame({"fast_moves": ix.day_of_week == 0, "slide": ix.day_of_week == 2,
                             "not_quiet": ix.day_of_week == 4}, index=close.index)

    monkeypatch.setattr(jw, "warning_flags", fake)
    for k, v in list(vars(cs).items()):
        if v is original:
            monkeypatch.setattr(cs, k, fake)
    spy, _ = _calm_crash_calm()
    day = {"fast_moves": 0, "slide": 2}
    for w, size in VARIANTS:
        o = _built(w, size, spy)
        for d in spy.index[60:95]:
            want = 0.02 if d.day_of_week == day[w] else size
            assert _sizes(o, d, _fcs(d, 1)) == _near(want, 1), (w, d)


def test_backtest_runs_through_the_risk_gate(prices, monkeypatch):
    from agent.backtest import run_backtest
    from agent.config import BACKTEST
    bt = replace(BACKTEST, years=0.5)
    strat = replace(_champ(), up_threshold=0.5, down_threshold=0.5)

    def off(close):
        return pd.DataFrame({n: np.zeros(len(close), bool) for n in jw.WARNINGS}, index=close.index)

    original = jw.warning_flags
    monkeypatch.setattr(jw, "warning_flags", off)
    for k, v in list(vars(cs).items()):
        if v is original:
            monkeypatch.setattr(cs, k, off)
    res = run_backtest(prices, model_factory=ForecastModel, strategy=strat, bt=bt, overlay=_cls()("slide", 0.05))
    assert len(res["_trades"]) > 0
    assert "overlay exit" not in set(res["_trades"]["reason"])


# ---- main() with a stand-in for the with-and-without test -------------------------------------------------

PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
SIGS = {
    "keep": ([0.151, 0.162, 0.173, 0.184, 0.195], 0.95, [3, 4, 5, 6, 7]),
    "needs more data": ([0.121, 0.132, 0.143, 0.094, 0.085], 0.80, [2, 2, 2, 2, 2]),
    "drop": ([0.071, 0.072, 0.073, 0.074, 0.075], 0.95, [1, 1, 1, 1, 1]),
}


def _rows(outcome, shift):
    sig, share, changed = SIGS[outcome]
    return [{"start": s, "plain_return": PLAIN[i], "signal_return": round(sig[i] + shift, 4), "spy_return": 0.05,
             "plain_dip": round(-0.052 - shift, 4), "signal_dip": round(-0.047 - shift, 4),
             "plain_trades": 40, "signal_trades": 33,
             "plain_real_share": 0.95, "signal_real_share": share, "trades_changed": changed[i]}
            for i, s in enumerate(START_DATES)]


def _scn(outcomes):
    return {v: {"verdict": o, "rows": _rows(o, 0.0001 * k * 3)} for k, (v, o) in enumerate(zip(VARIANTS, outcomes))}


SCENARIOS = {
    "slide3_best": (_scn(["keep", "needs more data", "drop"]), ("slide", 0.03)),
    "slide4_best": (_scn(["drop", "keep", "needs more data"]), ("slide", 0.04)),
    "fast3_best": (_scn(["needs more data", "drop", "keep"]), ("fast_moves", 0.03)),
}


def test_standins_match_signal_test_rules():
    for scn, _ in SCENARIOS.values():
        for r in scn.values():
            assert st.decide(r["rows"])["verdict"] == r["verdict"]


@pytest.fixture()
def stage(tmp_path, monkeypatch):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(cs, "OUT_DIR", out)
    monkeypatch.setattr(st, "OUT_DIR", out)
    calls, cur = [], {}

    def fake(make_overlay, name, *a, **kw):
        source = kw.get("source", a[0] if a else "auto")
        years = kw.get("years", a[1] if len(a) > 1 else None)
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        o1, o2 = make_overlay(), make_overlay()
        calls.append({"o": o1, "o2": o2, "name": name, "source": source, "years": years, "out": dest})
        r = cur["scn"][(o1.warning, round(o1.size, 4))]
        res = {"name": name, "verdict": r["verdict"], "reason": f"Made-up reason ({r['verdict']}).", "rows": r["rows"]}
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text("# Signal test\n\nA generic report.\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(cs, "compare"):
        monkeypatch.setattr(cs, "compare", fake)

    def run(scenario="slide3_best", argv=("--source", "synthetic", "--years", "0.5")):
        cur["scn"] = SCENARIOS[scenario][0]
        calls.clear()
        assert cs.main(list(argv)) in (0, None)
        return (out / "calm_size.md").read_text()

    return run, calls, out


def _first_paragraph(md):
    for block in re.split(r"\n\s*\n", md.strip()):
        text = "\n".join(ln for ln in block.splitlines() if not re.match(r"^#{1,6}\s", ln)).strip()
        if text:
            return text


def _sentences(t):
    return len(re.findall(r"[.!?](?:\s|$)", t.strip()))


def _p(x):
    return f"{x * 100:.1f}"


def _pct(n):
    return rf"(?<![\d.]){n * 100:.0f}\s?(%|per ?cent)"


def _has(v, text):
    w, size = v
    return bool(re.search(LABEL_RE[w], text, re.I) and re.search(_pct(size), text, re.I))


def _verdict_in(line):
    low = line.lower()
    if "verdict" not in low:
        return None
    after = low[low.index("verdict"):]
    hits = [(m.start(), o) for o in OUTCOMES for m in [re.search(rf"\b{o}\b", after)] if m]
    return min(hits)[1] if hits else None


def _row_line(lines, start, value):
    v = re.escape(_p(value))
    for k, ln in enumerate(lines):
        if re.match(rf"\|\s*{re.escape(str(start))}\b", ln) and re.search(rf"(?<![\d.]){v}(?!\d)", ln):
            return k
    return None


def _check(md, scn, best):
    lines = md.splitlines()
    assert "Traceback" not in md
    first = _first_paragraph(md)
    assert _sentences(first) == 2, first
    assert _has(best, first), f"the summary must name the best variant {best}: {first}"
    assert re.search(rf"\b{scn[best]['verdict']}\b", first, re.I), first
    assert "_" not in first and "`" not in first
    summary_end = len(md[:md.find(first) + len(first)].splitlines())
    thresholds = {"fast_moves": [rf"(?<![\d.]){jw.VOL_DAYS}(?!\d)", _pct(qb.JUMPY_VOL)],
                  "slide": [rf"(?<![\d.]){jw.SLIDE_DAYS}(?!\d)", _pct(jw.SLIDE_DROP)]}
    rest = "\n".join(lines[summary_end:])
    chunks = re.split(r"\n(?=#{1,6}\s)", rest)
    for v in VARIANTS:
        ok = [c for c in chunks if _has(v, c) and re.search(r"S&P|SPY", c)
              and all(re.search(t, c, re.I) for t in thresholds[v[0]])
              and re.search(r"champion'?s? own|own (bet )?size|usual", c, re.I)
              and re.search(r"\bcalm|no warning|warning is off", c, re.I)
              and re.search(r"\bwarn", c, re.I)]
        assert ok, f"no plain-English rule for {v}"
    blocks = {}
    for v in VARIANTS:
        ks = []
        for r in scn[v]["rows"]:
            k = _row_line(lines, r["start"], r["signal_return"])
            assert k is not None, f"{v}: no row for {r['start']}"
            for key in ("plain_return", "plain_dip", "signal_dip"):
                assert re.search(re.escape(_p(r[key]).lstrip("-")), lines[k]), (v, key, lines[k])
            ks.append(k)
        blocks[v] = (min(ks), max(ks))
    prev = summary_end
    for v in sorted(VARIANTS, key=lambda x: blocks[x][0]):
        a, b = blocks[v]
        assert a > prev, "rows of different variants are mixed up"
        window = lines[prev:a]
        assert _has(v, "\n".join(window)), f"{v}: its name and size must be above its rows"
        said = [o for o in (_verdict_in(ln) for ln in window) if o]
        assert said and said[-1] == scn[v]["verdict"], (v, said)
        prev = b


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_report(stage, scenario):
    run, calls, out = stage
    md = run(scenario)
    scn, best = SCENARIOS[scenario]
    _check(md, scn, best)
    assert "A generic report." not in md


def test_runs_three_variants_with_fresh_overlays(stage):
    run, calls, out = stage
    run()
    assert len(calls) == 3
    assert {(c["o"].warning, round(c["o"].size, 4)) for c in calls} == set(VARIANTS)
    for c in calls:
        assert isinstance(c["o"], _cls()) and c["o"] is not c["o2"]
        assert (c["o2"].warning, c["o2"].size) == (c["o"].warning, c["o"].size)
        assert c["o"].size <= CAP
        assert c["source"] == "synthetic" and float(c["years"]) == pytest.approx(0.5)
    assert len({(c["name"], str(c["out"])) for c in calls}) == 3


def test_defaults(stage):
    run, calls, out = stage
    run(argv=())
    assert len(calls) == 3
    assert all(c["source"] == "auto" and c["years"] is None for c in calls)
