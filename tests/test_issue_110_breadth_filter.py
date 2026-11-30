"""Task 110: skip the champion's riskiest trades when few big stocks are rising (breadth filter).

Expected module: research/breadth_filter.py (run as `python -m research.breadth_filter`) with
  OUT_DIR   Path of the results folder; main() writes OUT_DIR / "breadth_filter.md". Tests point it (and
            research.signal_test.OUT_DIR) at a temporary folder.
  exactly one agent.overlays.Overlay subclass defined in the module (any name). The tests never construct it
            themselves: they get the three configured overlays from the zero-argument callables that main()
            hands to research.signal_test.compare (looked up as signal_test.compare at call time), once per
            variant, in this order: (1) skip new calls when breadth < 40%, (2) skip new puts when breadth > 70%,
            (3) both. Each call gets a different name and out path. The variant is recognised by behaviour.
  Overlay behaviour: setup(strategy, data) where data is the backtest frame with columns date, symbol and
            mk_breadth (a share between 0 and 1, same for all symbols on a date; rows may be duplicated).
            adjust(i, day, fc): fc.date is the evening whose close the forecast was made on, `day` is the
              morning the new trade would open. The breadth used is the value for fc.date ONLY (known at that
              evening's close), never `day`'s or a later one's. A call is a forecast with p_up > 0.5, a put has
              p_up < 0.5. Variant 1 skips (returns None) a call when breadth < 0.40 (0.40 exactly lets it
              through); variant 2 skips a put when breadth > 0.70 (0.70 exactly lets it through). Anything else
              is returned unchanged. A missing or NaN breadth lets the trade through.
            only_extra is False; extra() adds nothing; trades already open are never closed early.
  main(argv=None): --source (default auto), --years. Calls signal_test.compare 3 times (source and years
            passed as keywords), then writes OUT_DIR/breadth_filter.md: first paragraph (after a title) is a
            two-sentence plain-English summary naming the best variant (highest average signal return) and its
            verdict; a sentence explaining breadth (50-day average); then one heading section per variant that
            holds the rule (breadth, 50-day, the threshold as a percentage, skip), a line with "verdict" and the
            outcome (keep / drop / needs more data), and the 5 start-date rows (lines starting "| <start>").
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent.model import Forecast, ForecastModel
from agent.overlays import Overlay
from agent.strategy import for_model
from research import breadth_filter as bf     # expected module: research/breadth_filter.py
from research import signal_test as st

OUTCOMES = ("keep", "drop", "needs more data")
CALL, PUT = 0.8, 0.2
STARTS = ["2024-01-02", "2024-01-09", "2024-01-16", "2024-01-23", "2024-01-30"]


# ---- helpers -------------------------------------------------------------------------------------------------

def _cls():
    found = [c for c in vars(bf).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == bf.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/breadth_filter.py, found {found}"
    return found[0]


def _data(breadth: dict, symbols=("SPY", "AAPL"), dup=False):
    rows = [{"date": pd.Timestamp(d), "symbol": s, "close": 100.0, "mk_breadth": b}
            for d, b in breadth.items() for s in symbols]
    df = pd.DataFrame(rows, columns=["date", "symbol", "close", "mk_breadth"])
    if dup:
        df = pd.concat([df, df.iloc[::2]], ignore_index=True)
    return df


def _setup(o, breadth, **kw):
    o.setup(for_model(ForecastModel), _data(breadth, **kw))
    return o


def _ask(o, fc_date, day, p_up, symbol="AAPL"):
    fc = Forecast(symbol, pd.Timestamp(fc_date), p_up)
    return fc, o.adjust(5, pd.Timestamp(day), fc)


def _skipped(o, fc_date, day, p_up, **kw):
    return _ask(o, fc_date, day, p_up, **kw)[1] is None


def _passed(o, fc_date, day, p_up, **kw):
    fc, out = _ask(o, fc_date, day, p_up, **kw)
    return out is not None and out.symbol == fc.symbol and out.p_up == fc.p_up and pd.Timestamp(out.date) == fc.date


def _row(start, plain, sig):
    return {"start": start, "plain_return": plain, "signal_return": sig, "spy_return": 0.02, "plain_dip": -0.05,
            "signal_dip": -0.04, "plain_trades": 20, "signal_trades": 15, "plain_real_share": 0.95,
            "signal_real_share": 0.95, "trades_changed": 5}


def _collect(monkeypatch, tmp_path):
    """Run main() with a fake compare and return (overlay, second overlay, name, args, kwargs) per call."""
    out = tmp_path / "results"
    out.mkdir(exist_ok=True)
    monkeypatch.setattr(bf, "OUT_DIR", out)
    monkeypatch.setattr(st, "OUT_DIR", out)
    made = []

    def fake(make_overlay, name, *a, **kw):
        made.append((make_overlay(), make_overlay(), name, a, kw))
        return {"name": name, "verdict": "drop", "reason": "Made up.", "rows": [_row(s, 0.01, 0.0) for s in STARTS]}

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(bf, "compare"):
        monkeypatch.setattr(bf, "compare", fake)
    assert bf.main(["--source", "synthetic", "--years", "0.5"]) in (0, None)
    return made


def _probe(o):
    """(skips a call at low breadth, a put at low, a call at high, a put at high)."""
    _setup(o, {"2024-03-04": 0.2, "2024-03-05": 0.85, "2024-03-06": 0.55})
    return (_skipped(o, "2024-03-04", "2024-03-05", CALL), _skipped(o, "2024-03-04", "2024-03-05", PUT),
            _skipped(o, "2024-03-05", "2024-03-06", CALL), _skipped(o, "2024-03-05", "2024-03-06", PUT))


VARIANT_PROBES = {(True, False, False, False): 0, (False, False, False, True): 1, (True, False, False, True): 2}


@pytest.fixture()
def variants(monkeypatch, tmp_path):
    made = _collect(monkeypatch, tmp_path)
    assert len(made) == 3
    return [m[0] for m in made]


# ---- the overlay ---------------------------------------------------------------------------------------------

def test_main_builds_three_distinct_variants_in_order(monkeypatch, tmp_path):
    made = _collect(monkeypatch, tmp_path)
    assert len(made) == 3
    for o1, o2, name, a, kw in made:
        assert isinstance(o1, _cls()) and o1 is not o2
        assert kw.get("source", a[0] if a else None) == "synthetic"
        assert float(kw.get("years", a[1] if len(a) > 1 else None)) == pytest.approx(0.5)
    assert len({m[2] for m in made}) == 3
    assert len({str(m[4].get("out", m[3][2] if len(m[3]) > 2 else m[2])) for m in made}) == 3
    assert [VARIANT_PROBES.get(_probe(m[0])) for m in made] == [0, 1, 2]
    assert [_probe(m[1]) for m in made] == [_probe(m[0]) for m in made]


def test_variant_1_skips_call_below_40_and_lets_put_through(variants):
    o = _setup(variants[0], {"2024-03-04": 0.39, "2024-03-05": 0.39})
    assert _skipped(o, "2024-03-04", "2024-03-05", CALL)
    assert _passed(o, "2024-03-04", "2024-03-05", PUT)


def test_variant_1_lets_call_through_at_40_or_more(variants):
    o = _setup(variants[0], {"2024-03-04": 0.40, "2024-03-05": 0.41, "2024-03-06": 0.9})
    assert _passed(o, "2024-03-04", "2024-03-05", CALL), "exactly 40% is not below 40%"
    assert _passed(o, "2024-03-05", "2024-03-06", CALL)
    assert _passed(o, "2024-03-06", "2024-03-07", CALL)
    o = _setup(variants[0], {"2024-03-04": 0.0})
    assert _skipped(o, "2024-03-04", "2024-03-05", CALL), "zero breadth is below 40%"
    o = _setup(variants[0], {"2024-03-04": 0.3999})
    assert _skipped(o, "2024-03-04", "2024-03-05", CALL)


def test_variant_1_never_touches_puts(variants):
    for b in (0.0, 0.39, 0.4, 0.7, 0.71, 1.0):
        o = _setup(variants[0], {"2024-03-04": b})
        assert _passed(o, "2024-03-04", "2024-03-05", PUT), b


def test_variant_2_skips_put_above_70_only(variants):
    o = _setup(variants[1], {"2024-03-04": 0.71, "2024-03-05": 0.70, "2024-03-06": 0.99, "2024-03-07": 1.0,
                             "2024-03-08": 0.2})
    assert _skipped(o, "2024-03-04", "2024-03-05", PUT)
    assert _passed(o, "2024-03-05", "2024-03-06", PUT), "exactly 70% is not above 70%"
    assert _skipped(o, "2024-03-06", "2024-03-07", PUT)
    assert _skipped(o, "2024-03-07", "2024-03-08", PUT)
    assert _passed(o, "2024-03-08", "2024-03-11", PUT)
    for b in (0.0, 0.2, 0.39, 0.5, 0.71, 1.0):   # calls are never touched
        o = _setup(variants[1], {"2024-03-04": b})
        assert _passed(o, "2024-03-04", "2024-03-05", CALL), b


def test_variant_3_does_both(variants):
    o = variants[2]
    _setup(o, {"2024-03-04": 0.3, "2024-03-05": 0.5, "2024-03-06": 0.4, "2024-03-07": 0.7, "2024-03-08": 0.8})
    assert _skipped(o, "2024-03-04", "2024-03-05", CALL) and _passed(o, "2024-03-04", "2024-03-05", PUT)
    assert _passed(o, "2024-03-05", "2024-03-06", CALL) and _passed(o, "2024-03-05", "2024-03-06", PUT)
    assert _passed(o, "2024-03-06", "2024-03-07", CALL) and _passed(o, "2024-03-06", "2024-03-07", PUT)
    assert _passed(o, "2024-03-07", "2024-03-08", CALL) and _passed(o, "2024-03-07", "2024-03-08", PUT)
    assert _passed(o, "2024-03-08", "2024-03-11", CALL) and _skipped(o, "2024-03-08", "2024-03-11", PUT)


def test_decision_uses_that_days_breadth_only_never_a_later_day(variants):
    for k in (0, 1, 2):
        o = _setup(variants[k], {"2024-03-04": 0.55, "2024-03-05": 0.05, "2024-03-06": 0.05, "2024-03-07": 0.95})
        assert _passed(o, "2024-03-04", "2024-03-05", CALL), (k, "a later low breadth must not skip a call")
        o = _setup(variants[k], {"2024-03-04": 0.55, "2024-03-05": 0.95, "2024-03-06": 0.95})
        assert _passed(o, "2024-03-04", "2024-03-05", PUT), (k, "a later high breadth must not skip a put")
    o = _setup(variants[0], {"2024-03-04": 0.1, "2024-03-05": 0.9, "2024-03-06": 0.9})
    assert _skipped(o, "2024-03-04", "2024-03-05", CALL), "this evening's low breadth counts"
    o = _setup(variants[1], {"2024-03-04": 0.9, "2024-03-05": 0.1, "2024-03-06": 0.1})
    assert _skipped(o, "2024-03-04", "2024-03-05", PUT)


def test_decision_does_not_depend_on_future_rows_in_the_data(variants):
    base = {"2024-03-04": 0.3, "2024-03-05": 0.9}
    for k in (0, 1, 2):
        short = _setup(variants[k], base)
        a = [_passed(short, d, "2024-03-06", p) for d in base for p in (CALL, PUT)]
        longer = _setup(variants[k], {**base, "2024-03-06": 0.1, "2024-03-07": 0.99, "2024-03-08": 0.5})
        b = [_passed(longer, d, "2024-03-06", p) for d in base for p in (CALL, PUT)]
        assert a == b


def test_each_day_looked_up_independently_in_any_order(variants):
    o = _setup(variants[2], {"2024-03-04": 0.2, "2024-03-05": 0.9, "2024-03-06": 0.5})
    for _ in range(2):
        assert _skipped(o, "2024-03-05", "2024-03-06", PUT)
        assert _skipped(o, "2024-03-04", "2024-03-05", CALL)
        assert _passed(o, "2024-03-06", "2024-03-07", CALL) and _passed(o, "2024-03-06", "2024-03-07", PUT)


def test_missing_or_nan_breadth_lets_trades_through(variants):
    for k in (0, 1, 2):
        o = _setup(variants[k], {"2024-03-04": np.nan})
        assert _passed(o, "2024-03-04", "2024-03-05", CALL) and _passed(o, "2024-03-04", "2024-03-05", PUT)
        assert _passed(o, "2024-03-20", "2024-03-21", CALL) and _passed(o, "2024-03-20", "2024-03-21", PUT)
    o = _setup(variants[2], {})
    assert _passed(o, "2024-03-04", "2024-03-05", CALL)


def test_duplicate_rows_and_other_symbols_do_not_matter(variants):
    o = _setup(variants[2], {"2024-03-04": 0.1, "2024-03-05": 0.9}, symbols=("SPY", "AAPL", "QQQ", "MSFT"), dup=True)
    for sym in ("AAPL", "QQQ", "SPY"):
        assert _skipped(o, "2024-03-04", "2024-03-05", CALL, symbol=sym)
        assert _skipped(o, "2024-03-05", "2024-03-06", PUT, symbol=sym)


def test_only_filters_new_trades(variants):
    day = pd.Timestamp("2024-03-05")
    for o in variants:
        assert isinstance(o, Overlay) and o.only_extra is False
        _setup(o, {"2024-03-04": 0.1})
        assert list(o.extra(0, day, [Forecast("AAPL", day, PUT), Forecast("AAPL", day, CALL)])) == []
        if hasattr(o, "should_exit"):
            assert not o.should_exit(object(), 0, day)


# ---- the report ----------------------------------------------------------------------------------------------

def _scenario(rets, verdicts):
    out = {}
    for k in range(3):
        rows = [_row(s, 0.0100, round(rets[k] + 0.0011 * j + 0.0003 * k, 4)) for j, s in enumerate(STARTS)]
        out[k] = {"verdict": verdicts[k], "rows": rows}
    return out


SCENARIOS = {
    "v3_best": ([0.02, 0.01, 0.05], ["drop", "needs more data", "keep"], 2),
    "v1_best": ([0.09, 0.01, 0.03], ["keep", "drop", "drop"], 0),
    "v2_best": ([0.01, 0.07, 0.03], ["needs more data", "needs more data", "drop"], 1),
}


@pytest.fixture()
def stage(tmp_path, monkeypatch):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(bf, "OUT_DIR", out)
    monkeypatch.setattr(st, "OUT_DIR", out)
    cur = {}

    def fake(make_overlay, name, *a, **kw):
        k = VARIANT_PROBES[_probe(make_overlay())]
        r = cur["scn"][k]
        res = {"name": name, "verdict": r["verdict"], "reason": f"Made-up reason ({r['verdict']}).", "rows": r["rows"]}
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text("# Signal test\n\nA generic report.\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(bf, "compare"):
        monkeypatch.setattr(bf, "compare", fake)

    def run(name):
        rets, verdicts, _ = SCENARIOS[name]
        cur["scn"] = _scenario(rets, verdicts)
        assert bf.main(["--source", "synthetic", "--years", "0.5"]) in (0, None)
        return (out / "breadth_filter.md").read_text()

    return run


def _first_paragraph(md):
    for block in re.split(r"\n\s*\n", md.strip()):
        text = "\n".join(ln for ln in block.splitlines() if not re.match(r"^#{1,6}\s", ln)).strip()
        if text:
            return text


def _sentences(t):
    return len(re.findall(r"[.!?](?:\s|$)", t.strip()))


def _p(x):
    return f"{x * 100:.1f}"


def _row_line(lines, start, value):
    v = re.escape(_p(value))
    for ln in lines:
        if re.match(rf"\|\s*{re.escape(start)}\b", ln) and re.search(rf"(?<![\d.]){v}(?!\d)", ln):
            return ln
    return None


def _verdict_of(chunk):
    for ln in chunk.splitlines():
        low = ln.lower()
        if "verdict" in low:
            after = low[low.index("verdict"):]
            hits = sorted((m.start(), o) for o in OUTCOMES for m in [re.search(rf"\b{o}\b", after)] if m)
            if hits:
                return hits[0][1]
    return None


def _pct_in(n, text):
    return bool(re.search(rf"(?<![\d.]){n}\s?(%|per ?cent)", text))


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_report(stage, scenario):
    md = stage(scenario)
    rets, verdicts, best = SCENARIOS[scenario]
    scn = _scenario(rets, verdicts)
    assert "Traceback" not in md and "A generic report." not in md

    # two-sentence beginner summary naming the best variant and its verdict
    first = _first_paragraph(md)
    assert _sentences(first) == 2, first
    assert "_" not in first and "`" not in first
    assert re.search(rf"\b{verdicts[best]}\b", first, re.I), first
    if best == 0:
        assert _pct_in(40, first) and not _pct_in(70, first), first
    elif best == 1:
        assert _pct_in(70, first) and not _pct_in(40, first), first
    else:
        assert _pct_in(40, first) and _pct_in(70, first), first

    # breadth explained in plain words, after the summary
    after = md[md.find(first) + len(first):]
    assert re.search(r"breadth[^.]*\b50[- ]day", after, re.I), "explain breadth: share of big stocks above their 50-day average"
    assert re.search(r"already open|open trades|open positions", md, re.I)

    chunks = re.split(r"\n(?=#{1,6}\s)", md)
    used = []
    for k in range(3):
        rows = scn[k]["rows"]
        idx = next((n for n, c in enumerate(chunks)
                    if all(_row_line(c.splitlines(), r["start"], r["signal_return"]) for r in rows)), None)
        assert idx is not None, f"variant {k + 1}: a section with its 5 start-date rows is missing"
        used.append(idx)
        chunk = chunks[idx]
        for r in rows:
            assert _p(r["plain_return"]) in _row_line(chunk.splitlines(), r["start"], r["signal_return"])
        assert _verdict_of(chunk) == scn[k]["verdict"], (k, _verdict_of(chunk))
        low = chunk.lower()
        assert "breadth" in low and re.search(r"50[- ]day", low) and re.search(r"\bskip", low)
        assert (_pct_in(40, chunk), _pct_in(70, chunk)) == [(True, False), (False, True), (True, True)][k], k
        if k in (0, 2):
            assert re.search(r"\bcalls?\b", low) and re.search(r"\bbelow\b|\bunder\b|less than", low)
        if k in (1, 2):
            assert re.search(r"\bputs?\b", low) and re.search(r"\babove\b|\bover\b|more than", low)
    assert len(set(used)) == 3, "each variant needs its own section"


# ---- end to end, offline, synthetic prices -------------------------------------------------------------------

def test_synthetic_short_run_writes_a_report_with_15_rows(tmp_path, monkeypatch):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(bf, "OUT_DIR", out)
    monkeypatch.setattr(st, "OUT_DIR", out)
    assert bf.main(["--source", "synthetic", "--years", "0.5"]) in (0, None)
    md = (out / "breadth_filter.md").read_text()
    assert "Traceback" not in md
    first = _first_paragraph(md)
    assert _sentences(first) == 2, first
    found = [o for v in re.findall(r"verdict[^\n]*", md, re.I) for o in OUTCOMES if re.search(rf"\b{o}\b", v.lower())]
    assert len(found) >= 3, found
    rows = [ln for ln in md.splitlines() if re.match(r"\|\s*\d{4}-\d{2}-\d{2}\b", ln)]
    assert len(rows) == 15, rows
