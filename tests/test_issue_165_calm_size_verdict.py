"""Task 165: calm_size judges with research.bet_size.decide, saves after each variant, survives a failed variant.

Expected module: research/calm_size.py (main(argv), OUT_DIR, calls signal_test.compare looked up at call time).
No saved samples: tests/fixtures/issue_165/ is not used. compare is faked; its own verdict is deliberately the
"trades changed" rule's answer ("needs more data", trades_changed 0), so only a module that re-judges the rows
with research.bet_size.decide can pass. The fake returns rows in signal_test's shape (signal_* keys).
Assumption: a failed variant's section contains its label and size in the heading, a sentence with
"fail"/"error"/"could not", and the exception's class name; a failed variant shows no table rows.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from research import bet_size as bs
from research import calm_size as cs
from research import signal_test as st

STARTS = ["2024-01-02", "2024-01-30", "2024-02-27", "2024-03-26", "2024-04-23"]
VARIANTS = [("slide", 0.03), ("slide", 0.04), ("fast_moves", 0.03)]


def _rows(wins=4, plain=0.10, bigger=0.15, dip=-0.20, share=0.95):
    rows = []
    for i, s in enumerate(STARTS):
        sig = bigger if i < wins else plain - 0.02
        rows.append({"start": s, "plain_return": plain, "signal_return": sig, "spy_return": 0.05,
                     "plain_dip": -0.10, "signal_dip": dip, "plain_trades": 20, "signal_trades": 20,
                     "plain_real_share": share, "signal_real_share": share, "trades_changed": 0})
    return rows


def _res(name, rows):
    # what signal_test.decide would say: nothing changed, so "needs more data"
    return {"name": name, "verdict": "needs more data", "reason": "The signal changed fewer than 5 trades.",
            "rows": rows}


def _as_big(rows):
    return [{**r, "big_return": r["signal_return"], "big_dip": r["signal_dip"],
             "big_real_share": r["signal_real_share"]} for r in rows]


@pytest.fixture()
def stage(tmp_path, monkeypatch):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(cs, "OUT_DIR", out)
    monkeypatch.setattr(st, "OUT_DIR", out)
    state = {"rows": {}, "fail": set(), "stop_after": None, "seen": [], "snap": []}

    def fake(make_overlay, name, *a, **kw):
        o = make_overlay()
        key = (o.warning, round(o.size, 4))
        state["seen"].append(key)
        if state["stop_after"] is not None and len(state["seen"]) > state["stop_after"]:
            f = out / "calm_size.md"
            state["snap"].append(f.read_text() if f.exists() else None)
            raise KeyboardInterrupt
        if key in state["fail"]:
            raise RuntimeError("the price data was broken")
        return _res(name, state["rows"].get(key, _rows(wins=0)))

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(cs, "compare"):
        monkeypatch.setattr(cs, "compare", fake)
    return state, out


def _run():
    assert cs.main(["--source", "synthetic", "--years", "0.5"]) in (0, None)


def _section(md, w, size):
    label = r"fast[ _-]?moves?" if w == "fast_moves" else r"\bslide\b"
    for p in re.split(r"\n(?=#{1,6}\s)", md):
        head = p.splitlines()[0]
        if re.search(label, head, re.I) and re.search(rf"(?<![\d.]){size * 100:.0f}\s?(%|per ?cent)", head, re.I):
            return p
    raise AssertionError(f"no section for {w} {size}")


def _verdict(section):
    m = re.search(r"verdict\W+(keep|drop|needs more data)", section, re.I)
    return m.group(1).lower() if m else None


def test_keep_with_no_trades_changed(stage):
    state, out = stage
    state["rows"][("slide", 0.03)] = _rows(wins=4)
    _run()
    md = (out / "calm_size.md").read_text()
    assert _verdict(_section(md, "slide", 0.03)) == "keep"
    assert bs.decide(_as_big(_rows(wins=4)))["verdict"] == "keep"


def test_calls_the_bet_size_rule_not_a_copy(stage, monkeypatch):
    state, out = stage
    calls = []

    def spy(rows):
        calls.append(rows)
        return {"verdict": "drop", "reason": "Spy says so."}

    monkeypatch.setattr(bs, "decide", spy)
    state["rows"][("slide", 0.03)] = _rows(wins=5)
    _run()
    assert len(calls) == 3
    md = (out / "calm_size.md").read_text()
    assert _verdict(_section(md, "slide", 0.03)) == "drop"
    assert "Spy says so." in md


def test_rows_handed_to_decide_have_big_keys(stage, monkeypatch):
    state, out = stage
    seen = []
    real = bs.decide
    monkeypatch.setattr(bs, "decide", lambda rows: (seen.append(rows), real(rows))[1])
    state["rows"][("slide", 0.03)] = _rows(wins=4)
    _run()
    assert len(seen) == 3 and all(len(r) == 5 for r in seen)
    first = seen[0]
    assert [r["big_return"] for r in first] == [r["signal_return"] for r in _rows(wins=4)]
    assert all(r["big_dip"] == -0.20 and r["big_real_share"] == 0.95 and r["plain_real_share"] == 0.95
               for r in first)


@pytest.mark.parametrize("kw,want", [
    (dict(wins=4, dip=-0.35), "needs more data"),
    (dict(wins=4, share=0.85), "needs more data"),
    (dict(wins=1), "drop"),
    (dict(wins=3), "keep"),
    (dict(wins=2), "needs more data"),
])
def test_verdict_follows_bet_size_rule(stage, kw, want):
    state, out = stage
    state["rows"][("slide", 0.04)] = _rows(**kw)
    assert bs.decide(_as_big(_rows(**kw)))["verdict"] == want
    _run()
    assert _verdict(_section((out / "calm_size.md").read_text(), "slide", 0.04)) == want


def test_variants_and_cap_unchanged(stage):
    state, out = stage
    _run()
    assert state["seen"] == VARIANTS
    assert cs.VARIANTS == VARIANTS


def test_failed_second_variant_does_not_crash(stage):
    state, out = stage
    state["fail"].add(("slide", 0.04))
    state["rows"][("slide", 0.03)] = _rows(wins=4)
    state["rows"][("fast_moves", 0.03)] = _rows(wins=4, bigger=0.12)
    _run()
    assert state["seen"] == VARIANTS
    md = (out / "calm_size.md").read_text()
    assert _verdict(_section(md, "slide", 0.03)) == "keep"
    assert _verdict(_section(md, "fast_moves", 0.03)) == "keep"
    failed = _section(md, "slide", 0.04)
    assert re.search(r"fail|error|could not|went wrong", failed, re.I)
    assert "RuntimeError" in md
    assert "Traceback" not in md
    assert _verdict(failed) is None
    assert not re.search(r"^\|\s*2024-", failed, re.M)
    assert len(re.findall(r"^\|\s*2024-", md, re.M)) == 10


def test_every_variant_failing_still_writes_report(stage):
    state, out = stage
    state["fail"] = set(VARIANTS)
    _run()
    md = (out / "calm_size.md").read_text()
    assert md.count("RuntimeError") >= 3
    assert "Traceback" not in md


def test_report_exists_after_first_variant_and_lists_the_rest_as_not_run(stage):
    state, out = stage
    state["stop_after"] = 1
    state["rows"][("slide", 0.03)] = _rows(wins=4)
    with pytest.raises(KeyboardInterrupt):
        _run()
    snap = state["snap"][0]
    assert snap is not None, "report must exist before the second variant starts"
    assert _verdict(_section(snap, "slide", 0.03)) == "keep"
    assert re.search(r"not run yet", _section(snap, "slide", 0.04), re.I)
    assert re.search(r"not run yet", _section(snap, "fast_moves", 0.03), re.I)
    assert (out / "calm_size.md").read_text() == snap


def test_report_updated_after_each_variant(stage):
    state, out = stage
    state["stop_after"] = 2
    with pytest.raises(KeyboardInterrupt):
        _run()
    snap = state["snap"][0]
    assert re.search(r"not run yet", _section(snap, "fast_moves", 0.03), re.I)
    assert not re.search(r"not run yet", _section(snap, "slide", 0.04), re.I)


def _first_para(md):
    return next(b for b in re.split(r"\n\s*\n", md.strip()) if not b.startswith("#"))


def test_summary_is_two_plain_sentences_first(stage):
    state, out = stage
    state["rows"][("slide", 0.04)] = _rows(wins=4, bigger=0.20)
    _run()
    first = _first_para((out / "calm_size.md").read_text())
    assert len(re.findall(r"[.!?](?:\s|$)", first.strip())) == 2, first
    assert re.search(r"slide", first, re.I) and re.search(r"4\s?%", first)
    assert re.search(r"\bkeep\b", first, re.I)
    assert "_" not in first and "`" not in first


def test_summary_still_two_sentences_when_some_variants_failed(stage):
    state, out = stage
    state["fail"] = {("slide", 0.03), ("slide", 0.04)}
    state["rows"][("fast_moves", 0.03)] = _rows(wins=4)
    _run()
    first = _first_para((out / "calm_size.md").read_text())
    assert len(re.findall(r"[.!?](?:\s|$)", first.strip())) == 2, first


def test_json_out_path_still_passed_per_variant(stage, monkeypatch):
    state, out = stage
    outs = []
    orig = st.compare

    def wrap(make, name, *a, **kw):
        outs.append((name, kw.get("out")))
        return orig(make, name, *a, **kw)

    monkeypatch.setattr(st, "compare", wrap)
    if hasattr(cs, "compare"):
        monkeypatch.setattr(cs, "compare", wrap)
    _run()
    assert len({n for n, _ in outs}) == 3
    assert all(o is not None and Path(o).parent == out for _, o in outs)
