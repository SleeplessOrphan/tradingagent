"""Task 46: with-and-without signal test. Expected module: research/signal_test.py

Assumed interface (see .pipeline/questions.md):
    decide(rows) -> {"verdict": "keep" | "drop" | "needs more data", "reason": <plain English str>}
    compare(make_overlay, name, source="auto", years=None, out=<json path>) -> dict   (also writes <out> and
        the .md next to it, same stem). make_overlay is a zero-argument callable returning a fresh Overlay.
    OUT_DIR = research/results (default place for <name>.json / <name>.md)
    row keys: start, plain_return, signal_return, spy_return, plain_dip, signal_dip, plain_trades, signal_trades,
        plain_real_share, signal_real_share, trades_changed (int; summed over the 5 rows for the "5 trades" rule)
    JSON: {"name", "verdict", "reason", "rows": [row x5]}
"""
import json
import os
import re

import pytest

from agent.overlays import Overlay
from research import signal_test as st
from research.multi_start import START_DATES


def _row(start, plain, sig, real=0.95, changed=10):
    return {"start": start, "plain_return": plain, "signal_return": sig, "spy_return": 0.1,
            "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 40 + changed,
            "plain_real_share": real, "signal_real_share": real, "trades_changed": changed}


def _rows(wins, plain=0.10, gain=0.02, **kw):
    """5 rows; the signal wins from the first `wins` start dates (and loses by `gain` elsewhere)."""
    return [_row(s, plain, plain + gain if i < wins else plain - gain, **kw) for i, s in enumerate(START_DATES)]


def v(rows):
    return st.decide(rows)["verdict"]


def test_keep_when_three_or_more_wins_higher_average_all_real():
    assert v(_rows(5)) == "keep"
    r3 = _rows(3)
    r3[3]["signal_return"] = 0.095   # lose slightly: average still higher
    r3[4]["signal_return"] = 0.095
    assert v(r3) == "keep"


def test_three_wins_but_lower_average_is_not_keep():
    rows = _rows(3)
    rows[3]["signal_return"] = -0.50
    rows[4]["signal_return"] = -0.50
    assert v(rows) != "keep"


def test_four_wins_lower_average_is_drop():
    rows = _rows(4, gain=0.01)
    rows[4]["signal_return"] = -2.0
    assert v(rows) == "drop"


def test_drop_with_one_or_zero_wins():
    assert v(_rows(1)) == "drop"
    assert v(_rows(0)) == "drop"
    rows = _rows(1)
    rows[0]["signal_return"] = 0.9    # one big win lifts the average, still drop (wins <= 1)
    assert v(rows) == "drop"


def test_two_wins_higher_average_needs_more_data():
    rows = _rows(2)
    rows[0]["signal_return"] = 0.5
    assert v(rows) == "needs more data"


def test_two_wins_lower_average_is_drop():
    rows = _rows(2)
    rows[2]["signal_return"] = -0.9
    assert v(rows) == "drop"


def test_tie_is_not_a_win():
    rows = [_row(s, 0.10, 0.10) for s in START_DATES]
    assert v(rows) == "drop"          # 0 wins


def test_not_real_never_keep_and_report_says_why():
    for share in (0.89, 0.5, None):
        d = st.decide(_rows(5, real=share))
        assert d["verdict"] == "needs more data"
        assert re.search(r"real|90", d["reason"], re.I)


def test_one_run_below_90_blocks_keep_either_side():
    for key in ("plain_real_share", "signal_real_share"):
        rows = _rows(5)
        rows[2][key] = 0.8999
        assert v(rows) == "needs more data"


def test_exactly_90_percent_is_real():
    assert v(_rows(5, real=0.90)) == "keep"


def test_drop_still_drop_when_not_real():
    assert v(_rows(0, real=0.5)) == "drop"


def test_fewer_than_5_changed_trades_needs_more_data():
    assert v(_rows(5, changed=0)) == "needs more data"
    rows = _rows(5, changed=0)
    for i in range(4):
        rows[i]["trades_changed"] = 1       # 4 in total
    assert v(rows) == "needs more data"
    rows[4]["trades_changed"] = 1           # 5 in total
    assert v(rows) == "keep"


def test_reason_is_plain_text_string():
    for rows in (_rows(5), _rows(0), _rows(2)):
        reason = st.decide(rows)["reason"]
        assert isinstance(reason, str) and reason.strip()


# ---- end to end, offline, synthetic prices -------------------------------------------------------------------

class SkipHalf(Overlay):
    """Made-up overlay: skips every other forecast (changes the trades without needing any data)."""

    def setup(self, strategy, data):
        super().setup(strategy, data)
        self.n = 0

    def adjust(self, i, day, fc):
        self.n += 1
        return None if self.n % 2 == 0 else fc


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    os.environ["AGENT_OPTION_PRICES"] = "model"
    out = tmp_path_factory.mktemp("sig") / "tiny.json"
    made = []

    def make():
        o = SkipHalf()
        made.append(o)
        return o
    res = st.compare(make, "tiny", source="synthetic", years=0.5, out=out)
    return res, out, made


def test_compare_writes_five_rows_with_both_returns(result):
    res, out, _ = result
    js = json.loads(out.read_text())
    assert js["name"] == "tiny"
    assert len(js["rows"]) == 5
    for r in js["rows"]:
        for k in ("start", "plain_return", "signal_return", "spy_return", "plain_dip", "signal_dip", "plain_trades",
                  "signal_trades", "plain_real_share", "signal_real_share", "trades_changed"):
            assert k in r
        assert isinstance(r["plain_return"], (int, float)) and isinstance(r["signal_return"], (int, float))
    assert js["verdict"] in ("keep", "drop", "needs more data")
    assert res["verdict"] == js["verdict"]


def test_compare_synthetic_is_never_keep(result):
    # synthetic prices are not real option prices, so the run can never be "real"
    assert result[0]["verdict"] != "keep"


def test_compare_uses_a_fresh_overlay_per_run(result):
    _, _, made = result
    assert len(made) >= 5
    assert len({id(o) for o in made}) == len(made)


def test_signal_actually_changes_results(result):
    rows = json.loads(result[1].read_text())["rows"]
    assert any(r["signal_return"] != r["plain_return"] for r in rows)


def test_markdown_report(result):
    md = result[1].with_suffix(".md").read_text()
    paras = [p.strip() for p in re.split(r"\n\s*\n", md.strip()) if p.strip()]
    # skip a title line if there is one
    first = next(p for p in paras if not p.startswith("#"))
    assert len(re.findall(r"[.!?](?:\s|$)", first)) == 2
    assert result[0]["verdict"].lower().split()[0] in first.lower()
    lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    assert len(lines) >= 7          # header, divider, 5 rows
    assert re.search(r"what this means", md, re.I)
    assert md.lower().index("what this means") > md.index(lines[-1])


def test_default_output_folder():
    assert st.OUT_DIR.name == "results" and st.OUT_DIR.parent.name == "research"
