"""Task 164: does the champion do better with bigger bets on every trade?

Expected module: research/bet_size.py (run as `python -m research.bet_size`) with
  OUT_DIR   Path of the results folder; main() writes OUT_DIR/"bet_size.json" and OUT_DIR/"bet_size.md".
  decide(rows) -> {"verdict": "keep" | "drop" | "needs more data", "reason": str}
            rows: one dict per start date with the keys
              plain_return, big_return   (fractions, 0.10 = +10%)
              plain_dip, big_dip         (worst dip as a NEGATIVE fraction, as agent.scoring.max_drawdown gives it)
              plain_real_share, big_real_share  (0..1 or None)
            keep: bigger beats own size (strictly) from >= 3 of the rows, average big return > average plain return,
                  every real share (both kinds, every row) >= 0.9 (None counts as not real), and no big_dip
                  deeper than 30%.
            drop: wins <= 1 or average lower (checked first, even with estimated prices).
            otherwise: needs more data.  The "changed fewer than 5 trades" rule is NOT used.
  main(argv=None)  --source (default "auto"), --years, --sizes (comma list, default "0.03,0.04,0.05").
            Runs signal_test._one (looked up as signal_test._one at call time; tests replace it) per start date for
            the champion's own size and per bigger size, passing strategy=dataclasses.replace(<strategy>,
            risk_per_trade_pct=min(size, RISK.max_risk_per_trade_pct)).
            bet_size.json: {"sizes": [ {"size": <used>, "requested": <asked>, "capped": bool, "verdict", "reason",
            "rows": [5 rows with start, plain_return, big_return, spy_return, plain_dip, big_dip, plain_trades,
            big_trades, plain_real_share, big_real_share]} ... ]}, rewritten after each size.
            bet_size.md: title, then a two-sentence beginner summary, one sentence with "bet size" and "worst dip",
            then a table per size with its 5 start-date rows ("| <start date>"); a capped size is said to be capped.
Everything is made up or synthetic; no saved sample is used.
"""
from __future__ import annotations

import json
import os
import re

import pytest

from agent.config import RISK
from research import bet_size as bs          # expected module: research/bet_size.py
from research import signal_test as st

OUTCOMES = ("keep", "drop", "needs more data")


def _rows(plain, big, plain_dip=-0.10, big_dip=-0.15, real=1.0):
    out = []
    for i, (p, b) in enumerate(zip(plain, big)):
        pd_ = plain_dip[i] if isinstance(plain_dip, list) else plain_dip
        bd = big_dip[i] if isinstance(big_dip, list) else big_dip
        rs = real[i] if isinstance(real, list) else real
        out.append({"plain_return": p, "big_return": b, "plain_dip": pd_, "big_dip": bd,
                    "plain_real_share": rs, "big_real_share": rs})
    return out


P = [0.10, 0.10, 0.10, 0.10, 0.10]


# ---- the verdict rule -----------------------------------------------------------------------------------------

def test_keep_when_wins_3_average_higher_real_and_shallow():
    r = bs.decide(_rows(P, [0.15, 0.15, 0.15, 0.05, 0.05]))
    assert r["verdict"] == "keep" and r["reason"]


def test_keep_needs_no_trades_changed_field():
    assert bs.decide(_rows(P, [0.2] * 5))["verdict"] == "keep"


def test_wins_on_return_but_dip_deeper_than_30_is_needs_more_data():
    rows = _rows(P, [0.2] * 5, big_dip=[-0.10, -0.10, -0.10, -0.10, -0.31])
    assert bs.decide(rows)["verdict"] == "needs more data"


def test_dip_exactly_30_is_allowed():
    rows = _rows(P, [0.2] * 5, big_dip=[-0.30] * 5)
    assert bs.decide(rows)["verdict"] == "keep"


def test_deep_dip_in_a_losing_start_date_still_blocks_keep():
    rows = _rows(P, [0.2, 0.2, 0.2, 0.11, 0.11], big_dip=[-0.1, -0.1, -0.1, -0.1, -0.45])
    assert bs.decide(rows)["verdict"] == "needs more data"


def test_champions_own_dip_does_not_block_keep():
    rows = _rows(P, [0.2] * 5, plain_dip=-0.5, big_dip=-0.2)
    assert bs.decide(rows)["verdict"] == "keep"


@pytest.mark.parametrize("bad", [0.89, 0.0, None])
def test_below_90_real_in_big_run_is_never_keep(bad):
    rows = _rows(P, [0.2] * 5)
    rows[2]["big_real_share"] = bad
    assert bs.decide(rows)["verdict"] == "needs more data"


def test_below_90_real_in_champion_run_is_never_keep():
    rows = _rows(P, [0.2] * 5)
    rows[0]["plain_real_share"] = 0.5
    assert bs.decide(rows)["verdict"] != "keep"


def test_exactly_90_real_is_fine():
    assert bs.decide(_rows(P, [0.2] * 5, real=0.9))["verdict"] == "keep"


def test_unreal_but_losing_is_dropped():
    assert bs.decide(_rows(P, [0.05] * 5, real=None))["verdict"] == "drop"


def test_two_wins_with_higher_average_needs_more_data():
    assert bs.decide(_rows(P, [0.5, 0.5, 0.09, 0.09, 0.09]))["verdict"] == "needs more data"


def test_one_win_is_drop_even_with_higher_average():
    rows = _rows(P, [0.9, 0.09, 0.09, 0.09, 0.09])   # 1 win, average 0.25 > 0.10
    assert bs.decide(rows)["verdict"] == "drop"


def test_zero_wins_is_drop():
    assert bs.decide(_rows(P, [0.01] * 5))["verdict"] == "drop"


def test_three_wins_but_lower_average_is_drop():
    assert bs.decide(_rows(P, [0.11, 0.11, 0.11, -0.5, -0.5]))["verdict"] == "drop"


def test_ties_are_not_wins():
    assert bs.decide(_rows(P, P))["verdict"] == "drop"
    assert bs.decide(_rows(P, [0.2, 0.2, 0.1, 0.1, 0.1]))["verdict"] == "needs more data"   # 2 wins, 3 ties


def test_three_wins_equal_average_is_not_keep():
    assert bs.decide(_rows(P, [0.15, 0.15, 0.15, 0.025, 0.025]))["verdict"] != "keep"   # average exactly 0.10


# ---- end to end, offline ----------------------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    os.environ["AGENT_OPTION_PRICES"] = "model"
    monkeypatch.setattr(bs, "OUT_DIR", tmp_path)
    return tmp_path


def _load(tmp_path):
    return json.loads((tmp_path / "bet_size.json").read_text())


def _fake_one(seen, fail_from=None):
    def fake(cls, prices, years, overlay, strategy=None):
        seen.append((years, strategy))
        if fail_from is not None and len(seen) >= fail_from:
            raise RuntimeError("cut short")
        size = getattr(strategy, "risk_per_trade_pct", 0.02)
        return {"period": [None, None], "spy_return": 0.1,
                "full": {"total_return": size * 5, "max_drawdown": -size, "trades": 10},
                "pricing": {"option_prices": "real", "trades_in_real_period": 10, "trades_real_priced": 10},
                "_trades": None}
    return fake


def test_synthetic_run_writes_five_rows_per_size(tmp_path):
    assert bs.main(["--source", "synthetic", "--years", "0.5", "--sizes", "0.03"]) == 0
    js = _load(tmp_path)
    assert len(js["sizes"]) == 1
    s = js["sizes"][0]
    assert s["size"] == pytest.approx(0.03) and s["capped"] is False
    assert s["verdict"] in OUTCOMES and s["verdict"] != "keep"   # made-up prices are never real
    assert len(s["rows"]) == 5
    for r in s["rows"]:
        for k in ("start", "plain_return", "big_return", "spy_return", "plain_dip", "big_dip", "plain_trades",
                  "big_trades", "plain_real_share", "big_real_share"):
            assert k in r
        for k in ("plain_return", "big_return", "plain_dip", "big_dip"):
            assert isinstance(r[k], (int, float))
    assert (tmp_path / "bet_size.md").exists()


def test_default_sizes_are_3_4_5(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "_one", _fake_one([]))
    assert bs.main(["--source", "synthetic", "--years", "0.5"]) == 0
    assert [round(s["size"], 4) for s in _load(tmp_path)["sizes"]] == [0.03, 0.04, 0.05]


def test_uses_signal_test_one_with_a_strategy_per_size(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(st, "_one", _fake_one(seen))
    bs.main(["--source", "synthetic", "--years", "0.5", "--sizes", "0.03,0.04"])
    sizes = {round(s.risk_per_trade_pct, 4) for _, s in seen if s is not None}
    assert {0.03, 0.04} <= sizes
    assert len(seen) >= 15                      # 5 start dates x (own size + two bigger sizes)
    assert len({y for y, _ in seen}) == 5       # one history length per start date


def test_size_above_5_percent_is_capped_everywhere(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(st, "_one", _fake_one(seen))
    bs.main(["--source", "synthetic", "--years", "0.5", "--sizes", "0.08"])
    for _, s in seen:
        if s is not None:
            assert s.risk_per_trade_pct <= RISK.max_risk_per_trade_pct + 1e-12
    s = _load(tmp_path)["sizes"][0]
    assert s["capped"] is True
    assert s["size"] == pytest.approx(RISK.max_risk_per_trade_pct)
    assert s["requested"] == pytest.approx(0.08)
    assert "capped" in (tmp_path / "bet_size.md").read_text().lower()


def test_size_at_the_cap_is_not_reported_as_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "_one", _fake_one([]))
    bs.main(["--source", "synthetic", "--years", "0.5", "--sizes", "0.05"])
    assert _load(tmp_path)["sizes"][0]["capped"] is False


def test_results_saved_after_each_size(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(st, "_one", _fake_one(seen))
    bs.main(["--source", "synthetic", "--years", "0.5", "--sizes", "0.03,0.04"])
    total = len(seen)
    seen.clear()
    monkeypatch.setattr(st, "_one", _fake_one(seen, fail_from=total - 2))   # dies inside the second size
    try:
        bs.main(["--source", "synthetic", "--years", "0.5", "--sizes", "0.03,0.04"])
    except RuntimeError:
        pass
    sizes = _load(tmp_path)["sizes"]
    assert len(sizes) == 1 and sizes[0]["size"] == pytest.approx(0.03) and len(sizes[0]["rows"]) == 5


def test_fake_results_flow_into_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "_one", _fake_one([]))
    bs.main(["--source", "synthetic", "--years", "0.5", "--sizes", "0.04"])
    s = _load(tmp_path)["sizes"][0]
    for r in s["rows"]:
        assert r["big_return"] == pytest.approx(0.2) and r["big_dip"] == pytest.approx(-0.04)
        assert r["spy_return"] == pytest.approx(0.1)
        assert r["big_trades"] == 10 and r["big_real_share"] == pytest.approx(1.0)
    assert s["verdict"] in OUTCOMES


def test_report_shape(tmp_path):
    bs.main(["--source", "synthetic", "--years", "0.5", "--sizes", "0.03,0.04"])
    lines = (tmp_path / "bet_size.md").read_text().splitlines()
    assert lines[0].startswith("# ")
    body = [l for l in lines if l.strip() and not l.startswith("#")]
    summary = body[0]
    assert len(re.findall(r"[.!?](?:\s|$)", summary.strip())) == 2, summary
    assert any(v in summary.lower() for v in OUTCOMES)
    text = "\n".join(lines).lower()
    assert "bet size" in text and "worst dip" in text
    rows = [l for l in lines if re.match(r"\| \d{4}-\d{2}-\d{2}", l)]
    assert len(rows) == 10   # 5 start dates x 2 sizes
