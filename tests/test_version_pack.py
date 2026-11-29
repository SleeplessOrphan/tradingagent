import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from agent import version_pack as vp
from agent.regimes import quiet_return
from agent.scoring import metrics


def _champ(d, v="v9"):
    (d / "champion.json").write_text(json.dumps({"champion": v}))


def test_queue_starts_each_missing_run_once(tmp_path):
    _champ(tmp_path)
    started = []
    now = datetime(2026, 11, 29, 5, tzinfo=timezone.utc)
    first = vp.queue(tmp_path, now=now, dispatch=lambda v, h: started.append((v, h)) or True)
    assert first == ["packv9_3y", "packv9_5y", "packv9_12y"]
    assert vp.queue(tmp_path, now=now + timedelta(hours=1), dispatch=lambda v, h: started.append((v, h)) or True) == []
    assert len(started) == 3
    # done for 3 years: only 5 and 12 are asked again after the retry window
    (tmp_path / "regimes_packv9_3y.json").write_text(json.dumps({"results": [{"id": k} for k in ["v9", *vp.PACK]]}))
    again = vp.queue(tmp_path, now=now + timedelta(hours=9), dispatch=lambda v, h: True)
    assert again == ["packv9_5y", "packv9_12y"]


def test_pack_has_the_agreed_lines():
    assert {"risk5", "earn_075", "index_qqq_70"} <= set(vp.PACK)
    assert set(vp.HORIZONS) == {"3y", "5y", "12y"}


def test_summary_reads_numbers_and_gate(tmp_path):
    rows = [{"id": "v9", "return": 0.9, "worst_dip": -0.15, "sharpe": 1.1, "calmar": 1.6, "profit_factor": 2.0,
             "recovery_days": 170, "quiet_return": 0.1},
            {"id": "risk5", "return": 2.0, "gate_vs_v7": {"passed": False, "failed": ["drawdown_not_bigger"]}}]
    (tmp_path / "regimes_packv9_3y.json").write_text(json.dumps({"results": rows, "spy": [["2023-01-01", 100000], ["2026-01-01", 150000]],
                                                                 "spy_quiet_return": 0.2}))
    s = vp.summary("v9", tmp_path)
    h = s["horizons"]["3y"]
    assert h["spy_return"] == 0.5 and h["lines"][0]["calmar"] == 1.6
    assert h["lines"][1]["name"] == "v9 at 5% per trade, no brakes" and h["lines"][1]["gate"].startswith("fails")


def test_pack_numbers_and_quiet_return():
    eq = pd.Series([100, 110, 99, 105, 120], index=pd.date_range("2024-01-01", periods=5))
    m = metrics(eq, pd.DataFrame({"p_up": [], "y": []}), pd.DataFrame({"pnl": [30, -10, 20, -10]}))
    assert all(m.get(k) is not None for k in ["sharpe", "calmar", "profit_factor", "recovery_days"])
    quiet = pd.Series([True, False, True, False, False], index=eq.index)
    # growth only on the day after each quiet close: 110/100 and 105/99
    assert abs(quiet_return([[str(d.date()), v] for d, v in eq.items()], quiet) - (1.1 * 105 / 99 - 1)) < 1e-4


def test_real_label_needs_real_trades_including_the_addons_own():
    from agent.version_pack import is_real, real_share
    p = {"option_prices": "real", "trades": 150, "trades_real_priced": 83, "trades_in_real_period": 88}
    assert round(real_share({"pricing": p}), 3) == 0.943 and is_real({"pricing": p})   # 5 years: earlier years don't count
    assert not is_real({"pricing": {**p, "trades_real_priced": 60}})                     # 68% real: partly estimated
    # the add-on's own trades fell back to estimates: not "real" even though the base trades were
    assert not is_real({"pricing": {**p, "extra_trades_in_real_period": 10, "extra_trades_real_priced": 2}})
    assert is_real({"pricing": {**p, "extra_trades_in_real_period": 10, "extra_trades_real_priced": 10}})
    assert real_share({"pricing": {"option_prices": "model"}}) is None and not is_real(None)
    # older results without the period count fall back to all trades
    assert is_real({"pricing": {"option_prices": "real", "trades": 89, "trades_real_priced": 86}})
