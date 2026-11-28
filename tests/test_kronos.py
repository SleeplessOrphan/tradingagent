"""Kronos plumbing with a tiny randomly initialised model (no download): shapes, logging, scoring, briefing."""
import pandas as pd

from agent import kronos_view as kv
from agent.data import synthetic_prices


def _tiny():
    from agent.vendor.kronos import Kronos, KronosPredictor, KronosTokenizer
    tok = KronosTokenizer(d_in=6, d_model=16, n_heads=2, ff_dim=32, n_enc_layers=1, n_dec_layers=1, ffn_dropout_p=0,
                          attn_dropout_p=0, resid_dropout_p=0, s1_bits=4, s2_bits=4, beta=0.05, gamma0=1.0, gamma=1.1,
                          zeta=0.05, group_size=4)
    m = Kronos(s1_bits=4, s2_bits=4, n_layers=1, d_model=16, n_heads=2, ff_dim=32, ffn_dropout_p=0, attn_dropout_p=0,
               resid_dropout_p=0, token_dropout_p=0, learn_te=True)
    return KronosPredictor(m, tok, device="cpu", max_context=512)


def test_kronos_forecast_log_and_score(tmp_path, monkeypatch):
    prices = synthetic_prices(["QQQ", "AAPL"], years=2)
    view = kv.forecast(prices, horizon=5, samples=4, predictor=_tiny())
    assert set(view) == {"QQQ", "AAPL"}
    for v in view.values():
        assert 0 <= v["p_up"] <= 1 and v["last_close"] > 0
    log = tmp_path / "kronos.csv"
    kv.log_rows(view, 5, 4, path=log)
    kv.log_rows(view, 5, 4, path=log)            # same day again: not duplicated
    assert len(kv.read(log)) == 2
    # pretend the forecast was made 10 days ago so its horizon has passed
    rows = kv.read(log)
    old = str(pd.Timestamp(prices["QQQ"].index[-11]).date())
    log.write_text("")
    kv.log_rows({"QQQ": {**view["QQQ"], "date": old}}, 5, 4, path=log)
    champ = tmp_path / "forecasts.csv"
    champ.write_text(f"run_at,date,symbol,p_up\nx,{old},QQQ,0.6\n")
    monkeypatch.setattr(kv, "SCORE", tmp_path / "kronos.json")
    s = kv.score(prices, path=log, champion_log=champ)
    assert s["checked"] == 1 and s["same_days"] == 1 and s["champion_right"] in (0.0, 1.0)
    v = kv.today_view("QQQ", path=log)
    assert v["horizon_trading_days"] == 5 and v["live_record"]["forecasts_checked"] == 1
    assert rows
