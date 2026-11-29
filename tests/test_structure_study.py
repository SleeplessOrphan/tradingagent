import gzip
import json
from types import SimpleNamespace

import pandas as pd

from agent.config import STRATEGY
from agent.structure_study import LEG_SLIP, WideBook


def _wide(tmp_path, kind="call"):
    """One name, two expiries, strikes 100..110, every contract trading every day at a fixed price."""
    cp = "C" if kind == "call" else "P"
    contracts, bars = [], []
    for exp, base in (("2024-02-16", 1.0), ("2024-03-15", 2.0)):
        for k in range(90, 111):
            occ = f"ZZZ{exp[2:4]}{exp[5:7]}{exp[8:]}{cp}{k * 1000:08d}"
            contracts.append({"symbol": occ, "expiry": exp, "strike": float(k), "kind": kind, "first_month": "2024-01-01"})
            px = base + (110 - k) * 0.1 if kind == "call" else base + (k - 90) * 0.3
            bars.append({"occ": occ, "date": "2024-01-10", "o": px, "h": px, "l": px, "c": px, "v": 50, "vw": px, "n": 9})
            bars.append({"occ": occ, "date": "2024-01-11", "o": px + 0.5, "h": px, "l": px, "c": px + 0.5, "v": 50, "vw": px + 0.5, "n": 9})
    with gzip.open(tmp_path / "contracts_ZZZ.json.gz", "wt") as fh:
        json.dump({"contracts": contracts, "months": []}, fh)
    pd.DataFrame(bars).to_csv(tmp_path / "bars_ZZZ.csv.gz", index=False)


def _fc(p_up=0.8):
    return SimpleNamespace(symbol="ZZZ", p_up=p_up, confidence=abs(p_up - 0.5) * 2, date=pd.Timestamp("2024-01-09"))


SP = STRATEGY.__class__(**{**STRATEGY.__dict__, "strike_offset_pct": 0.02, "target_dte": 35, "min_dte": 25,
                           "max_dte": 50, "hold_days": 15})
BT = SimpleNamespace(risk_free_rate=0.04)


def test_debit_spread_both_legs_real(tmp_path):
    _wide(tmp_path)
    book = WideBook("debit", ["ZZZ"], wide_dir=tmp_path, factors={})
    t = book.price_trade(_fc(), 100.0, SP, pd.Timestamp("2024-01-10"), 0, 0.2, BT)
    assert t is not None and t.structure == "debit" and t.long_k == 102 and t.short_k == 107
    # 2024-02-16 is 37 days out: bought 102 call (1.8) with slippage, sold 107 call (1.3) with slippage
    assert abs(t.entry_price - (1.8 * (1 + LEG_SLIP) - 1.3 * (1 - LEG_SLIP))) < 1e-9
    v = book.value(t, pd.Timestamp("2024-01-11"), "vw", 0.0, 100.0, 0.2)
    assert abs(v - (2.3 * (1 - LEG_SLIP) - 1.8 * (1 + LEG_SLIP))) < 1e-9
    assert book.trades[t.occ]["real_entry"] and book.trades[t.occ]["marks"][("2024-01-11", "vw")]


def test_credit_spread_sells_put_below_price(tmp_path):
    _wide(tmp_path, "put")
    book = WideBook("credit", ["ZZZ"], wide_dir=tmp_path, factors={})
    t = book.price_trade(_fc(), 100.0, SP, pd.Timestamp("2024-01-10"), 0, 0.2, BT)
    assert t is not None and t.structure == "credit" and t.kind == "put"
    assert t.short_k == 98 and t.long_k == 93     # sold 2% below, bought 5% lower
    assert t.entry_price > 0 and t.max_loss < (t.short_k - t.long_k) * 100


def test_calendar_sells_near_buys_far(tmp_path):
    _wide(tmp_path)
    book = WideBook("calendar", ["ZZZ"], wide_dir=tmp_path, factors={})
    t = book.price_trade(_fc(), 100.0, SP, pd.Timestamp("2024-01-10"), 0, 0.2, BT)
    legs = book.trades[t.occ]["legs"]
    assert t.long_k == t.short_k == 102 and t.expiry == pd.Timestamp("2024-02-16")
    assert {L.sign: str(L.expiry.date()) for L in legs} == {1: "2024-03-15", -1: "2024-02-16"}
    assert abs(t.entry_price - (2.8 * (1 + LEG_SLIP) - 1.8 * (1 - LEG_SLIP))) < 1e-9


def test_before_real_record_is_estimated(tmp_path):
    _wide(tmp_path)
    book = WideBook("debit", ["ZZZ"], wide_dir=tmp_path, factors={})
    t = book.price_trade(_fc(), 100.0, SP, pd.Timestamp("2023-12-20"), 0, 0.2, BT)
    assert t is None or not book.trades[t.occ]["real_entry"]
