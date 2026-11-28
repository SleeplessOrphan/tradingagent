from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent.data import synthetic_prices
from agent.model import build_dataset
from agent.models import MODEL_KEYS, champion_key, get_model, load_or_train
from agent.models.tft import TFTModel


@pytest.fixture(scope="module")
def data():
    return build_dataset(synthetic_prices(["SPY", "QQQ", "AAPL", "IWM"], years=3), horizon=5)


def small_tft():
    return TFTModel(lookback=10, d=8, heads=2, epochs=2, batch_size=256)


@pytest.mark.parametrize("key", ["logreg", "lightgbm"])
def test_registry_models_fit_and_forecast(key, data):
    m = get_model(key)().fit(data)
    p = m.predict_proba(data.tail(20))
    assert p.shape == (20,) and ((p >= 0) & (p <= 1)).all()


def test_tft_fit_forecast_and_no_lookahead(data):
    as_of = data["date"].iloc[len(data) // 2]
    m1 = small_tft().fit(data, as_of=as_of)
    future = data[data["label_date"] > as_of].copy()
    future["y"] = 1 - future["y"]
    tampered = pd.concat([data[data["label_date"] <= as_of], future, data[data["y"].isna()]])
    m2 = small_tft().fit(tampered, as_of=as_of)
    rows = data.groupby("symbol").tail(1)
    p1 = m1.attach(data).predict_proba(rows)
    p2 = m2.attach(data).predict_proba(rows)
    np.testing.assert_allclose(p1, p2, atol=1e-5)   # future labels never touched training
    assert ((p1 > 0) & (p1 < 1)).all()


def test_tft_save_load_roundtrip(data, tmp_path):
    m = small_tft().fit(data)
    m.save(tmp_path / "tft.pt")
    m2 = TFTModel.load(tmp_path / "tft.pt").attach(data)
    rows = data.tail(8)
    np.testing.assert_allclose(m.predict_proba(rows), m2.predict_proba(rows), atol=1e-6)


def test_load_or_train_reuses_recent_tft(data, tmp_path, monkeypatch):
    calls = []
    orig = TFTModel.fit
    # make the default TFT tiny so the test is fast
    monkeypatch.setattr(TFTModel.__init__, "__defaults__", (10, 8, 2, 0.15, 2, 3, 256, 1e-3, 240.0, 7, None))
    monkeypatch.setattr(TFTModel, "fit", lambda self, *a, **k: calls.append(1) or orig(self, *a, **k))
    as_of = data["date"].max()
    load_or_train("tft", data, as_of, store_dir=tmp_path)
    load_or_train("tft", data, as_of + pd.Timedelta(days=3), store_dir=tmp_path)
    assert len(calls) == 1
    load_or_train("tft", data, as_of + pd.Timedelta(days=10), store_dir=tmp_path)
    assert len(calls) == 2


def test_champion_key_default():
    from agent.models.challengers import is_promoted
    k = champion_key()
    assert k in MODEL_KEYS or is_promoted(k)
