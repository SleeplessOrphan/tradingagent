import numpy as np
import pandas as pd

from agent.model import FEATURES, ForecastModel, build_dataset, make_features


def test_features_do_not_use_future(prices):
    df = prices["SPY"]
    full = make_features(df)
    cut = make_features(df.iloc[:400])
    pd.testing.assert_frame_equal(full.iloc[:400], cut)


def test_labels_and_label_date(prices):
    data = build_dataset(prices, horizon=5)
    assert data["y"].isna().groupby(data["symbol"]).sum().eq(5).all()
    ok = data.dropna(subset=["y"])
    assert (ok["label_date"] > ok["date"]).all()


def test_fit_respects_as_of(prices):
    data = build_dataset(prices, horizon=5)
    as_of = data["date"].iloc[len(data) // 2]
    m1 = ForecastModel().fit(data, as_of=as_of)
    # adding wildly different future rows must not change a model fit as_of the same date
    future = data[data["label_date"] > as_of].copy()
    future["y"] = 1 - future["y"]
    tampered = pd.concat([data[data["label_date"] <= as_of], future, data[data["y"].isna()]])
    m2 = ForecastModel().fit(tampered, as_of=as_of)
    rows = data.tail(10)
    np.testing.assert_allclose(m1.predict_proba(rows), m2.predict_proba(rows))


def test_forecast_shape(prices):
    data = build_dataset(prices, horizon=5)
    m = ForecastModel().fit(data)
    fcs = m.forecast(data.tail(3))
    assert len(fcs) == 3
    assert all(0 <= f.p_up <= 1 and 0 <= f.confidence <= 1 for f in fcs)
    assert set(FEATURES) <= set(data.columns)
