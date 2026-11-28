"""Model registry. Every model has the same interface:

    m = Model().fit(data, as_of=date)     # data from model.build_dataset; only labels known by as_of are used
    m.predict_proba(rows) -> np.ndarray   # P(up over the horizon) for each row
    m.forecast(rows) -> list[Forecast]

`retrain_every` is how many trading days the backtest waits between refits.

Challengers built by the Phase 2 loop live in agent/models/challengers/<key>.py (class `Challenger`)
and are listed in agent/models/challengers/index.json once promoted.
"""
from __future__ import annotations

MODEL_KEYS = ("logreg", "lightgbm", "tft")


def get_model(key: str):
    if key == "logreg":
        from ..model import ForecastModel
        return ForecastModel
    if key == "lightgbm":
        from .lgbm import LightGBMModel
        return LightGBMModel
    if key == "tft":
        from .tft import TFTModel
        return TFTModel
    from .challengers import load_challenger

    cls = load_challenger(key)
    if cls is not None:
        return cls
    raise KeyError(f"unknown model {key!r}; choose from {MODEL_KEYS} or a promoted challenger")


def champion_key() -> str:
    """Model key recorded in scores/champion.json, or the configured default."""
    import json

    from ..config import DEFAULT_MODEL, SCORE_DIR

    path = SCORE_DIR / "champion.json"
    if path.exists():
        key = json.loads(path.read_text()).get("model_key")
        if key in MODEL_KEYS:
            return key
        from .challengers import is_promoted

        if is_promoted(key):
            return key
    return DEFAULT_MODEL


def load_or_train(key: str, data, as_of, store_dir=None, max_age_days: int = 7):
    """Fit fast models every run. TFT is cached in state/ and retrained when older than a week."""
    import pandas as pd

    from ..config import STATE_DIR

    cls = get_model(key)
    if key != "tft":
        return cls().fit(data, as_of=as_of)
    path = (store_dir or STATE_DIR) / "tft_model.pt"
    if path.exists():
        try:
            m = cls.load(path)
            age = (pd.Timestamp(as_of) - pd.Timestamp(m.trained_as_of)).days
            if 0 <= age <= max_age_days:
                return m.attach(data)
        except Exception:
            pass  # incompatible or corrupt file: retrain below
    m = cls().fit(data, as_of=as_of)
    m.save(path)
    return m
