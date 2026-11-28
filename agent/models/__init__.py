"""Model registry. Every model has the same interface:

    m = Model().fit(data, as_of=date)     # data from model.build_dataset; only labels known by as_of are used
    m.predict_proba(rows) -> np.ndarray   # P(up over the horizon) for each row
    m.forecast(rows) -> list[Forecast]

`retrain_every` is how many trading days the backtest waits between refits.

Challengers built by the Phase 2 loop live in agent/models/challengers/<key>.py (class `Challenger`)
and are listed in agent/models/challengers/index.json once promoted.
"""
from __future__ import annotations

# Base models compared by the Backtest workflow. TFT was retired from the line-up on 2026-11-28 (slowest by far,
# lost money, never helped) and replaced by the trend-and-regime model; get_model("tft") still works.
MODEL_KEYS = ("logreg", "lightgbm", "trend")


def get_model(key: str):
    if key == "logreg":
        from ..model import ForecastModel
        return ForecastModel
    if key == "lightgbm":
        from .lgbm import LightGBMModel
        return LightGBMModel
    if key == "trend":
        from .trend import TrendRegimeModel
        return TrendRegimeModel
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
        _warn_fallback(f"champion {key!r} in scores/champion.json has no model file or index entry; "
                       f"trading the default {DEFAULT_MODEL!r} instead")
    else:
        _warn_fallback(f"scores/champion.json is missing; trading the default {DEFAULT_MODEL!r}")
    return DEFAULT_MODEL


def _warn_fallback(msg: str) -> None:
    """Loud, not silent: a missing champion file would otherwise quietly trade the old default model."""
    import sys

    print(f"::warning::{msg}", file=sys.stderr)   # shows as a warning on the GitHub Actions run


def live_key(today=None, state_dir=None) -> str:
    """The model that trades: follows the champion, but changes at most
    IMPROVE.max_live_switches_per_day times per (UTC) day. Recorded in state/live_model.json."""
    import json
    from datetime import date

    from ..config import IMPROVE, STATE_DIR

    today = (today or date.today()).isoformat()
    path = (state_dir or STATE_DIR) / "live_model.json"
    champ = champion_key()
    live = json.loads(path.read_text()) if path.exists() else {}
    key = live.get("model_key")
    if key == champ:
        return key
    switches = live.get("switches_today", 0) if live.get("switched_on") == today else 0
    if key and switches >= IMPROVE.max_live_switches_per_day and (key in MODEL_KEYS or _promoted(key)):
        return key  # used up today's switches: keep trading the same model until tomorrow
    path.parent.mkdir(parents=True, exist_ok=True)
    # the very first assignment is not a switch
    path.write_text(json.dumps({"model_key": champ, "previous": key,
                                "switched_on": today if key else live.get("switched_on"),
                                "switches_today": switches + 1 if key else switches}, indent=2))
    return champ


def _promoted(key: str) -> bool:
    from .challengers import is_promoted

    return is_promoted(key)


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
