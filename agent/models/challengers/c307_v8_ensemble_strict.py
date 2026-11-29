"""The three-model average (LightGBM, MLP, TFT), trading only when it puts the chance of a rise at 61% or
more (v8 needs 58%), so it makes fewer, surer trades."""
from __future__ import annotations

from agent.models.challengers.c302_v8_ensemble import Challenger as Ensemble


class Challenger(Ensemble):
    name = "v8_ensemble_strict"
    version = "v1"
    strategy = {**Ensemble.strategy, "up_threshold": 0.61}
