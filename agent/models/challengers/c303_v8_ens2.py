"""v8 with the average of LightGBM and the MLP only (the ensemble without the slow TFT)."""
from __future__ import annotations

from agent.models.challengers.c302_v8_ensemble import Challenger as Ensemble


class Challenger(Ensemble):
    name = "v8_ens2"
    version = "v1"
    USE_TFT = False
