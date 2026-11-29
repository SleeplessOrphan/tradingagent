"""The three-model average (LightGBM, MLP, TFT) with a drawdown brake: bets are halved after a 10% fall from
the high, back to full size once the account is 2% off its low. Aimed at the average's -29% dip over 5 years."""
from __future__ import annotations

from agent.models.challengers.c302_v8_ensemble import Challenger as Ensemble


class Challenger(Ensemble):
    name = "v8_ensemble_brake"
    version = "v1"
    strategy = {**Ensemble.strategy, "dd_brake_pct": 0.10, "dd_brake_size": 0.5, "dd_brake_release": 0.02}
