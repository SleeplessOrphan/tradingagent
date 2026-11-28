"""v8 with CatBoost instead of LightGBM: another tree model, built differently (symmetric trees, ordered
boosting), so it tends to overfit less on small, noisy data. Used instead of MASTER, which models links
between many stocks and needs a basket far bigger than the 5 we trade."""
from __future__ import annotations

from catboost import CatBoostClassifier

from agent.models.challengers.c208_slightly_otm_calls_for_hig import Challenger as V8


class Challenger(V8):
    name = "v8_catboost"
    version = "v1"

    def __init__(self):
        super().__init__()
        self.clf = CatBoostClassifier(iterations=200, depth=4, learning_rate=0.05, l2_leaf_reg=5,
                                      random_seed=7, thread_count=1, verbose=0, allow_writing_files=False)
