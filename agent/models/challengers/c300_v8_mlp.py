"""v8 with a small neural network (MLP) instead of LightGBM: same features, same trading rules, same
volatility stand-aside filter. Trees and neural networks did best in the big asset-pricing study
(Gu, Kelly and Xiu, NBER w25398); the MLP also makes different mistakes from LightGBM, which helps an average."""
from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agent.models.challengers.c208_slightly_otm_calls_for_hig import Challenger as V8


def make_mlp():
    # standardised with training-data statistics only (the pipeline is fitted on the training rows)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=1e-3,
                                       early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                                       max_iter=200, random_state=7))


class Challenger(V8):
    name = "v8_mlp"
    version = "v1"

    def __init__(self):
        super().__init__()
        self.clf = make_mlp()
