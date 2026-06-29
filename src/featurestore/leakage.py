"""The leakage experiment.

Train two identical models that differ ONLY in how training features were joined:
  * PIT  — point-in-time-correct join (what a feature store gives you)
  * leaky — naive "latest value" join (what an ad-hoc pandas merge gives you)

Then score each two ways:
  * offline — on a held-out test set joined the SAME (leaky) way it was trained
  * online  — on the same test set joined the PIT-correct way, i.e. what serving actually sees

The leaky model looks great offline and falls apart online. That gap is train/serve skew.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .data import make_data
from .store import FeatureStore

_FEATURES = ["spend_7d"]


def _fit(df):
    m = LogisticRegression(max_iter=1000)
    m.fit(df[_FEATURES].to_numpy(), df["label"].to_numpy())
    return m


def _acc(model, df):
    X, y = df[_FEATURES].to_numpy(), df["label"].to_numpy()
    pred = model.predict(X)
    auc = (round(float(roc_auc_score(y, model.predict_proba(X)[:, 1])), 4)
           if len(np.unique(y)) > 1 else None)
    return {"accuracy": round(float((pred == y).mean()), 4), "auc": auc}


def run(seed: int = 7, test_frac: float = 0.3) -> dict:
    features, entities = make_data(seed=seed)
    store = FeatureStore(features)

    # deterministic split by entity id — independent of the data-generation RNG, so the
    # train/test partition can't accidentally correlate with the label
    is_test = (entities["user_id"] % 10) < int(test_frac * 10)
    train_e, test_e = entities[~is_test], entities[is_test]

    pit_train = store.get_historical_features(train_e, leaky=False).dropna(subset=_FEATURES)
    pit_test = store.get_historical_features(test_e, leaky=False).dropna(subset=_FEATURES)
    leaky_train = store.get_historical_features(train_e, leaky=True).dropna(subset=_FEATURES)
    leaky_test = store.get_historical_features(test_e, leaky=True).dropna(subset=_FEATURES)

    model_pit = _fit(pit_train)
    model_leaky = _fit(leaky_train)

    # PIT model: trained and served on point-in-time features -> consistent
    pit_offline = _acc(model_pit, pit_test)
    pit_online = _acc(model_pit, pit_test)
    # leaky model: offline (leaky test) is inflated; online (PIT test = serving reality) collapses
    leaky_offline = _acc(model_leaky, leaky_test)
    leaky_online = _acc(model_leaky, pit_test)

    return {
        "pit": {"offline": pit_offline, "online": pit_online,
                "train_serve_skew": round(pit_offline["accuracy"] - pit_online["accuracy"], 4)},
        "leaky": {"offline": leaky_offline, "online": leaky_online,
                  "train_serve_skew": round(leaky_offline["accuracy"] - leaky_online["accuracy"], 4)},
        "_meta": {"n_users": len(entities), "test_n": int(is_test.sum())},
    }
