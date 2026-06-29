import numpy as np
import pandas as pd

from featurestore.data import make_data
from featurestore.leakage import run
from featurestore.store import FeatureStore


def test_data_shapes_and_balance():
    f, e = make_data(n_users=300)
    assert set(f.columns) == {"user_id", "event_ts", "spend_7d"}
    assert set(e.columns) == {"user_id", "label_ts", "label"}
    assert 0.3 < e["label"].mean() < 0.5


def test_pit_join_respects_label_timestamp():
    f, e = make_data(n_users=200)
    store = FeatureStore(f)
    joined = store.get_historical_features(e, leaky=False)
    # every joined feature event must be at or before its label timestamp (no future leak)
    assert (joined["event_ts"] <= joined["label_ts"]).all()
    assert joined["spend_7d"].isna().sum() == 0


def test_pit_and_leaky_differ_for_churners():
    f, e = make_data(n_users=400)
    store = FeatureStore(f)
    pit = store.get_historical_features(e, leaky=False)
    leaky = store.get_historical_features(e, leaky=True)
    # for churners, the leaky (latest) value collapses well below the PIT value
    pit_churn = pit[pit.label == 1]["spend_7d"].mean()
    leaky_churn = leaky[leaky.label == 1]["spend_7d"].mean()
    assert leaky_churn < pit_churn - 20


def test_online_store_returns_latest():
    f, e = make_data(n_users=100)
    store = FeatureStore(f).materialize_online()
    online = store.get_online_features([0, 1, 2])
    assert len(online) == 3
    # online value == the last event per user
    last0 = f[f.user_id == 0].sort_values("event_ts")["spend_7d"].iloc[-1]
    got0 = online[online.user_id == 0]["spend_7d"].iloc[0]
    assert abs(got0 - last0) < 1e-6


def test_leakage_inflates_offline_and_collapses_online():
    res = run()
    pit, leaky = res["pit"], res["leaky"]
    # PIT is consistent train->serve
    assert pit["train_serve_skew"] == 0.0
    # leaky looks (near) perfect offline but collapses online -> large positive skew
    assert leaky["offline"]["accuracy"] > 0.95
    assert leaky["train_serve_skew"] > 0.2
    # and in production the leaky model is WORSE than the honest PIT model
    assert leaky["online"]["accuracy"] < pit["online"]["accuracy"]
