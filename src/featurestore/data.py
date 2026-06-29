"""Synthetic data designed to expose label leakage.

Each user has a churn label and a time series of a `spend_7d` feature (rolling 7-day spend,
recomputed daily). The label event happens at `label_ts`. The trap:

  * BEFORE label_ts: churners spend slightly less and trending down — a *real, weak* signal.
  * AFTER  label_ts: churners' spend collapses to ~0 — information that does NOT exist at
    prediction time.

A point-in-time-correct join only sees the pre-label values (honest, ~0.8 accuracy). A naive
"latest value" join sees the post-label collapse and becomes a near-perfect — and completely
unusable — predictor. This is the leak a feature store exists to prevent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_DAY = pd.Timedelta(days=1)
_ORIGIN = pd.Timestamp("2025-01-01")


def make_data(n_users: int = 1500, seed: int = 7):
    rng = np.random.default_rng(seed)
    churn = rng.binomial(1, 0.4, n_users)

    feature_rows = []
    entity_rows = []
    for uid in range(n_users):
        # label fires somewhere in the middle of a 120-day window
        label_day = int(rng.integers(50, 90))
        label_ts = _ORIGIN + label_day * _DAY
        is_churn = churn[uid]

        # pre-label level: churners spend less on average — a REAL but weak/overlapping signal
        pre_level = rng.normal(48, 12) if is_churn else rng.normal(65, 10)
        for day in range(0, 120):
            ts = _ORIGIN + day * _DAY
            if day <= label_day:
                # at/before the label timestamp: the honest pre-label value
                spend = max(0.0, pre_level + rng.normal(0, 6))
            else:
                # AFTER the label: churners collapse to ~0 — info absent at prediction time
                spend = max(0.0, rng.normal(2, 2)) if is_churn else max(0.0, pre_level + rng.normal(0, 6))
            feature_rows.append((uid, ts, round(spend, 3)))

        entity_rows.append((uid, label_ts, int(is_churn)))

    features = pd.DataFrame(feature_rows, columns=["user_id", "event_ts", "spend_7d"])
    entities = pd.DataFrame(entity_rows, columns=["user_id", "label_ts", "label"])
    return features, entities
