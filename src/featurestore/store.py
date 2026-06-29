"""A minimal feature store.

`get_historical_features` is the offline path for building training data — it does a
**point-in-time-correct** join (pandas `merge_asof`, backward) so each training row only sees
feature values that existed at or before its label timestamp. A `leaky=True` flag deliberately
does the WRONG thing (latest value per entity) to make leakage measurable.

`get_online_features` is the online path for serving — the latest materialized value per
entity, which by construction is point-in-time-correct *at serving time*.
"""
from __future__ import annotations

import sqlite3

import pandas as pd


class FeatureStore:
    def __init__(self, features: pd.DataFrame, entity_key: str = "user_id",
                 ts_key: str = "event_ts", feature_cols=("spend_7d",)):
        self.entity_key = entity_key
        self.ts_key = ts_key
        self.feature_cols = list(feature_cols)
        self.features = features.sort_values(ts_key).reset_index(drop=True)
        self._online = None  # lazily materialized sqlite online store

    # ---- offline (training) ----
    def get_historical_features(self, entity_df: pd.DataFrame, label_ts: str = "label_ts",
                                leaky: bool = False) -> pd.DataFrame:
        if leaky:
            # WRONG: latest value per entity, ignoring the label timestamp -> leaks the future
            latest = (self.features.sort_values(self.ts_key)
                      .groupby(self.entity_key)[self.feature_cols].last().reset_index())
            return entity_df.merge(latest, on=self.entity_key, how="left")

        # CORRECT: as-of join, only feature events at or before each row's label timestamp
        left = entity_df.sort_values(label_ts).reset_index(drop=True)
        right = self.features.sort_values(self.ts_key)
        joined = pd.merge_asof(
            left, right,
            left_on=label_ts, right_on=self.ts_key,
            by=self.entity_key, direction="backward",
        )
        return joined

    # ---- online (serving) ----
    def materialize_online(self) -> "FeatureStore":
        latest = (self.features.sort_values(self.ts_key)
                  .groupby(self.entity_key)[self.feature_cols].last().reset_index())
        self._online = sqlite3.connect(":memory:")
        latest.to_sql("online", self._online, index=False, if_exists="replace")
        return self

    def get_online_features(self, entity_ids) -> pd.DataFrame:
        if self._online is None:
            self.materialize_online()
        q = ",".join(str(int(i)) for i in entity_ids)
        return pd.read_sql(
            f"SELECT * FROM online WHERE {self.entity_key} IN ({q})", self._online)
