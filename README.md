# feature-store

A minimal but **correct** feature store: an offline path that builds training data with
**point-in-time-correct joins**, and an online path that serves the latest materialized
features. The whole project exists to make one failure mode concrete and *measurable*, the
label leak that a point-in-time join prevents, and the train/serve skew you get without it.

```bash
feature-store          # the leakage experiment
feature-store --json
```


## Architecture

![architecture](docs/assets/architecture.png)

*Interactive/exportable version: [`docs/assets/architecture.html`](docs/assets/architecture.html).*

## The two paths

```python
store = FeatureStore(feature_events)

# OFFLINE (training): as-of join, each row sees only features known at or before its label
train = store.get_historical_features(entity_df)            # point-in-time correct
train = store.get_historical_features(entity_df, leaky=True)  # naive latest-value (WRONG)

# ONLINE (serving): latest materialized value per entity
store.materialize_online()
store.get_online_features([101, 102, 103])
```

`get_historical_features` is a `pandas.merge_asof(direction="backward")` keyed on the label
timestamp, so a feature event dated *after* the label can never enter a training row. The
online store materializes the latest value per entity into SQLite and serves it back.

## The experiment

A churn dataset is built so the trap is explicit. For each user the `spend_7d` feature has:

- a **real but weak** pre-label signal (churners spend a bit less, separable at ~0.74 acc), and
- a **post-label collapse** (churners drop to ~0 *after* the label fires, information that does
  not exist at prediction time).

We train the same logistic-regression twice, once on point-in-time features, once on naive
latest-value features, and score each both *offline* (test joined the same way) and *online*
(test joined the point-in-time way, i.e. what serving actually sees).

## Measured results

`feature-store` on 1500 users (450 held out):

| join strategy | offline acc | online acc | **train/serve skew** |
|---|---|---|---|
| point-in-time | 0.742 | 0.742 | **0.000** |
| naive latest-value (leaky) | **1.000** | 0.611 | **0.389** |

Read that twice:

- The **leaky join scores a perfect 1.000 offline** (and AUC 1.0). It looks like the best model
  anyone has ever trained. In production it scores **0.611**, *worse than the honest model and
  barely above the 0.6 base rate.* The 0.389 gap is pure train/serve skew: it learned a decision
  boundary on a post-label collapse that never exists at inference time.
- The **point-in-time join scores 0.742 both offline and online**, a perfectly consistent,
  trustworthy number. Lower on the offline leaderboard, **higher where it counts.**

This is the entire value proposition of a feature store in one table: not speed, not
convenience, **the offline number you celebrate is the online number you ship.**

## Install & test

```bash
pip install -e ".[dev]"
pytest -q          # 5 passed
```

Tests assert the structural guarantee directly, `event_ts <= label_ts` for every
point-in-time-joined row, plus the leakage/skew result end-to-end.

## Stack

pandas `merge_asof` for the as-of join, SQLite online store, scikit-learn logistic regression.

## License

MIT
