# Model card: RUL regressor for simulated turbofan engines (FD001)

> **Simulated data, portfolio project.** Predictions estimate remaining useful
> life in operating cycles for simulated engines. They are not airworthiness
> determinations, maintenance instructions, or evidence for flight decisions.

## Model details

- **Registered model:** `aircraft-pm-rul` (MLflow Model Registry).
- **Deployment alias:** `champion`. The API and batch scoring use this alias.
- **Algorithm:** scikit-learn `HistGradientBoostingRegressor`.
- **Fixed parameters:** `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`,
  `min_samples_leaf=40`. No early stopping. Parameters were not tuned on the
  official test set.
- **Serialization:** skops, with the scikit-learn `TreePredictor` type trusted
  explicitly ([ADR 0003](decisions/0003-model-serialization-trust.md)).
- **Naive baseline:** scikit-learn `DummyRegressor(strategy="median")`, trained on
  the same training engines. Tracked and evaluated, but it cannot be promoted when
  a champion exists.

## Intended use

- Demonstrate an end-to-end MLOps lifecycle: tracked training, quality-gated
  promotion, rollback, serving, batch scoring, and monitoring.
- Teaching and portfolio review.

## Out-of-scope use

- Any operational aviation or maintenance decision.
- Any real aircraft or fleet, or any claim about real-world accuracy.
- Converting cycles to calendar time or flight hours.

## Training data

- **Dataset:** NASA C-MAPSS FD001 (see [data-card.md](data-card.md)).
- **Split:** engine-level, seed 42. 80 training engines (16,779 rows) and 20
  validation engines (3,852 rows). The split hash is recorded with every
  candidate.
- **Target:** `RUL = last observed cycle − current cycle`, uncapped.
- **Features (154):** current cycle, three operating settings, non-constant
  sensors, causal rolling mean/std/min/max over windows 5 and 20, and 5-cycle
  deltas. Six constant sensors are removed, as measured on the training
  partition and recorded in the preprocessing artifact.

## Evaluation protocol

- **Validation:** all rows of the 20 held-out training engines. Used for the
  quality gates and the champion comparison.
- **Official test:** one row per test engine, at its last observed cycle, scored
  against `RUL_FD001.txt`. Reported for information only. It is never used to pass
  or fail a candidate.
- **Metrics:** MAE, RMSE, and R², in cycles.

## Results

Source: `reports/generated/fd001_experiment.json` (naive and HistGradientBoosting,
seed 42). Produced by `make train`.

| Model | Split | MAE (cycles) | RMSE (cycles) | R² |
|---|---|---|---|---|
| Naive median | Validation | 50.82 | 59.87 | −0.010 |
| HistGradientBoosting | Validation | 20.45 | 28.32 | 0.774 |
| Naive median | Official test | 39.44 | 50.38 | −0.470 |
| HistGradientBoosting | Official test | 19.57 | 27.22 | 0.571 |

Residuals (HistGradientBoosting, official test): mean +11.8 cycles, standard
deviation 24.5, 5th percentile −35.1, 95th percentile +60.6. The model tends to
overestimate remaining life, and the error spread is wide.

## Quality gates

Thresholds live in `configs/quality_gates.yaml`. A candidate passes only if all
of these hold on validation metrics:

- Validation MAE ≤ 25.0 cycles and validation R² ≥ 0.5.
- If no champion exists: MAE improves on the naive baseline by at least 25%.
- If a champion exists: same protocol, dataset, and split, and MAE is no more than
  1.0 cycle worse than the champion.

## Promotion history (candidates 1–8)

Source: `reports/generated/validation/` and `reports/generated/promotion_log.jsonl`.

| Version | Candidate | Result | Reason |
|---|---|---|---|
| 1 | HistGradientBoosting | Promoted | First model; beats the naive baseline and the absolute thresholds |
| 2 | Naive | Rejected | Fails absolute MAE and R², and does not beat the baseline |
| 3 | HistGradientBoosting | Promoted | Same validation metrics as v1 |
| 4 | HistGradientBoosting, seed 7 | Rejected | Different split, so not comparable with the champion; MAE 30.1 |
| 5 | Naive | Rejected | Same as v2 |
| 6 | HistGradientBoosting | Promoted | Same validation metrics as v1 |
| 7 | Naive | Rejected | Same as v2 |
| 8 | HistGradientBoosting | Promoted | Same validation metrics as v1 |

Identical validation metrics for v1, v3, v6 and v8 reflect the same code, seed,
and data, so retraining reproduces the model. Versions 3, 6 and 8 were promoted
during development to demonstrate the lifecycle, and the alias moved to a new
version each time.

## Limitations

- **Simulated data only.** Performance on real engines is unknown.
- **Modest accuracy.** Validation MAE is about 20 cycles. Gates are illustrative
  portfolio thresholds, not validated operating limits.
- **Single subset.** Only FD001 (one operating condition, one fault mode) is
  trained and evaluated. FD002 to FD004 are not evaluated.
- **No uncertainty estimate.** Predictions are point estimates.
- **No measured production performance.** Monitoring reports data and prediction
  drift only. Scored engines have no ground truth, so accuracy in production is not
  measured.
- **Drift thresholds are illustrative.** See `configs/monitoring.yaml`.
- **Provenance.** The code revision in validation reports reads
  `unversioned (no git repository)`, so reports cannot be traced to a commit.
