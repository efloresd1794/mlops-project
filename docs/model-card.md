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
- **Metrics:** MAE, RMSE, and R², in cycles, plus the mean NASA asymmetric score
  (defined under the model family comparison).

## Results

Source: `reports/generated/fd001_experiment.json` (naive and HistGradientBoosting,
seed 42). Produced by `make train-baseline`.

| Model | Split | MAE (cycles) | RMSE (cycles) | R² |
|---|---|---|---|---|
| Naive median | Validation | 50.82 | 59.87 | −0.010 |
| HistGradientBoosting | Validation | 20.45 | 28.32 | 0.774 |
| Naive median | Official test | 39.44 | 50.38 | −0.470 |
| HistGradientBoosting | Official test | 19.57 | 27.22 | 0.571 |

Residuals (HistGradientBoosting, official test): mean +11.8 cycles, standard
deviation 24.5, 5th percentile −35.1, 95th percentile +60.6. The model tends to
overestimate remaining life, and the error spread is wide.

## Model family comparison

`make compare-models` trains the same four families on the same engine split,
features, and seed. It is a comparison only: the promoted candidate stays
HistGradientBoosting, and nothing is registered from this run. The report is
`reports/generated/fd001_model_comparison.json`.

| Family | Split | MAE (cycles) | RMSE (cycles) | R² | NASA score (mean) | Fit (s) |
|---|---|---|---|---|---|---|
| Naive median | Validation | 50.82 | 59.87 | -0.010 | 2994.2 | 0.0 |
| HistGradientBoosting (promoted) | Validation | 20.45 | 28.32 | 0.774 | 479.1 | 2.5 |
| Random Forest | Validation | 19.91 | 27.51 | 0.787 | 133.3 | 5.1 |
| LightGBM | Validation | 20.26 | 27.96 | 0.780 | 352.5 | 3.4 |
| Naive median | Official test | 39.44 | 50.38 | -0.470 | 1840.7 | 0.0 |
| HistGradientBoosting (promoted) | Official test | 19.57 | 27.22 | 0.571 | 80.4 | 2.5 |
| Random Forest | Official test | 20.11 | 27.21 | 0.571 | 77.3 | 5.1 |
| LightGBM | Official test | 19.50 | 26.35 | 0.598 | 44.2 | 3.4 |

Reading the table:

- Random Forest has the lowest validation MAE and the lowest validation NASA
  score. The gap to HistGradientBoosting is small on MAE (19.9 vs 20.5 cycles) and
  large on the NASA score (133 vs 479). The NASA score penalises late predictions
  more heavily, so the forest makes fewer large overestimates.
- LightGBM is close on MAE and has the best official-test MAE and RMSE. Its
  validation NASA score is worse than the forest's.
- The differences between the three learned models are small on MAE and R².
  They are a few cycles on 20 held-out engines, so no single family is clearly
  better. The promoted model was kept for simplicity and because it passes the
  gates. Choosing a different family would need a new gate decision.

The NASA score here is the mean over rows of `exp(-d/13) - 1` (early) or
`exp(d/10) - 1` (late), with `d` = prediction − truth. It is not cycles, and
it is not the sum used in some papers, so compare values only within this
project.

## Experiment: capped RUL target

The target is `min(RUL, 125)` cycles. The experiment trains a model on the capped
target with the same split, features, seed, and hyperparameters as the uncapped
model, and compares the two. It is a comparison only: it is not registered and
cannot become champion. Reproduce with `make capped-experiment`. The report is
`reports/generated/fd001_capped_experiment.json`.

| Model and target | Split | MAE (cycles) | RMSE (cycles) | R² |
|---|---|---|---|---|
| Uncapped model, uncapped target | Validation | 20.45 | 28.32 | 0.774 |
| Capped model, uncapped target | Validation | 23.73 | 33.83 | 0.678 |
| Capped model, capped target | Validation (capped) | 9.80 | 14.85 | 0.874 |
| Uncapped model, uncapped target | Official test | 19.57 | 27.22 | 0.571 |
| Capped model, uncapped target | Official test | 12.75 | 17.53 | 0.822 |

The two splits disagree, and the reason matters:

- **Validation** scores every row of the held-out engines, including early-life
  rows where true RUL is above 125. A capped model under-predicts those rows, so
  its error against the true (uncapped) target is higher. The gate protocol uses
  validation, and on that protocol the uncapped target is better.
- **Official test** scores one row per engine, at its last observed cycle, where
  true RUL is usually below 125. The capped model does better there.

The gap between these two results is a property of the snapshot being scored,
not evidence that capping helps in general. The test split was not used to pick
the target, and the uncapped target stays the default. Capping would need its own
validation-based decision and a documented reason.

## Operational cost

Measured with `make benchmark` on this machine (Apple M-series, 10 cores,
Python 3.12). The report is `reports/generated/fd001_benchmark.json`.

| Measure | Value |
|---|---|
| Training time (HGB, 16,779 rows) | 2.01 s |
| Model size (pickle) | 1.25 MiB |
| Single-row predict latency, p50 / p95 / p99 | 4.50 / 6.59 / 10.33 ms |
| Batch throughput (3,852 validation rows) | 326,278 rows/s |

These numbers measure the scikit-learn model in one process. They exclude HTTP,
JSON, and container overhead, so the API's end-to-end latency is higher. The
model is small enough for CPU inference without a GPU.

## Quality gates

Thresholds live in `configs/quality_gates.yaml`. A candidate passes only if all
of these hold on validation metrics:

- Validation MAE ≤ 25.0 cycles and validation R² ≥ 0.5.
- If no champion exists: MAE improves on the naive baseline by at least 25%.
- If a champion exists: same protocol, dataset, and split, and MAE is no more than
  1.0 cycle worse than the champion.

## Promotion history (candidates 1–10)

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
| 9 | Naive | Rejected | Same as v2. Found in the final full run |
| 10 | HistGradientBoosting | Promoted | Same validation metrics as v1. Current champion; promoted by the chain in the final full run |

Identical validation metrics for v1, v3, v6, v8 and v10 reflect the same code, seed,
and data, so retraining reproduces the model. Versions 3, 6, 8 and 10 were promoted
during development to exercise the lifecycle, and the alias moved to a new version
each time. Version 10 came from the chain, the rollback drill moved the alias
through v8, and the alias returned to v10.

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
- **Provenance.** Versions 1 to 10 all record `unversioned (no git repository)`,
  because the Airflow containers did not receive the Git commit. The commit is now
  passed in by `make up`. Candidates trained after a restart with `make up` record
  the commit, with `+dirty` if tracked files had changes. Treat the metadata of
  versions 1 to 10 as partial.
- **Small validation set.** Validation uses 20 engines, so differences of a few
  cycles between model families are within noise. The comparison is a sanity
  check, not a ranking.
