# Architecture

This document describes what is implemented. It is a simulated-data project I
built to learn MLOps. Nothing here is certified for aviation use, and nothing is
deployed outside my laptop.

## Components

| Component | Role | Where it runs |
|---|---|---|
| Data ingestion (`pipeline/ingestion.py`, `data/`) | Download the C-MAPSS archive, check its MD5, extract it safely, write a provenance manifest | Airflow task |
| Preprocessing (`features/`, `pipeline/preprocessing.py`) | Engine-level split, causal features, RUL target, fitted preprocessing artifact, data-quality checks, reference statistics | Airflow task |
| Training (`models/experiment.py`, `models/tracking.py`) | Train the naive baseline and HistGradientBoosting, log to MLflow, register a version | Airflow task |
| Quality gates (`models/gates.py`, `models/validate_candidate.py`) | Pass or fail from validation metrics only; write a validation report | Airflow task |
| Promotion (`models/promote.py`, `pipeline/validation.py`) | Move the `champion` alias only when the gates pass; write the audit log; roll back | Airflow task, Make targets |
| Batch scoring (`pipeline/batch.py`) | Score the last observed cycle of each test engine; idempotent output | Airflow task |
| Monitoring (`pipeline/monitoring.py`, `monitoring/drift_scenario.py`) | Data-quality, input-drift and prediction-drift checks; opens a retraining request when something alerts | Airflow task, Make target |
| Retraining requests (`pipeline/retraining.py`) | Record alerts as `pending_review`; approve or reject; start training only for approved requests | Make targets |
| Model comparison (`models/comparison.py`, `models/capped.py`, `models/benchmark.py`) | Compare four model families, a capped target, and the cost of running the model. These are reports only and never touch the registry | Make targets |
| Prediction API (`api/`, `inference/predictor.py`) | Single and batch prediction; readiness; Prometheus metrics; follows the champion alias | `api` container |
| MLflow | Tracking server and model registry; artifacts served over HTTP | `mlflow` container |
| PostgreSQL | MLflow and Airflow metadata databases | `postgres` container |
| Airflow | Runs the six DAGs | `airflow-*` containers |
| Prometheus | Scrapes the API; evaluates three alert rules | `prometheus` container |
| Grafana | Dashboard over Prometheus and the Airflow metadata database (read-only) | `grafana` container |

## Logical flow

```mermaid
flowchart LR
    SRC[(NASA C-MAPSS<br/>Zenodo archive)] --> ING[data_ingestion]
    ING --> RAW[(data/raw)]
    ING --> PRE[preprocessing]
    PRE --> PROC[(data/processed<br/>split, artifact)]
    PRE --> REF[(data/reference<br/>input statistics)]
    PRE --> TRN[training]
    TRN --> MLF[(MLflow<br/>Postgres + artifacts volume)]
    TRN --> VAL[model_validation_promotion]
    VAL -->|gates pass| ALIAS{{champion alias}}
    VAL -->|gates fail| LOG[(promotion_log.jsonl)]
    ALIAS --> API[Prediction API]
    ALIAS --> BAT[batch_inference]
    BAT --> PRED[(data/predictions/date/run)]
    BAT --> MON[monitoring]
    REF --> MON
    MON --> MREP[(reports/generated/monitoring)]
    MON -->|alert| REQ[(retraining request<br/>pending_review)]
    REQ -->|reviewer approves| TRIG[make retrain]
    TRIG --> ING
    API -->|/metrics| PROM[Prometheus]
    PROM --> GRAF[Grafana]
    AFDB[(Airflow metadata DB)] --> GRAF
```

## Deployment topology (Docker Compose)

Published ports bind to `127.0.0.1`, so nothing is exposed on the network.

| Service | Port (host) | Persistent storage |
|---|---|---|
| `postgres` | 5432 | volume `pgdata` (MLflow and Airflow databases) |
| `mlflow` | 5000 | volume `mlflow_artifacts` |
| `airflow-api-server` | 8080 | volume `airflow_logs` (shared with scheduler) |
| `airflow-scheduler`, `airflow-dag-processor`, `airflow-triggerer` | none | as above |
| `api` (image `aircraft-pm-api:local`) | 8000 (`API_PORT`) | none; `./data` mounted read-only |
| `prometheus` | 9090 (`PROMETHEUS_PORT`) | volume `prometheus_data` |
| `grafana` | 3000 (`GRAFANA_PORT`) | volume `grafana_data` |

Airflow uses the `LocalExecutor`. Docker Desktop needs at least 8 GB of memory
for the full stack. See the runbook.

## Data and artifact layout

| Location | Contents | Committed |
|---|---|---|
| `data/raw/` | Downloaded archive and extracted C-MAPSS files | no |
| `data/manifests/` | Provenance: URL, retrieval time, sizes, SHA-256 | no |
| `data/processed/FD001/` | `split.json`, `preprocessing.json` | no |
| `data/reference/` | Input reference statistics; prediction reference per champion version | no |
| `data/predictions/<date>/<run_id>/` | Batch predictions and completion marker | no |
| `data/synthetic/drift/` | Labeled synthetic drifted copy of the test file | no |
| `reports/generated/` | Validation, promotion, monitoring, drift, retraining, comparison and benchmark reports | no |
| MLflow artifacts volume | Model files and logged artifacts | not in the repository |

## Key decisions

| Decision | Record |
|---|---|
| Local-first Docker Compose | [ADR 0001](decisions/0001-local-first-docker-compose.md) |
| Local filesystem artifact storage | [ADR 0002](decisions/0002-artifact-storage.md) |
| Trusted scikit-learn model serialization (skops) | [ADR 0003](decisions/0003-model-serialization-trust.md) |
| Registry-watching API with hot swap | [ADR 0004](decisions/0004-serving-and-champion-refresh.md) |
| Prediction drift reference per champion version | [ADR 0005](decisions/0005-prediction-drift-reference.md) |
| Drift opens a review request; a person starts retraining | [ADR 0006](decisions/0006-retraining-needs-approval.md) |
| Model comparison stays outside the registry protocol | [ADR 0007](decisions/0007-comparison-outside-registry.md) |

## Consistency guarantees

- **One preprocessing code path.** Training, evaluation, batch scoring, the API,
  and monitoring all call `features/transform.py`. The champion's recorded
  preprocessing hash must match the artifact on disk, or the model is refused.
- **Leakage control.** Splits are by engine. The official test split is never
  used to pass or fail a candidate. Quality gates use validation metrics only.
- **Traceable code and image.** Each candidate records the Git commit it was
  trained from, with `+dirty` if tracked files had changes. The API reports the
  local image ID it runs from (`image_digest` in `/api/v1/model`). `make up` and
  `make api` set both values. The containers have no `.git`, so the commit has to
  be passed in as an environment variable.
- **Idempotent batches.** A batch is keyed by date and run ID. Its completion
  marker is written last, and a rerun with identical input rewrites the same
  output instead of adding new files.
- **Reports do not change the registry.** Comparison, capped-target and benchmark
  runs write files only.

## Not implemented

- Kubernetes, CI/CD, and cloud deployment are out of scope.
- **Human approval of promotion.** Approval gates when retraining starts. A
  candidate that passes the gates is promoted by the chain with no sign-off. This
  is the next gap I would close.
- A rerun of monitoring on the same batch overwrites that batch's report, including
  notes about a reference reset.
- No container CPU or memory panels in Grafana.
- No email, Slack, or other alert delivery. Alerts are visible in Prometheus only.
- No measured model performance in production. Scored engines have no ground truth.
