# Aircraft Engine RUL: a learning MLOps project

I built this project to learn how the pieces of an MLOps workflow fit together:
data checks, orchestrated pipelines, experiment tracking, a model registry with
quality gates, a prediction API, monitoring, and rollback. The model predicts the
**Remaining Useful Life (RUL)** of simulated turbofan engines, in operating cycles.
Everything runs locally with Docker Compose.

> **Simulated data only.** The model is trained on NASA C-MAPSS, a turbofan
> degradation *simulation*. It is not aircraft telemetry, it is not certified, and
> its output must not inform any maintenance or flight decision.

## What I built

- **Data:** a verified download (MD5), safe extraction, schema and
  engine-cycle checks, and a provenance manifest.
- **Pipelines:** six Apache Airflow DAGs for ingestion, preprocessing, training,
  validation and promotion, batch scoring, and monitoring. Tasks have retries and
  timeouts, and no credentials are stored in code.
- **Tracking and registry:** MLflow with PostgreSQL. A `champion` alias points to
  the model in use, and every promotion decision is written to an audit log.
- **Quality gates:** a candidate is promoted only if it passes thresholds set in
  `configs/quality_gates.yaml`. The gates use validation data only. The official
  test split is reported but never used to decide anything.
- **Rollback:** one command moves the alias back to any version that passed its gates.
- **Retraining with approval:** a drift alert opens a review request. Training
  starts only after a reviewer approves it. Each candidate is promoted only if it
  passes the quality gates.
- **Serving:** a FastAPI service with Pydantic validation, bounded request sizes,
  JSON logs, request IDs, and readiness checks. It follows the `champion` alias
  without a restart.
- **Observability:** Prometheus metrics, a Grafana dashboard, and a readiness alert
  that I tested by stopping MLflow.

## What I learned

- A model that beats the naive baseline is not automatically ready. The split must
  be by engine, or the scores are inflated, so I split by engine from the start.
- Drift and accuracy are different things. Without ground truth in production, the
  project can only report drift, not accuracy.
- Comparing a champion across different splits gives misleading results. Every
  candidate is compared on the same protocol, or the comparison is refused.
- Docker Desktop needs 8 GB of memory. At 4 GB the training containers were
  killed by the operating system (exit 137), and the error looked like a bug in my code.

## Results

FD001 subset, engine-level split, seed 42. Numbers come from
`reports/generated/fd001_experiment.json`.

| Model | Split | MAE (cycles) | RMSE (cycles) | R² |
|---|---|---|---|---|
| Naive median baseline | Validation | 50.8 | 59.9 | −0.01 |
| HistGradientBoosting (promoted) | Validation | 20.5 | 28.3 | 0.77 |
| HistGradientBoosting (promoted) | Official test | 19.6 | 27.2 | 0.57 |

Random Forest and LightGBM land within a few cycles of the promoted model. The
comparison and the other experiments (capped target, NASA score, latency and
model size) are in the [model card](docs/model-card.md).

## Architecture

Two views of the same project. The first shows the machine learning side: how
the data becomes features, models, and a champion. The second shows the platform
around it: the pipelines, the registry, serving, and monitoring.

### ML models

```mermaid
flowchart LR
    RAW["C-MAPSS FD001<br/>train and test files"] --> SPLIT["Engine-level split<br/>80 / 20, seed 42"]
    SPLIT --> FEAT["Features: 154<br/>rolling mean, std, min, max<br/>windows 5 and 20; 5-cycle deltas"]
    FEAT --> NAIVE["Naive median<br/>baseline"]
    FEAT --> HGB["HistGradientBoosting<br/>promoted"]
    FEAT --> RF["Random Forest<br/>comparison only"]
    FEAT --> LGB["LightGBM<br/>comparison only"]
    NAIVE --> VAL["Validation metrics<br/>MAE, RMSE, R², NASA score"]
    HGB --> VAL
    RF --> VAL
    LGB --> VAL
    VAL --> GATES{"Quality gates<br/>validation only"}
    GATES -->|pass| CHAMP(("champion"))
    GATES -->|fail| REJ["Rejected,<br/>logged"]
    HGB -.->|official test| REPORT["Reported only,<br/>never used to decide"]
```

The target is RUL = last observed cycle − current cycle, uncapped. A capped
target (125 cycles) was tested as an experiment and not adopted.

### MLOps platform

```mermaid
flowchart TB
    subgraph Pipelines["Airflow DAGs (LocalExecutor)"]
        ING["data_ingestion"] --> PRE["preprocessing"] --> TRN["training"] --> PROMO["model_validation_promotion"]
        BATCH["batch_inference"] --> MON["monitoring"]
    end
    subgraph Registry["Tracking and registry"]
        MLF["MLflow"] --- PG[("PostgreSQL")]
        MLF --- ART[("Artifacts volume")]
        AUDIT[("promotion_log.jsonl")]
    end
    subgraph Serving["Serving"]
        API["FastAPI<br/>/api/v1, /health, /ready"]
    end
    subgraph Observability["Observability"]
        PROM["Prometheus<br/>3 alert rules"] --> GRAF["Grafana<br/>dashboard"]
    end
    PROMO -->|gates pass| CHAMP(("champion alias"))
    PROMO -->|gates fail| AUDIT
    CHAMP -.->|polled every 30 s| API
    CHAMP --> BATCH
    MON -->|drift alert| REQ["Retraining request<br/>pending_review"]
    REQ -->|reviewer approves| CLI["make retrain"]
    CLI --> ING
    API -->|/metrics| PROM
```

The full component list, data flow, and ports are in
[docs/architecture.md](docs/architecture.md).

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker with Compose v2,
and at least 8 GB of memory for Docker Desktop.

```bash
cp .env.example .env     # local dummy values; fill in the generated secrets
make setup               # locked dependencies
make check               # lint, strict type check, unit tests
make data-download       # fetch and verify the dataset (about 12 MB)
make train-baseline      # preprocessing, then training and the report
make up                  # start PostgreSQL, MLflow, Airflow, Prometheus, Grafana
make api                 # start the prediction API
make help                # list every command
make down                # stop the containers; volumes and data are kept
```

Then run the pipeline and check the API:

```bash
docker compose exec airflow-scheduler airflow dags trigger data_ingestion
curl -s http://127.0.0.1:8000/health/ready
```

Service addresses are printed by `make airflow`, `make mlflow`, and `make monitoring`.
Steps, health checks, rollback, and troubleshooting are in the
[operations runbook](docs/operations-runbook.md).

## Documentation

- [Architecture](docs/architecture.md): components, data flow, ports, and what is not implemented
- [Data card](docs/data-card.md): dataset origin, fields, provenance, and limitations
- [Model card](docs/model-card.md): protocol, metrics, gates, comparisons, and promotion history
- [Operations runbook](docs/operations-runbook.md): startup, rollback, retraining approval, cleanup
- [Decision records](docs/decisions/): one short note per significant choice

## Path to the cloud (AWS or other)

This project was built locally. The natural next step is to move it to AWS,
which means designing an infrastructure that can work with historical data and
process it on a daily, weekly, or monthly cadence; build the processing and
training pipelines; and serve inference in real time or in batch. The services
that run in Docker today (Airflow, MLflow, Prometheus, Grafana) could be deployed
separately or replaced by their managed AWS equivalents. For a more professional
setup, the next step would be sizing Kubernetes (EKS) for the inference layer.
As the saying goes, the sky is the limit, but in technology the requirements are
what guide the design. This section describes a direction, not an
implementation: no cloud infrastructure is deployed in this repository.

## Scope and limitations

- Simulated data, one subset (FD001). FD002 to FD004 are not evaluated.
- Not a certified or safety-rated system. No real-world accuracy is claimed.
- Single-machine deployment with Docker Compose. No Kubernetes, CI/CD, or cloud
  deployment in this repository.
- Alerts are visible in Prometheus only. No email or Slack delivery is configured.
- Approval controls when retraining starts. A candidate that passes the gates is
  promoted automatically, with no human sign-off. Adding that sign-off is the next
  thing I would build.
- Quality-gate and drift thresholds are my own choices for this project, not
  validated limits.

## Data provenance

Dataset: NASA PCoE Turbofan Engine Degradation Simulation Data Set (C-MAPSS).
Raw data is not committed to this repository. See [data/README.md](data/README.md).

> A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data
> Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
