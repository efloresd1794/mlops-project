# Aircraft Engine RUL: End-to-End MLOps Platform

An end-to-end MLOps platform that predicts the **Remaining Useful Life (RUL)** of
simulated turbofan engines, in operating cycles. It covers data validation,
orchestrated pipelines, experiment tracking, quality-gated model promotion,
serving, batch scoring, monitoring, and rollback, all running locally with
Docker Compose.

> **Simulated data only.** Models are trained on NASA C-MAPSS, a turbofan
> degradation *simulation*. This is not aircraft telemetry, not a certified
> system, and its outputs must not inform any maintenance or flight decision.

## Highlights

- **Reproducible data path:** verified download (MD5), safe extraction, schema and
  leakage checks, and a provenance manifest.
- **Orchestration:** six Apache Airflow DAGs with retries, timeouts, and no
  credentials in code.
- **Experiment tracking and registry:** MLflow with PostgreSQL, a `champion`
  alias, and an audit log for every promotion decision.
- **Quality gates:** a candidate is promoted only if it passes explicit,
  configurable checks on validation data. The official test split is never used
  for promotion. A failing candidate cannot replace the champion.
- **Rollback:** one command repoints the alias to any previously approved version.
- **Serving:** FastAPI with Pydantic validation, bounded requests, structured JSON
  logs, request IDs, and readiness checks. The API follows the registry alias
  without a restart.
- **Observability:** Prometheus metrics, a Grafana dashboard, and a demonstrated
  alert. Drift is reported separately from accuracy.

## Architecture

```mermaid
flowchart LR
    DATA[(C-MAPSS archive)] --> ING[Ingestion DAG]
    ING --> PRE[Preprocessing DAG]
    PRE --> TRN[Training DAG]
    TRN --> GATE{Quality gates}
    GATE -->|pass| CHAMP((champion alias))
    GATE -->|fail| LOG[(Audit log)]
    CHAMP --> API[FastAPI service]
    CHAMP --> BATCH[Batch scoring DAG]
    BATCH --> MON[Monitoring DAG]
    API --> PROM[Prometheus] --> GRAF[Grafana]
```

Full component, data-flow, and topology details are in
[docs/architecture.md](docs/architecture.md).

## Results

FD001 subset, engine-level split, seed 42. Numbers come from
`reports/generated/fd001_experiment.json`.

| Model | Split | MAE (cycles) | RMSE (cycles) | R² |
|---|---|---|---|---|
| Naive median baseline | Validation | 50.8 | 59.9 | −0.01 |
| HistGradientBoosting | Validation | 20.5 | 28.3 | 0.77 |
| HistGradientBoosting | Official test | 19.6 | 27.2 | 0.57 |

Details, residuals, gate thresholds, and promotion history are in the
[model card](docs/model-card.md).

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker with
Compose v2, and at least 8 GB of memory for Docker Desktop.

```bash
cp .env.example .env     # local dummy values; fill in the generated secrets
make setup               # locked dependencies
make check               # lint, strict type check, unit tests
make data-download       # fetch and verify the dataset (about 12 MB)
make up                  # start PostgreSQL, MLflow, Airflow, Prometheus, Grafana
make api                 # start the prediction API
make help                # list every command
```

Then trigger the pipeline and check it:

```bash
docker compose exec airflow-scheduler airflow dags trigger data_ingestion
curl -s http://127.0.0.1:8000/health/ready
```

Service addresses are printed by `make airflow`, `make mlflow`, and `make monitoring`.
Operational steps, health checks, and troubleshooting are in the
[operations runbook](docs/operations-runbook.md).

## Documentation

- [Architecture](docs/architecture.md): components, data flow, deployment topology
- [Data card](docs/data-card.md): dataset origin, fields, provenance, licence notes
- [Model card](docs/model-card.md): protocol, metrics, gates, promotion history
- [Operations runbook](docs/operations-runbook.md): startup, rollback, cleanup
- [Decision records](docs/decisions/): one short ADR per significant choice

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

- Simulated data, one subset (FD001). Not evaluated on FD002–FD004.
- Not a certified or safety-rated system. No real-world accuracy is claimed.
- Single-machine deployment with Docker Compose. No Kubernetes, CI/CD, or cloud
  deployment in this repository.
- Alerts are visible in Prometheus only. No email or Slack delivery is configured.
- Quality-gate and drift thresholds are portfolio settings, not validated limits.

## Data provenance

Dataset: NASA PCoE Turbofan Engine Degradation Simulation Data Set (C-MAPSS).
Raw data is not committed to this repository.

> A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data
> Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
