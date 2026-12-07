# 0001. Local-first deployment with Docker Compose

Status: accepted

## Context

The project shows an end-to-end MLOps workflow: orchestration, experiment
tracking, a model registry, serving, and monitoring. These run as several
long-lived services. They must start on one developer machine, so a reviewer
can reproduce the whole workflow without a cloud account.

## Decision

Run all services with Docker Compose on one machine: PostgreSQL, MLflow,
Airflow, the prediction API, Prometheus, and Grafana. Bind published ports to
`127.0.0.1`. Keep all state in named volumes and local bind mounts.

## Alternatives considered

- **Kubernetes (kind or a managed cluster).** It adds a second deployment target
  and manifests to maintain. It does not change the ML workflow, so it is out of
  scope for this project.
- **Managed cloud services from the start.** They need accounts, cost control,
  and credentials handling before the workflow works. The cloud path is
  described in the README, not implemented.

## Consequences

- Reviewers can run the full stack with `make up` and `make api`, with no cloud
  account.
- Docker Desktop needs at least 8 GB of memory. Lower limits caused OOM kills
  during training (see the runbook).
- Nothing here is production-ready. There is no high availability, no TLS, and
  no alert delivery. Those are listed as not implemented in
  [architecture.md](../architecture.md).
