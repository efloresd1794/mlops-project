# 0006. Drift opens a review request; a person starts retraining

Status: accepted

## Context

The monitoring DAG can see drift in the inputs or in the predicted RUL. An
automatic retraining loop would turn a noisy signal into a new model without
anyone looking at it. The spec for this project asks for review before anything
reaches production.

## Decision

- A monitoring run that raises an alert writes a request to
  `reports/generated/retraining/<batch_run_id>.json` with status `pending_review`.
  Nothing trains.
- A reviewer approves or rejects the request with `make retrain-approve` or
  `make retrain-reject`, and the reviewer's name is recorded.
- `make retrain` starts the training chain only for an approved request. The
  request then becomes `triggered`.
- A rerun of monitoring does not change a request that already has a decision.

## Alternatives considered

- **Automatic retraining on every alert.** Fast, but it retrains on noise and
  nobody sees the trigger.
- **Retrain on a schedule.** Predictable, but it ignores what the monitoring
  shows.
- **Approval inside the Airflow UI.** Nicer, but it adds more moving parts than
  this project needs. The request is a plain JSON file that anyone can read.

## Consequences

- Approval controls when training starts. It does not control promotion. A
  candidate that passes the gates is promoted by the chain without a second
  sign-off. That gap is listed in the architecture page.
- The request files are the audit trail for why a retraining ran.
