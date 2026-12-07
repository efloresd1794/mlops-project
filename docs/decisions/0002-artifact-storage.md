# 0002. Local filesystem artifact storage instead of MinIO

Status: accepted

## Context

The first design used MinIO as S3-compatible storage for MLflow artifacts and
for the data files. The MinIO image could not be pulled reliably, and the
project's upstream repository had been archived. A local demo should not depend
on an unmaintained image.

## Decision

Store artifacts on the local filesystem:

- MLflow model artifacts live in the `mlflow_artifacts` Docker volume.
- Raw data, processed files, predictions, and reports live under `data/` and
  `reports/generated/`. The API reads `data/` through a read-only bind mount.
- Writes to shared files use a temporary file and `os.replace`, so readers never
  see a partial file. This avoids problems with Docker Desktop bind mounts.

## Alternatives considered

- **MinIO.** S3-compatible and close to a cloud layout, but the image was
  unavailable and the project is not maintained.
- **S3 directly.** Requires an AWS account and credentials, which are out of
  scope for a local-first demo.

## Consequences

- No S3 API locally. The code does not depend on one; MLflow's artifact URI is
  the only place a different backend would need configuring.
- Moving to S3 later means changing the MLflow artifact root and the data paths
  in configuration. It does not need a redesign.
