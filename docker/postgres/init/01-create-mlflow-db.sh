#!/bin/sh
# Creates a dedicated role and database for MLflow metadata.
# Airflow (Milestone 4) will get its own database; nothing is shared.
set -eu

: "${MLFLOW_DB_USER:?MLFLOW_DB_USER is required}"
: "${MLFLOW_DB_PASSWORD:?MLFLOW_DB_PASSWORD is required}"
: "${MLFLOW_DB_NAME:?MLFLOW_DB_NAME is required}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<SQL
CREATE ROLE "${MLFLOW_DB_USER}" LOGIN PASSWORD '${MLFLOW_DB_PASSWORD}';
CREATE DATABASE "${MLFLOW_DB_NAME}" OWNER "${MLFLOW_DB_USER}";
SQL
