.DEFAULT_GOAL := help
SHELL := /bin/bash
# The project lives on an external volume, where macOS writes ._ resource-fork
# files that break uv's wheel installs. Keep the venv on the internal disk and
# copy files instead of hardlinking. Override these in your shell if needed.
export UV_LINK_MODE ?= copy
export UV_PROJECT_ENVIRONMENT ?= $(HOME)/.venvs/aircraft-pm
# Commit recorded with each model version. Containers have no .git, so it is passed in.
export AIRCRAFT_PM_CODE_REVISION ?= $(shell git rev-parse --short=12 HEAD 2>/dev/null)$(shell git status --porcelain --untracked-files=no 2>/dev/null | grep -q . && echo +dirty)

.PHONY: help setup lint format typecheck test check clean data-download data-validate data-explore preprocess train train-baseline evaluate capped-experiment compare-models benchmark up down airflow api serve-api monitoring drift-scenario logs mlflow register-candidate validate-candidate promote rollback registry-status retraining-requests retrain-approve retrain-reject retrain

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup: ## Create the virtualenv and install pinned dependencies (uv.lock)
	uv sync --all-groups

lint: ## Run Ruff lint and format checks
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-fix lint issues and format code
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Run mypy in strict mode
	uv run mypy

test: ## Run unit tests (integration tests need Docker Compose and are skipped by default)
	uv run pytest -m "not integration"

check: lint typecheck test ## Run lint, type checks, and tests

data-download: ## Download NASA C-MAPSS (verified MD5), extract, write manifest
	uv run python -m aircraft_pm.data download

data-explore: ## Write docs/data-exploration-fd001.md from the extracted files
	uv run python -m aircraft_pm.data explore

data-validate: ## Validate extracted C-MAPSS files for FD001 (add SUBSET=FD002 etc.)
	uv run python -m aircraft_pm.data validate $(if $(SUBSET),--subset $(SUBSET),)

preprocess: ## Fit preprocessing on the training partition and write split + artifact
	uv run python -m aircraft_pm.models preprocess

train: ## Train naive baseline and HistGradientBoosting; write report and print metrics
	uv run python -m aircraft_pm.models train

train-baseline: preprocess train ## Reproduce the FD001 baseline: preprocessing, then training and report

evaluate: ## Print metrics from the last training report
	uv run python -m aircraft_pm.models evaluate

capped-experiment: ## Train a capped-RUL model and compare it with the uncapped one (CAP=125 by default)
	uv run python -m aircraft_pm.models capped $(if $(CAP),--cap $(CAP),)

compare-models: ## Compare naive, HGB, Random Forest, and LightGBM on FD001 (comparison only)
	uv run python -m aircraft_pm.models compare

benchmark: ## Measure training time, model size, latency, and batch throughput (in-process)
	uv run python -m aircraft_pm.models benchmark

up: ## Start local services (PostgreSQL, MLflow, Airflow) in the background
	@if command -v dot_clean >/dev/null; then dot_clean . ; fi
	docker compose build api
	AIRCRAFT_PM_IMAGE_DIGEST=$$(docker image inspect --format '{{.Id}}' aircraft-pm-api:local) docker compose up -d --build

down: ## Stop local services. Keeps volumes (data is never deleted here)
	docker compose down

airflow: ## Print the Airflow UI address
	@echo "Airflow UI: http://127.0.0.1:$${AIRFLOW_PORT:-8080}"

api: ## Build and start the prediction API container (http://127.0.0.1:8000)
	@if command -v dot_clean >/dev/null; then dot_clean . ; fi
	docker compose build api
	AIRCRAFT_PM_IMAGE_DIGEST=$$(docker image inspect --format '{{.Id}}' aircraft-pm-api:local) docker compose up -d api

retraining-requests: ## List retraining requests opened by the monitoring run
	uv run python -m aircraft_pm.pipeline.retraining list

retrain-approve: ## Approve: make retrain-approve REQUEST=<file> REVIEWER=<name> [NOTE=...]
	$(if $(REQUEST),,$(error REQUEST is required))
	$(if $(REVIEWER),,$(error REVIEWER is required))
	uv run python -m aircraft_pm.pipeline.retraining approve "$(REQUEST)" --reviewer "$(REVIEWER)" --note "$(NOTE)"

retrain-reject: ## Reject: make retrain-reject REQUEST=<file> REVIEWER=<name> [NOTE=...]
	$(if $(REQUEST),,$(error REQUEST is required))
	$(if $(REVIEWER),,$(error REVIEWER is required))
	uv run python -m aircraft_pm.pipeline.retraining reject "$(REQUEST)" --reviewer "$(REVIEWER)" --note "$(NOTE)"

retrain: ## Start training for an APPROVED request: make retrain REQUEST=<file>
	$(if $(REQUEST),,$(error REQUEST is required))
	uv run python -m aircraft_pm.pipeline.retraining trigger "$(REQUEST)"

serve-api: ## Run the prediction API on the host (needs MLFLOW_TRACKING_URI reachable)
	uv run python -m aircraft_pm.api

monitoring: ## Print the Prometheus and Grafana addresses
	@echo "Prometheus: http://127.0.0.1:$${PROMETHEUS_PORT:-9090}/alerts"
	@echo "Grafana:    http://127.0.0.1:$${GRAFANA_PORT:-3000}  (user admin; password GRAFANA_ADMIN_PASSWORD in .env)"

drift-scenario: ## Run the SYNTHETIC drift experiment (writes a labeled report; needs the champion)
	uv run python -m aircraft_pm.monitoring.drift_scenario

logs: ## Follow service logs
	docker compose logs -f

mlflow: ## Print the MLflow UI address
	@echo "MLflow UI: http://localhost:$${MLFLOW_PORT:-5000}"

register-candidate: ## Train and register a candidate: make register-candidate KIND=hgb|naive
	uv run python -m aircraft_pm.models.registry_cli register --kind $(KIND)

validate-candidate: ## Run quality gates on a version: make validate-candidate VERSION=2
	uv run python -m aircraft_pm.models.registry_cli validate --version $(VERSION)

promote: ## Validate, then move champion alias if passing: make promote VERSION=2
	uv run python -m aircraft_pm.models.registry_cli promote --version $(VERSION)

rollback: ## Point champion alias at an approved version: make rollback VERSION=1
	uv run python -m aircraft_pm.models.registry_cli rollback --version $(VERSION)

registry-status: ## Show champion alias and registered versions
	uv run python -m aircraft_pm.models.registry_cli status

clean: ## Remove caches and build output (never touches data/)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
