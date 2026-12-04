# Operations runbook (local Docker Compose)

This runbook covers the local stack only. There is no production deployment.

## Before you start

- Docker Desktop with **at least 8 GB** of memory. With 4 GB, the API server and
  MLflow get OOM-killed (exit 137) during Airflow training runs.
- `.env` exists, created from `.env.example`. It must set `AIRFLOW_FERNET_KEY`,
  `AIRFLOW_JWT_SECRET`, `GRAFANA_ADMIN_PASSWORD`, and the database passwords. Compose
  refuses to start Grafana without `GRAFANA_ADMIN_PASSWORD`.
- On a macOS external volume, run `dot_clean .` before a build. Otherwise `._*`
  metadata files break the Docker build and uv installs. `make up` does this.

## Startup

```bash
make setup          # local virtualenv from uv.lock
make data-download  # one time: fetch and verify the archive (~12 MB)
make up             # build and start all services in the background
make airflow        # prints the Airflow UI address
make mlflow         # prints the MLflow UI address
make api            # builds and starts the prediction API container
make monitoring     # prints Prometheus and Grafana addresses
docker compose ps   # every service should be Up, and healthy where marked
```

Airflow login is `admin`. The generated password is in
`/opt/airflow/simple_auth_manager_passwords.json.generated` inside the
`airflow-api-server` container. Development use only.

## Health checks

| Check | Expected |
|---|---|
| `curl -s http://127.0.0.1:8000/health/live` | `{"status":"ok"}` |
| `curl -s http://127.0.0.1:8000/health/ready` | `{"status":"ready","model_version":"<n>"}`; 503 means no champion is loaded |
| `curl -s http://127.0.0.1:8000/api/v1/model` | model name, version, alias, training run ID |
| `http://127.0.0.1:9090/targets` | `aircraft-pm-api` and `prometheus` are `UP` |
| `http://127.0.0.1:9090/alerts` | no alert firing in normal operation |
| `docker compose exec airflow-scheduler airflow dags list-import-errors` | `No data found` |

## Running the pipeline

The DAGs are unscheduled. Trigger them in order, or trigger `data_ingestion` and
let it chain:

```bash
docker compose exec airflow-scheduler airflow dags trigger data_ingestion
docker compose exec airflow-scheduler airflow dags trigger batch_inference
```

Check run states in the Airflow UI, or in the metadata database:

```bash
docker compose exec postgres sh -c 'psql -U "$AIRFLOW_DB_USER" -d airflow \
  -c "select dag_id, state, queued_at from dag_run order by queued_at desc limit 8;"'
```

Outputs to inspect:

- `reports/generated/promotion_log.jsonl`: one line per promotion decision.
- `reports/generated/validation/aircraft-pm-rul-v<n>.json`: gate evidence.
- `data/predictions/<date>/<run_id>/predictions.csv` and `metadata.json`. The
  `status: complete` marker is written last.
- `reports/generated/monitoring/<run_id>.json`: data quality, input drift, and
  prediction drift. `notes` explains any reference reset.

## Rollback

Rollback points the `champion` alias back at a version that passed its gates:

```bash
make registry-status                 # current champion and version statuses
make rollback VERSION=6              # must be a previously approved version
```

The API picks up the change on its next poll (`AIRCRAFT_PM_CHAMPION_POLL_SECONDS`,
default 30 s). Confirm with `curl -s http://127.0.0.1:8000/api/v1/model`, and
check `aircraft_pm_champion_switches_total` in Prometheus.

A rejected candidate never changes the alias. Promotion requires passing the
gates. You cannot promote a candidate directly to `champion`.

## Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| Airflow tasks fail with `Connection refused` to the execution API; containers show exit 137 | Docker memory too low; the API server was OOM-killed | Raise Docker Desktop memory to 8 GB, then `docker compose up -d` |
| `preprocessing` or `training` killed with SIGKILL | Out-of-memory | Same as above |
| `/health/ready` returns 503 | No champion, MLflow unreachable, or the artifact hash does not match | Check `docker compose logs api`. The service retries every 15 s and recovers on its own once MLflow returns |
| `AircraftPmModelNotReady` firing | Same as above, held for 1 min | Same as above |
| Host requests to `localhost:5000` get 403 | MLflow host check on this machine | Use `127.0.0.1` |
| Docker build fails with `._*` or xattr errors | macOS metadata on the external volume | `dot_clean .`, then rebuild |
| `docker compose config` fails on Grafana | `GRAFANA_ADMIN_PASSWORD`, `AIRFLOW_DB_USER`, or `AIRFLOW_DB_PASSWORD` unset | Set them in `.env` |
| `batch_inference` fails on the `score` task | No champion, or preprocessing hash mismatch | Run `make registry-status`; re-run `training` |
| Prometheus target `DOWN` right after `docker compose restart api` | Scrape during restart | Wait one scrape interval (15 s) |
| Monitoring report says `champion changed` | The prediction reference was reset for the new version | Expected. The next batch is compared with this one |

## Synthetic drift experiment

```bash
make drift-scenario
```

This writes `data/synthetic/drift/test_FD001_drifted.txt` and
`reports/generated/drift/synthetic_drift_scenario.json`. The original test file is
never changed. The JSON carries `"synthetic": true`. Use it to check the detection
path only. It is not a measurement of real drift.

## Cleanup

| Command | Effect | Data kept |
|---|---|---|
| `make down` | Stops all containers | Yes: volumes stay |
| `make clean` | Removes Python caches and build output | Yes: `data/` is never touched |
| `docker compose down -v` | **Destructive.** Deletes the volumes: MLflow artifacts, the Postgres databases (MLflow registry and Airflow metadata), Prometheus and Grafana data, and Airflow logs | No |

`make down` never deletes volumes. There is no Makefile target for the
destructive command on purpose. Run it by hand, and only when you want to
discard the registry and all run history. Dataset files in `data/` are not touched
by `docker compose down -v`. Delete `data/` yourself if you want those gone too.

After a `down -v`, the MLflow registry is empty. Run `make register-candidate
KIND=hgb` and promote again before the API can start.
