# Data

This folder holds local data only. Nothing under `data/` is committed to Git
except this file and the `.gitkeep` placeholders. The files are large, and the
NASA dataset has no separate licence statement for redistribution.

## Source

- **Dataset:** NASA PCoE Turbofan Engine Degradation Simulation Data Set
  (C-MAPSS). The project uses subset FD001.
- **Download:** Zenodo record 15346912, file `CMAPSSData.zip`. The downloader
  checks the published MD5 and writes a manifest with the SHA-256 of the archive
  and of each extracted file.
- **Acquisition:** `make data-download`. The manifest records when the archive
  was retrieved. The file is `data/manifests/cmapss_manifest.json`.
- **Details:** see [docs/data-card.md](../docs/data-card.md) for fields,
  validated properties, and limitations.

The data is simulated. It is not telemetry from real aircraft.

## Layout

| Folder | Contents | Written by |
|---|---|---|
| `raw/` | Downloaded archive and extracted FD001 files | `make data-download` |
| `manifests/` | Download provenance (URLs, hashes, timestamps) | `make data-download` |
| `processed/FD001/` | Preprocessing artifact and split definition | `make preprocess` |
| `predictions/<date>/<run_id>/` | Batch outputs and completion marker | `batch_inference` DAG |
| `reference/` | Data-quality and prediction reference statistics | `monitoring` DAG |
| `synthetic/drift/` | Copy of the test file with injected drift, labelled synthetic | `make drift-scenario` |

## Rules

- Never edit the files in `raw/`. The downloader and the validator both assume
  they match the manifest.
- Delete `data/` by hand if you want to remove the dataset. `make clean` and
  `docker compose down` do not touch it.
