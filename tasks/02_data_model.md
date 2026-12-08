# 02 — Data model (SQLite) and repository layer

## Goal
One SQLite database that records images, baseline features, every model run, every prediction, every ingestion attempt and every app inference, with constraints that make bad data impossible.

## Deliverables
- `schema/schema.sql` (idempotent `CREATE TABLE IF NOT EXISTS`, `PRAGMA foreign_keys = ON`) with exactly these tables:

| Table | Key columns and constraints |
|---|---|
| `images` | `image_id TEXT PK`, `file_name TEXT NOT NULL`, `source TEXT CHECK IN ('synthetic','BUSI')`, `true_class TEXT CHECK IN ('normal','benign','malignant') NULL`, `label INTEGER CHECK IN (0,1) NULL`, `split TEXT CHECK IN ('train','val','test') NULL`, `sha256 TEXT NOT NULL UNIQUE`, `phash TEXT NULL`, `width INTEGER > 0`, `height INTEGER > 0`, `mask_path TEXT NULL`, `created_at TEXT NOT NULL` |
| `features` | `image_id TEXT PK FK→images ON DELETE CASCADE`, `lesion_area_px INTEGER ≥ 0`, `perimeter_px INTEGER ≥ 0`, `irregularity REAL NULL` (NULL when area = 0), `mean_intensity REAL NOT NULL` |
| `model_runs` | `run_id TEXT PK`, `method TEXT CHECK IN ('baseline_majority','baseline_rule','resnet101','vit_b16')`, `params_json TEXT NOT NULL`, `dataset_version TEXT NOT NULL`, `split TEXT CHECK IN ('train','val','test','all')`, `n_images INTEGER`, `recall REAL`, `precision REAL`, `accuracy REAL`, `f1 REAL`, `auc REAL`, `uncertain_rate REAL`, `checkpoint_path TEXT NULL`, `created_at TEXT NOT NULL` |
| `predictions` | `prediction_id INTEGER PK AUTOINCREMENT`, `run_id FK→model_runs`, `image_id FK→images`, `probability REAL NULL` (0–1; baseline rule stores irregularity in `score` instead), `score REAL NULL`, `predicted_label INTEGER CHECK IN (0,1)`, `triage TEXT CHECK IN ('yes','no','uncertain','no_lesion')`, `reason TEXT NOT NULL`, `created_at`; UNIQUE(`run_id`,`image_id`) |
| `ingest_log` | `log_id INTEGER PK`, `run_id TEXT NULL`, `file_name`, `status CHECK IN ('accepted','invalid','duplicate','conflict')`, `reason TEXT NOT NULL`, `image_id TEXT NULL FK→images`, `created_at` |
| `inference_log` | `inference_id INTEGER PK`, `file_sha256 TEXT NOT NULL`, `run_id TEXT NULL FK→model_runs`, `method TEXT NOT NULL`, `probability REAL NULL`, `triage TEXT NOT NULL`, `latency_ms INTEGER NOT NULL`, `created_at` — **no image bytes, no file name, no personal data** |

- `src/breastcancer/db/connection.py`: `connect(db_path) -> sqlite3.Connection` (applies schema, enables foreign keys, `row_factory = sqlite3.Row`), context manager for transactions.
- `src/breastcancer/db/repository.py`: typed functions (dataclasses for rows): `insert_image`, `get_image_by_sha256`, `upsert_features`, `create_run`, `finish_run(metrics)`, `insert_prediction`, `log_ingest`, `log_inference`, `list_images(split=None, source=None)`, `run_summary(run_id)`.
- `docs/DATA_DICTIONARY.md`: every table and every field (type, allowed values, meaning, example), plus an ER diagram in Mermaid.
- CLI: `bc db init` (creates DB at `settings.db_path`), `bc db show` (tables with row counts, last 5 runs).

## Acceptance criteria
- Tests in `tests/db/`: schema applies twice without error; duplicate `sha256` raises `IntegrityError`; FK violations raise; `features` cascade-deletes with its image; `irregularity` may be NULL; check constraints reject an invalid `label`, `split` and `triage`; `log_inference` stores no file name.
- `uv run bc db init && uv run bc db show` works on a fresh machine.

## Verify
```bash
make check
uv run bc db init && uv run bc db show
```
