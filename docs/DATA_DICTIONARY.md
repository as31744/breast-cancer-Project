# Data dictionary

Database: SQLite, file `artifacts/bc.db` (git-ignored). Schema: [`schema/schema.sql`](../schema/schema.sql).
Created with `uv run bc db init`, inspected with `uv run bc db show`.
All timestamps are ISO-8601 UTC text, e.g. `2026-12-08T23:15:00+00:00`.

## ER diagram

```mermaid
erDiagram
    images ||--o| features : "has baseline features"
    images ||--o{ predictions : "is predicted in"
    model_runs ||--o{ predictions : "produces"
    images |o--o{ ingest_log : "is logged by"
    model_runs |o--o{ inference_log : "serves"

    images {
        TEXT image_id PK
        TEXT file_name
        TEXT source
        TEXT true_class
        INTEGER label
        TEXT split
        TEXT sha256 UK
        TEXT phash
        INTEGER width
        INTEGER height
        TEXT mask_path
        TEXT created_at
    }
    features {
        TEXT image_id PK, FK
        INTEGER lesion_area_px
        INTEGER perimeter_px
        REAL irregularity
        REAL mean_intensity
    }
    model_runs {
        TEXT run_id PK
        TEXT method
        TEXT params_json
        TEXT dataset_version
        TEXT split
        INTEGER n_images
        REAL recall
        REAL precision
        REAL accuracy
        REAL f1
        REAL auc
        REAL uncertain_rate
        TEXT checkpoint_path
        TEXT created_at
    }
    predictions {
        INTEGER prediction_id PK
        TEXT run_id FK
        TEXT image_id FK
        REAL probability
        REAL score
        INTEGER predicted_label
        TEXT triage
        TEXT reason
        TEXT created_at
    }
    ingest_log {
        INTEGER log_id PK
        TEXT run_id
        TEXT file_name
        TEXT status
        TEXT reason
        TEXT image_id FK
        TEXT created_at
    }
    inference_log {
        INTEGER inference_id PK
        TEXT file_sha256
        TEXT run_id FK
        TEXT method
        REAL probability
        TEXT triage
        INTEGER latency_ms
        TEXT created_at
    }
```

## `images`: one row per unique image

| Field | Type | Allowed values | Meaning | Example |
|---|---|---|---|---|
| `image_id` | TEXT, PK | unique | Stable id. Synthetic: file stem; BUSI: `busi_` + slug of the file stem | `syn_0025`, `busi_benign_12` |
| `file_name` | TEXT, NOT NULL | any | Original file name | `benign (12).png` |
| `source` | TEXT, NOT NULL | `synthetic`, `BUSI` | Where the image comes from | `BUSI` |
| `true_class` | TEXT, NULL | `normal`, `benign`, `malignant` | Ground-truth class (NULL for unlabelled test files) | `benign` |
| `label` | INTEGER, NULL | `0`, `1` | Binary target: `malignant → 1`, `benign/normal → 0`; must agree with `true_class` | `0` |
| `split` | TEXT, NULL | `train`, `val`, `test` | Data split (NULL until `bc data split`) | `val` |
| `sha256` | TEXT, NOT NULL, UNIQUE | 64 hex chars | Hash of the file bytes; blocks exact duplicates | `9f86d0…` |
| `phash` | TEXT, NULL | 16 hex chars | Perceptual hash of the greyscale image; finds near-duplicates | `c3a1e4b09d5f2a17` |
| `width` | INTEGER | > 0 | Width in pixels | `562` |
| `height` | INTEGER | > 0 | Height in pixels | `471` |
| `mask_path` | TEXT, NULL | path | BUSI tumour mask (first mask if several), relative to project root | `data/raw/busi/benign/benign (12)_mask.png` |
| `created_at` | TEXT, NOT NULL | ISO-8601 | When the row was inserted | `2026-12-08T23:15:00+00:00` |

## `features`: non-AI baseline features (one row per image)

| Field | Type | Allowed values | Meaning | Example |
|---|---|---|---|---|
| `image_id` | TEXT, PK, FK → `images` (ON DELETE CASCADE) | existing image | The image these features describe | `syn_0025` |
| `lesion_area_px` | INTEGER | ≥ 0 | A: pixels of the largest dark (< 60) 4-connected component on the 128×128 grey image | `171` |
| `perimeter_px` | INTEGER | ≥ 0 | P: lesion pixels with at least one 4-neighbour outside the lesion | `112` |
| `irregularity` | REAL, NULL | ≥ 0; NULL exactly when A = 0 | P² / (4·π·A); ≥ 1.60 means "irregular" → Yes | `5.838` |
| `mean_intensity` | REAL | 0–255 | Mean grey value of the 128×128 image | `141.2` |

## `model_runs`: one row per run of a method on a split

| Field | Type | Allowed values | Meaning | Example |
|---|---|---|---|---|
| `run_id` | TEXT, PK | unique | `<method>-<UTC time>-<6 hex>` | `resnet101-20261208-231500-a1b2c3` |
| `method` | TEXT | `baseline_majority`, `baseline_rule`, `resnet101`, `vit_b16` | What made the predictions | `resnet101` |
| `params_json` | TEXT, valid JSON | JSON object | Hyper-parameters and run facts, e.g. `epochs`, `lr`, `limit`, `smoke` (true for tiny test runs), `t_low`/`t_high` (tuned thresholds), `latency_ms_per_image`, `n_parameters`, `source` | `{"epochs": 1, "smoke": true}` |
| `dataset_version` | TEXT | any | Which data: source + short hash of the split file | `synthetic-3f2a9c1b04de` |
| `split` | TEXT | `train`, `val`, `test`, `all` | Images evaluated (`all` = all 36 synthetic images) | `val` |
| `n_images` | INTEGER, NULL | ≥ 0 | Number of images evaluated | `117` |
| `recall` | REAL, NULL | 0–1 | TP / (TP + FN) for "Yes"; primary KPI | `0.88` |
| `precision` | REAL, NULL | 0–1 | TP / (TP + FP) | `0.71` |
| `accuracy` | REAL, NULL | 0–1 | Correct / all | `0.82` |
| `f1` | REAL, NULL | 0–1 | Harmonic mean of precision and recall | `0.79` |
| `auc` | REAL, NULL | 0–1 | ROC-AUC of the probability (or baseline score) | `0.90` |
| `uncertain_rate` | REAL, NULL | 0–1 | Share of images triaged `uncertain` | `0.15` |
| `checkpoint_path` | TEXT, NULL | path | Saved model weights (models only) | `artifacts/checkpoints/resnet101-….pt` |
| `created_at` | TEXT | ISO-8601 | Start of the run | |

NULL in a metric means "not measurable / not yet measured", never zero.

## `predictions`: one prediction per (run, image)

| Field | Type | Allowed values | Meaning | Example |
|---|---|---|---|---|
| `prediction_id` | INTEGER, PK, autoincrement | | Row id | `42` |
| `run_id` | TEXT, FK → `model_runs` | existing run | Which run | |
| `image_id` | TEXT, FK → `images` | existing image | Which image | `busi_malignant_7` |
| `probability` | REAL, NULL | 0–1 | Model probability of "Yes" (NULL for baselines) | `0.87` |
| `score` | REAL, NULL | any | Baseline score (rule baseline: irregularity) | `2.41` |
| `predicted_label` | INTEGER | `0`, `1` | Binary decision (models: p ≥ 0.5) | `1` |
| `triage` | TEXT | `yes`, `no`, `uncertain`, `no_lesion` | Triage outcome (models: thresholds; rule baseline: `no_lesion` when A < 20) | `uncertain` |
| `reason` | TEXT, non-empty | | Human-readable reason naming value and threshold | `irregularity 2.41 >= 1.60 -> Po` |
| `created_at` | TEXT | ISO-8601 | | |
| UNIQUE(`run_id`, `image_id`) | | | One prediction per image per run | |

## `ingest_log`: every file seen during ingestion

| Field | Type | Allowed values | Meaning | Example |
|---|---|---|---|---|
| `log_id` | INTEGER, PK | | Row id | |
| `run_id` | TEXT, NULL | | Ingestion/baseline run that saw the file (not a FK) | `ingest-20261208-…` |
| `file_name` | TEXT | | File name as found on disk | `benign (12).png` |
| `status` | TEXT | `accepted`, `invalid`, `duplicate`, `conflict` | Outcome | `duplicate` |
| `reason` | TEXT, non-empty | | Why, e.g. `empty file`, `exact duplicate of busi_benign_3` | |
| `image_id` | TEXT, NULL, FK → `images` (ON DELETE SET NULL) | | Accepted image, or the kept copy for a duplicate | `busi_benign_3` |
| `created_at` | TEXT | ISO-8601 | | |

## `inference_log`: every prediction made in the app

Privacy by design: **no image bytes, no file name, no personal data**. The SHA-256 lets us count
repeated uploads of the same file without knowing what it is.

| Field | Type | Allowed values | Meaning | Example |
|---|---|---|---|---|
| `inference_id` | INTEGER, PK | | Row id | |
| `file_sha256` | TEXT | 64 hex chars | Hash of the uploaded file | |
| `run_id` | TEXT, NULL, FK → `model_runs` | | Model run used (NULL for the baseline or an unknown checkpoint) | |
| `method` | TEXT | | `resnet101`, `vit_b16` or `baseline_rule` | `resnet101` |
| `probability` | REAL, NULL | 0–1 | Model probability (NULL for the baseline) | `0.58` |
| `triage` | TEXT | `yes`, `no`, `uncertain`, `no_lesion` | Result shown to the user | `uncertain` |
| `latency_ms` | INTEGER | ≥ 0 | Upload-to-result time | `412` |
| `created_at` | TEXT | ISO-8601 | | |

## Files outside the database

| File | Columns | Meaning |
|---|---|---|
| `data/synthetic/metadata.csv` | `image_id, file_name, true_class, label, split, generator` | The 36 synthetic images and how each was generated |
| `data/processed/splits.csv` | `image_id, file_path, label, true_class, split` | Frozen BUSI split (reused unless `bc data split --force`) |
| `artifacts/reports/baseline_<split>_results.csv` | per-image baseline features and decisions | Output of `bc baseline ...` |
