-- Breast Cancer project database (SQLite).
-- Idempotent: every statement can run any number of times.
-- Constraints make invalid data impossible to store (see docs/DATA_DICTIONARY.md).

PRAGMA foreign_keys = ON;

-- One row per unique image (synthetic or BUSI). Exact duplicates are rejected by UNIQUE(sha256).
CREATE TABLE IF NOT EXISTS images (
    image_id    TEXT    PRIMARY KEY,
    file_name   TEXT    NOT NULL,
    source      TEXT    NOT NULL CHECK (source IN ('synthetic', 'BUSI')),
    true_class  TEXT    NULL     CHECK (true_class IN ('normal', 'benign', 'malignant')),
    label       INTEGER NULL     CHECK (label IN (0, 1)),
    split       TEXT    NULL     CHECK (split IN ('train', 'val', 'test')),
    sha256      TEXT    NOT NULL UNIQUE CHECK (length(sha256) = 64),
    phash       TEXT    NULL,
    width       INTEGER NOT NULL CHECK (width > 0),
    height      INTEGER NOT NULL CHECK (height > 0),
    mask_path   TEXT    NULL,
    created_at  TEXT    NOT NULL,
    -- label must agree with true_class when both are known (malignant -> 1, else 0)
    CHECK (
        true_class IS NULL OR label IS NULL
        OR (true_class = 'malignant' AND label = 1)
        OR (true_class IN ('normal', 'benign') AND label = 0)
    )
);

-- Hand-crafted features of the non-AI baseline, one row per image.
CREATE TABLE IF NOT EXISTS features (
    image_id        TEXT    PRIMARY KEY REFERENCES images (image_id) ON DELETE CASCADE,
    lesion_area_px  INTEGER NOT NULL CHECK (lesion_area_px >= 0),
    perimeter_px    INTEGER NOT NULL CHECK (perimeter_px >= 0),
    irregularity    REAL    NULL     CHECK (irregularity IS NULL OR irregularity >= 0),
    mean_intensity  REAL    NOT NULL CHECK (mean_intensity BETWEEN 0 AND 255),
    -- irregularity is undefined (NULL) exactly when there is no lesion (area = 0)
    CHECK ((lesion_area_px = 0) = (irregularity IS NULL))
);

-- Every run of a method (baseline or model) on one split.
CREATE TABLE IF NOT EXISTS model_runs (
    run_id           TEXT    PRIMARY KEY,
    method           TEXT    NOT NULL CHECK (method IN ('baseline_majority', 'baseline_rule', 'resnet101', 'vit_b16')),
    params_json      TEXT    NOT NULL CHECK (json_valid(params_json)),
    dataset_version  TEXT    NOT NULL,
    split            TEXT    NOT NULL CHECK (split IN ('train', 'val', 'test', 'all')),
    n_images         INTEGER NULL CHECK (n_images IS NULL OR n_images >= 0),
    recall           REAL    NULL CHECK (recall IS NULL OR recall BETWEEN 0 AND 1),
    precision        REAL    NULL CHECK (precision IS NULL OR precision BETWEEN 0 AND 1),
    accuracy         REAL    NULL CHECK (accuracy IS NULL OR accuracy BETWEEN 0 AND 1),
    f1               REAL    NULL CHECK (f1 IS NULL OR f1 BETWEEN 0 AND 1),
    auc              REAL    NULL CHECK (auc IS NULL OR auc BETWEEN 0 AND 1),
    uncertain_rate   REAL    NULL CHECK (uncertain_rate IS NULL OR uncertain_rate BETWEEN 0 AND 1),
    checkpoint_path  TEXT    NULL,
    created_at       TEXT    NOT NULL
);

-- One prediction per (run, image).
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           TEXT    NOT NULL REFERENCES model_runs (run_id) ON DELETE CASCADE,
    image_id         TEXT    NOT NULL REFERENCES images (image_id) ON DELETE CASCADE,
    probability      REAL    NULL CHECK (probability IS NULL OR probability BETWEEN 0 AND 1),
    score            REAL    NULL,
    predicted_label  INTEGER NOT NULL CHECK (predicted_label IN (0, 1)),
    triage           TEXT    NOT NULL CHECK (triage IN ('yes', 'no', 'uncertain', 'no_lesion')),
    reason           TEXT    NOT NULL CHECK (length(reason) > 0),
    created_at       TEXT    NOT NULL,
    UNIQUE (run_id, image_id)
);

-- Every file seen during ingestion, including the rejected ones.
CREATE TABLE IF NOT EXISTS ingest_log (
    log_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT    NULL,
    file_name   TEXT    NOT NULL,
    status      TEXT    NOT NULL CHECK (status IN ('accepted', 'invalid', 'duplicate', 'conflict')),
    reason      TEXT    NOT NULL CHECK (length(reason) > 0),
    image_id    TEXT    NULL REFERENCES images (image_id) ON DELETE SET NULL,
    created_at  TEXT    NOT NULL
);

-- Every inference made in the app. Privacy: no image bytes, no file name, no personal data.
CREATE TABLE IF NOT EXISTS inference_log (
    inference_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    file_sha256   TEXT    NOT NULL CHECK (length(file_sha256) = 64),
    run_id        TEXT    NULL REFERENCES model_runs (run_id) ON DELETE SET NULL,
    method        TEXT    NOT NULL,
    probability   REAL    NULL CHECK (probability IS NULL OR probability BETWEEN 0 AND 1),
    triage        TEXT    NOT NULL CHECK (triage IN ('yes', 'no', 'uncertain', 'no_lesion')),
    latency_ms    INTEGER NOT NULL CHECK (latency_ms >= 0),
    created_at    TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_images_split_source ON images (split, source);
CREATE INDEX IF NOT EXISTS idx_images_phash ON images (phash);
CREATE INDEX IF NOT EXISTS idx_predictions_run ON predictions (run_id);
CREATE INDEX IF NOT EXISTS idx_model_runs_method_split ON model_runs (method, split);
