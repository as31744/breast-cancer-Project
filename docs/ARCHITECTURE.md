# Architecture

Binary decision support for breast ultrasound images: **Po (1)**, signs of cancer, or
**Jo (0)**, no signs, plus an **I paqartë** (unclear) flag for the radiologist. The system
never makes a diagnosis.

## 1. Where the AI is

Only the **model** is AI: ResNet-101 (primary) or ViT-B/16 (comparison). It *learns* its
weights from labelled images during training and *applies* them at inference. All other parts
follow fixed rules written by hand and are ordinary software: upload checks, preprocessing,
thresholds, triage, logging and the UI.

| Part | AI? | Code |
|---|---|---|
| Learning the weights (forward pass, loss, backward pass, optimizer step) | **AI** (training) | `training/loop.py` → `train_step` |
| Producing a probability for a new image | **AI** (inference) | `inference/predictor.py` |
| Download, ingest, de-duplication, stratified split | software | `data/*` |
| Resize to 224 × 224, ImageNet normalisation, augmentation | software | `data/transforms.py` |
| Non-AI baseline (dark region + shape rule, majority class) | software (the "beat this" reference) | `baseline/*` |
| Tuning `T_LOW` / `T_HIGH` on val | software (a search over fixed candidate values) | `evaluation/thresholds.py` |
| Triage: p ≥ T_HIGH → yes, p ≤ T_LOW → no, else uncertain | software (rule) | `inference/triage.py` |
| Metrics, comparison, reports, Grad-CAM drawing | software | `evaluation/*` |
| Upload validation, result texts, logging (SHA-256 only) | software | `inference/service.py`, `db/*` |
| UI | software | `app/streamlit_app.py` |

Grad-CAM reads the gradients of the trained model, but it is a fixed formula. It *explains*
the AI and does not learn anything.

## 2. Components

```
src/breastcancer/
├─ config.py          typed settings from configs/default.yaml (+ BC_* env overrides)
├─ device.py          CUDA → MPS → CPU, seeding
├─ logging_utils.py   rich console + logging
├─ cli.py             `bc` command (Typer): db, data, baseline, train, evaluate, compare, gradcam
├─ db/                SQLite: connection (schema, foreign keys, transactions) + repository
├─ data/              synthetic set, BUSI download/ingest/dedup/split, Dataset, transforms
├─ baseline/          lesion features, majority + shape rule, baseline runs, Week-2 cases
├─ models/            ResNet-101 / ViT-B/16 factory (1-logit head)
├─ training/          loop (the AI learning step), early stopping, class weights, checkpoints
├─ evaluation/        metrics, thresholds, compare, evaluate (+ test-set guard), Grad-CAM, plots
└─ inference/         predictor (AI), triage (rule), service (upload → result → log)
app/streamlit_app.py  Albanian UI on top of inference/service.py
```

## 3. Data flow

1. **Data (software).** `bc data download` downloads BUSI with kagglehub into `data/raw/busi`.
   `bc data ingest` validates every file, links its mask, maps `malignant → 1` and
   `benign/normal → 0`, and removes exact (SHA-256) and near (pHash) duplicates; a pair with
   different labels drops all copies. `bc data split` makes a stratified 70 / 15 / 15 split
   (seed 42), frozen in `data/processed/splits.csv`.
2. **Baseline (software).** `bc baseline run` applies the majority rule and the shape rule to a
   split and records one `model_runs` row per method plus one prediction per image.
3. **Training (AI).** `bc train` fine-tunes a pretrained model on *train*, with early stopping
   on *val* loss. Then it tunes `T_LOW` / `T_HIGH` on *val* only and saves
   `artifacts/checkpoints/<run>.pt` (+ a `.json` metadata sidecar). It records the run and its
   val predictions. Checkpoint paths are stored relative to the project root, so `artifacts/`
   can be copied from Colab to a laptop.
4. **Evaluation (software around the AI).** `bc compare --split val` builds the comparison
   table and chart. `bc evaluate --split val` draws the confusion matrix and ROC. `bc gradcam`
   shows where ResNet-101 looked. The **test split** is read only by
   `bc evaluate --split test --final` (refused without `--final`), once, at the end.
5. **App.** `make app` loads a checkpoint and analyses an upload: validate → preprocess →
   model probability (AI) → triage (rule) → result card. Only the SHA-256 of the file and the
   result metadata are logged.

```mermaid
flowchart LR
    subgraph SW1["Software (deterministic)"]
        K[(Kaggle BUSI)] --> DL[download]
        DL --> IN[ingest + masks<br/>dedup SHA-256 / pHash]
        IN --> SP[stratified split<br/>70/15/15, seed 42]
        SP --> TF[transforms<br/>224×224, normalise]
        SP --> BL[non-AI baseline<br/>majority + shape rule]
    end

    subgraph AI["AI (learned weights)"]
        TR[training loop<br/>ResNet-101 / ViT-B/16<br/>loss → backward → step]
        CK[(checkpoint .pt)]
        PR[predictor<br/>image → probability p]
        TR --> CK --> PR
    end

    subgraph SW2["Software (deterministic)"]
        TH[threshold tuning<br/>val only]
        TG[triage rule<br/>p ≥ T_HIGH → Po<br/>p ≤ T_LOW → Jo<br/>else I paqartë]
        EV[metrics, compare,<br/>Grad-CAM, reports]
        UI[Streamlit app<br/>Albanian UI]
        DB[(SQLite bc.db<br/>SHA-256 only)]
    end

    TF --> TR
    TR -- val probabilities --> TH
    TH --> TG
    PR --> TG
    TG --> UI
    UI --> DB
    BL --> DB
    TR --> DB
    DB --> EV
    BL --> EV

    classDef ai fill:#f47230,stroke:#7a3412,color:#ffffff,stroke-width:2px;
    classDef sw fill:#eef3fa,stroke:#257de0,color:#0b1f33;
    class TR,CK,PR ai;
    class K,DL,IN,SP,TF,BL,TH,TG,EV,UI,DB sw;
```

Orange nodes are the AI; blue nodes are ordinary software.

## 4. One request in the app

```mermaid
sequenceDiagram
    actor R as Radiologist
    participant UI as Streamlit UI (software)
    participant S as service.py (software)
    participant P as Predictor (AI)
    participant T as triage.py (rule)
    participant DB as SQLite bc.db

    R->>UI: choose model, upload image (≤ 10 MB)
    UI->>S: analyze_with_model(bytes, predictor)
    S->>S: validate_upload: not empty, decodable, ≥ 64 px
    alt invalid file
        S-->>UI: UploadError (Albanian message)
        UI-->>R: error, nothing logged
    else valid image
        S->>P: predict(image)
        P->>P: resize 224, normalise, forward pass, sigmoid
        P->>T: triage(p, T_LOW, T_HIGH)
        T-->>P: yes / no / uncertain
        P-->>S: probability, triage, latency
        S-->>UI: AnalysisResult (headline, confidence, details)
        UI->>DB: log_result: SHA-256 + method + p + triage + latency (no image, no name)
        UI-->>R: result card, thresholds, disclaimer, optional Grad-CAM
    end
```

With no checkpoint in `artifacts/checkpoints/`, the UI says "Modeli nuk është trajnuar ende"
and offers only "Baza pa IA" (the shape rule). That path uses no AI at all.

## 5. Database

Six tables in `artifacts/bc.db` (schema: `schema/schema.sql`; every field is described in
`docs/DATA_DICTIONARY.md`). Latency and parameter counts of a run live in
`model_runs.params_json`.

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

## 6. Guards built into the code

- **Test split:** `UltrasoundDataset` refuses `split="test"` unless `allow_test=True`, and the
  CLI refuses `--split test` without `--final`. Thresholds and model choice use val only.
- **Smoke runs** (`--limit`) are marked `smoke = true` in the database, the checkpoint
  metadata, the comparison table and the app.
- **Privacy:** `inference_log` has no column for an image or a file name.
- **No data in git:** `data/`, `artifacts/`, `*.pt`, `*.db` and `kaggle.json` are ignored, and
  a test plus a CI step check `git ls-files`.
