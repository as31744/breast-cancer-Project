# CLAUDE.md — Breast Cancer Ultrasound Classifier

You are a senior software engineer building a university AI project end to end. Read this file fully before any task. It is the source of truth for scope, stack, architecture and conventions.

## 1. Project in one paragraph
Binary classification of breast ultrasound images: **does the image show signs of cancer? Yes (1, "Po") / No (0, "Jo")**. Primary user: a radiologist who wants a fast second opinion and a flag on unclear cases. Dataset: **BUSI** (Breast Ultrasound Images, Kaggle `aryashah2k/breast-ultrasound-images-dataset`): 780 images, classes `normal` (133), `benign` (437), `malignant` (210), each image with a `_mask.png` tumour mask. Mapping: `malignant → 1`, `benign + normal → 0`. Primary model **ResNet-101** (transfer learning), compared against **ViT-B/16** on identical data. A **non-AI baseline** must exist and be beaten. The system is decision support, never a diagnosis.

Student: Azemine Saiti · Course ECS-609 Introduction to AI · Prof. Dr. Azir Aliu. Timeline: 6 weeks.

## 2. Scope
In scope: data pipeline, non-AI baseline, ResNet-101 + ViT training code, evaluation, threshold-based triage, Grad-CAM for ResNet, Streamlit app, SQLite logging, tests, docs, Colab notebook.

**Out of scope (do not build):** 3-class classification, segmentation, Faster R-CNN / lesion localisation, real patient data, clinic integration, user accounts, mobile app.

## 3. Tech stack (pin in `pyproject.toml`)
- Python **3.11**, package manager **uv**, `src/` layout, package name `breastcancer`.
- Core: `numpy`, `pandas`, `pillow`, `imagehash`, `scikit-learn`, `matplotlib`.
- DL: `torch>=2.3`, `torchvision>=0.18` (use torchvision models and weights: `ResNet101_Weights.IMAGENET1K_V2`, `ViT_B_16_Weights.IMAGENET1K_V1`).
- Config: `pydantic>=2` + `pydantic-settings`, YAML config in `configs/`.
- CLI: `typer` + `rich`. Entry point: `bc` (`breastcancer.cli:app`).
- App: `streamlit`.
- Data download: `kagglehub`.
- Storage: stdlib `sqlite3` behind a small repository layer (no ORM).
- Quality: `pytest`, `pytest-cov`, `ruff` (lint + format), `mypy` (strict on `src/`), `pre-commit`, GitHub Actions CI.
- Device selection: CUDA → Apple MPS → CPU, in one helper. Mixed precision only on CUDA.

## 4. Repository layout (target)
```
breast-cancer-ai/
├─ CLAUDE.md  UDHEZIMI.md  README.md  pyproject.toml  uv.lock  Makefile  .pre-commit-config.yaml
├─ .github/workflows/ci.yml
├─ configs/default.yaml
├─ schema/schema.sql
├─ src/breastcancer/
│  ├─ __init__.py  config.py  device.py  logging_utils.py  cli.py
│  ├─ db/            (connection.py, repository.py)
│  ├─ data/          (synthetic.py, busi_download.py, ingest.py, dedup.py, split.py, dataset.py, transforms.py)
│  ├─ baseline/      (features.py, rules.py, run.py)
│  ├─ models/        (factory.py)
│  ├─ training/      (loop.py, early_stopping.py, class_weights.py, checkpoint.py)
│  ├─ evaluation/    (metrics.py, thresholds.py, compare.py, gradcam.py, reports.py)
│  └─ inference/     (predictor.py, triage.py)
├─ app/streamlit_app.py
├─ notebooks/train_colab.ipynb
├─ tests/            (unit + integration, fixtures in tests/fixtures)
├─ data/             (git-ignored: raw/, processed/, synthetic/)
├─ artifacts/        (git-ignored: checkpoints/, reports/, bc.db)
├─ docs/             (ARCHITECTURE.md, DATA_DICTIONARY.md, PROGRESS.md, TEST_LOG.md, AI_USAGE.md)
└─ tasks/            (these task specs)
```

## 5. Domain constants (do not change without updating docs and tests)
| Name | Value | Meaning |
|---|---|---|
| `SEED` | 42 | all randomness |
| `IMG_SIZE` | 224 | model input |
| Split | 0.70 / 0.15 / 0.15 | train / val / test, stratified on label |
| `T_LOW`, `T_HIGH` | 0.35, 0.65 | initial triage thresholds, tuned on val only; rule: p ≥ T_HIGH → yes, p ≤ T_LOW → no, else uncertain |
| Baseline `DARK_THRESHOLD` | 60 | grey value < 60 is lesion (synthetic baseline) |
| Baseline `MIN_AREA` | 20 px | below this: no lesion |
| Baseline `IRREGULARITY_T` | 1.60 | P² / (4·π·A) ≥ 1.60 → Yes |
| KPI recall (Yes) | ≥ 0.85 | primary KPI, measured on test once |
| KPI accuracy | ~0.80 | estimate, not a promise |
| KPI latency | < 3 s per image | upload to result |
| KPI uncertain rate | ≤ 20 % | share of images flagged unclear |

## 6. Architecture rule: where the AI is
Only the model (ResNet-101 / ViT) is AI; it learns weights during training and applies them at inference. Upload, preprocessing, thresholds, logging and UI are ordinary deterministic software. Keep this separation visible in code (`inference/predictor.py` = AI, `inference/triage.py` = rules) and in `docs/ARCHITECTURE.md`.

## 7. Non-negotiable rules for the agent
1. **Never fabricate results.** Every metric, table or chart must come from code you ran. Where a value does not exist yet, write `not yet measured`. Never paste numbers from papers as project results.
2. **Never run full training.** Only smoke runs: `--limit` ≤ 64 images, ≤ 1 epoch, CPU or MPS. Full training happens later in Colab via `notebooks/train_colab.ipynb`.
3. **The test split is sacred.** Only `bc evaluate --split test --final` may touch it, and it refuses without `--final`. Thresholds and model choice use val only.
4. **No data in git.** `data/`, `artifacts/`, `*.pt`, `*.db`, Kaggle credentials are git-ignored. Never print or commit secrets.
5. **Privacy.** The app stores no image and no personal data; only the SHA-256 of the uploaded file plus prediction metadata.
6. **Work autonomously.** If something blocks you (missing credentials, no network), write the reason and the exact human action to `BLOCKED.md`, mark the task `BLOCKED` in `docs/PROGRESS.md`, and continue with the next task that does not depend on it.
7. **Small, verified steps.** After each task: `make check` must pass (ruff, mypy, pytest). Commit with Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`), one or more commits per task.
8. **Readable for a student.** Clear names, docstrings on public functions, short comments on *why*. Avoid clever one-liners. The student must be able to explain every module.

## 8. Definition of Done (every task)
- Acceptance criteria in the task file are all met.
- `make check` passes; new code has tests; coverage of new modules ≥ 80 % where practical.
- `docs/PROGRESS.md` updated: task status, what was built, commands to verify, test results (pass/fail counts copied from real output), open issues.
- No TODOs left without an entry in `docs/PROGRESS.md`.

## 9. Make targets (create in task 01)
`make setup` (uv sync + pre-commit install) · `make lint` · `make type` · `make test` · `make check` (all three) · `make app` (streamlit) · `make baseline-synthetic` · `make data` (download + ingest + split) · `make smoke` (tiny training run).

## 10. UI language
User-facing text in the app and in `README.md` is **Albanian**. Code, comments, logs, docstrings and specs are **English**.
