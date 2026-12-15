# Progress

## Summary
All eight tasks are implemented, tested and committed (ruff OK, mypy OK on 42 files,
**164 tests passed**, coverage 93 %; last run 2026-12-15 with the `uv run …` commands that
`make check` wraps).

- **Measured so far:** BUSI data pipeline on the real dataset (780 → 735 images after
  de-duplication; split 514 / 110 / 111) and both non-AI baselines on BUSI val
  (shape rule: recall 1.000, accuracy 0.300; majority: recall 0.000, accuracy 0.718).
- **Not yet measured:** every ResNet-101 / ViT-B/16 metric on BUSI, and all test-set KPIs
  (recall ≥ 0.85, accuracy ~0.80, uncertain rate ≤ 20 %). The models have only had smoke runs
  (random weights, 1 epoch, ≤ 32 synthetic images), as `CLAUDE.md` requires. Full training is
  the next human step, in Colab (`notebooks/train_colab.ipynb`).
- **The test split is untouched.** No `bc evaluate --split test --final` has been run.
- **To confirm:** the threshold-tuning deviation in task 06 (largest vs. smallest `T_HIGH`).

## Tasks
| # | Task | Status | Verified by |
|---|---|---|---|
| 01 | Scaffold | DONE | `make check` (12 passed), `uv run bc version` |
| 02 | Data model | DONE | `make check` (39 passed), `bc db init && bc db show` |
| 03 | Synthetic + baseline | DONE | `make check` (63 passed), `make baseline-synthetic`, `bc baseline test-log` (11/11) |
| 04 | BUSI pipeline | DONE | `make check` (90 passed), `make data` on real BUSI, `artifacts/reports/dataset_report.md` |
| 05 | Training code | DONE (smoke-tested only) | `make check` (100 passed), `make smoke`, `bc db show` |
| 06 | Evaluation | DONE | `make check` (125 passed), `bc compare --split val`, `bc evaluate`, `bc gradcam` |
| 07 | App | DONE | `make check` (139 passed), `AppTest`, headless start (HTTP 200) |
| 08 | Colab + docs | DONE (notebook validated, not executed) | `make check` (153 passed), `nbformat.validate`, `bash scripts/collect_evidence.sh`, `git ls-files` check; zip hand-off 2026-12-15: `uv run pytest` (164 passed), `scripts/make_colab_zip.py` |

## Log
### 2026-12-08 — Task 01
- Built: `uv` project (Python 3.11, hatchling, `src/` layout, package `breastcancer`, script `bc`),
  ruff (line length 100, rules E,F,I,B,UP,SIM,N), mypy strict on `src/breastcancer`,
  pre-commit, Makefile, GitHub Actions CI (CPU-only torch via the uv `pytorch-cpu` index),
  `configs/default.yaml` + typed `Settings` (env overrides with prefix `BC_`),
  `device.py` (CUDA → MPS → CPU, `seed_everything`), rich logging, Typer CLI.
- Commands run and real results:
  - `make check` → ruff: all checks passed; mypy: no issues in 5 source files; pytest: 12 passed.
  - `uv run bc version` → `breastcancer 0.1.0`.
- Open issues:
  - Development machine is Windows 11 (no GPU); `make` comes from `ezwinports.make`, `uv` from winget.

### 2026-12-08 — Task 02
- Built: `schema/schema.sql` (6 tables, CHECK/UNIQUE/FK constraints, idempotent; extra checks:
  `label` must agree with `true_class`, `irregularity` is NULL exactly when area = 0,
  `params_json` must be valid JSON), `db/connection.py` (`connect`, `transaction`),
  `db/repository.py` (typed dataclass rows + insert/get/list/finish/log helpers),
  `docs/DATA_DICTIONARY.md` (every field + Mermaid ER diagram), CLI `bc db init`, `bc db show`.
- Commands run and real results:
  - `make check` → ruff OK, mypy OK (8 files), pytest: 39 passed.
  - `uv run bc db init && uv run bc db show` → 6 tables, 0 rows each.
- Decisions: `model_runs` has no latency / parameter-count columns, so these are stored in
  `params_json` (`latency_ms_per_image`, `n_parameters`) and documented in the data dictionary.
- Open issues: none.

### 2026-12-09 — Task 03
- Built: `data/synthetic.py` (36 deterministic 128×128 PNGs + `metadata.csv`, 7 hand-made
  test inputs), `data/files.py` (SHA-256, pHash, file validation, dataset version),
  `baseline/features.py` (grey → 128×128 NEAREST → dark < 60 → largest 4-connected component →
  A, P, irregularity), `baseline/rules.py` (`MajorityBaseline`, `ShapeRuleBaseline` with reasons
  naming value and threshold), `baseline/run.py` (validate → SHA-256 duplicate check → insert →
  features → one run per baseline → metrics → per-image CSV), `baseline/week2_cases.py`,
  `evaluation/metrics.py` (pure metric functions, needed already here; extended in task 06),
  CLI `bc baseline synthetic | run | test-log`, `make baseline-synthetic`.
- Commands run and real results:
  - `make check` → ruff OK, mypy OK (21 files), pytest: 63 passed.
  - `uv run bc baseline test-log` → 11/11 cases passed, `docs/TEST_LOG.md` written from the run.
  - `make baseline-synthetic`, all 36 synthetic images (split `all`):
    - `baseline_rule`: recall 1.000, precision 1.000, accuracy 1.000, F1 1.000, AUC 1.000
      (TP=12 FN=0 FP=0 TN=24).
    - `baseline_majority`: recall 0.000, accuracy 0.667 (= 24/36, as required), precision n/a.
  - Synthetic val split (6 images): rule 6/6 correct; majority accuracy 0.667.
- Note: the synthetic data is built so that the shape rule separates it perfectly. These numbers
  say nothing about real ultrasound images; the BUSI baseline is measured in task 04.
- Open issues: `reference/week2_baseline/` was not provided, so the baseline was written from
  the spec; the 11 cases are the contract and all pass.

### 2026-12-09 — Task 04
- Built: `data/busi_download.py` (kagglehub; clear `DatasetUnavailableError`; `BLOCKED.md`
  writer; skips download when `data/raw/busi` exists), `data/ingest.py` (natural file order,
  masks skipped + first mask linked, label mapping, SHA-256 + pHash, every file logged),
  `data/dedup.py` (exact + near duplicates; label conflicts drop all copies), `data/split.py`
  (stratified two-stage 70/15/15, seed 42, frozen `splits.csv`, `--force`), `data/transforms.py`,
  `data/dataset.py` (`UltrasoundDataset`, synthetic fallback, deterministic `limit`, test split
  locked unless `allow_test=True`), `training/class_weights.py`, `data/report.py`,
  CLI `bc data download | ingest | split | report`, `make data`.
- Tests: fake BUSI tree built at test time in `tests/fixtures/fake_busi.py` (no network, no PNGs
  in git): masks, label mapping, exact / near duplicates, conflicts, invalid file, stratified +
  deterministic + frozen split, class weights, dataset tensor shape, test lock, download failure
  → `BLOCKED.md`.
- Commands run and real results:
  - `make check` → ruff OK, mypy OK (29 files), pytest: 90 passed, coverage 94 %.
  - Kaggle credentials found in `~/.kaggle/kaggle.json` (copied there from the user's
    `Desktop/kaggle-cancer` folder, outside the repo). `make data` on the real BUSI data:
    - 780 images found (437 benign, 210 malignant, 133 normal = expected counts), 798 mask files.
    - 0 invalid, 0 exact duplicates, 39 near-duplicates removed (same pHash, same label),
      6 images dropped for label conflicts (3 scans present in both `benign/` and `malignant/`:
      benign 433 / malignant 145, benign 42 / malignant 51, benign 399 / malignant 93).
      A visual spot check of 12 flagged pairs confirmed they are the same scans.
    - Final: 735 images (406 benign, 205 malignant, 124 normal).
      Split: train 514 (143 Po), val 110 (31 Po), test 111 (31 Po); share of Po ≈ 0.28 in every split.
    - Class weights (train): w0 = 0.6927, w1 = 1.7972, pos_weight = 2.5944.
  - `uv run bc baseline run --source busi --split val` (real BUSI val, 110 images):
    - `baseline_rule`: recall 1.000, precision 0.287, accuracy 0.300, F1 0.446, AUC 0.443
      (TP=31 FN=0 FP=77 TN=2): ultrasound images contain large, irregular dark regions, so the
      synthetic-data rule calls almost everything "Po".
    - `baseline_majority`: recall 0.000, accuracy 0.718.
- Open issues: none. `BLOCKED.md` was not needed (download succeeded).

### 2026-12-09 — Task 05
- **No full training has been run.** Only smoke runs (random weights, 1 epoch, ≤ 32 synthetic
  images, CPU). Their metrics are meaningless and are marked `smoke = true` everywhere.
- Built: `models/factory.py` (ResNet-101 / ViT-B/16, torchvision weights, 1-logit head,
  `pretrained=False` path), `training/loop.py` (class-weighted `BCEWithLogitsLoss`, AdamW,
  optional cosine schedule, AMP only on CUDA, gradient clipping 1.0, early stopping on val loss
  with best-weight restore, per-epoch rich log, checkpoint with metadata, `model_runs` row and
  val predictions; the AI learning step is marked with a comment block), `training/early_stopping.py`,
  `training/checkpoint.py` (safe `weights_only` loading, git commit hash),
  `data/registry.py` (registers synthetic images before predictions reference them),
  CLI `bc train`, `make smoke`.
  Also written now because training needs them (tested in task 06): `evaluation/thresholds.py`
  (thresholds tuned on val and stored in `params_json` + checkpoint) and `inference/triage.py`.
- Commands run and real results:
  - `make check` → ruff OK, mypy OK (36 files), pytest: 100 passed, coverage 93 %.
  - `make smoke` → both models trained 1 epoch on 24 synthetic train images and were evaluated
    on the 6 synthetic val images (≈ 1 min in total on CPU). Two `model_runs` rows with
    `smoke = true`, two checkpoints in `artifacts/checkpoints/`. Threshold tuning fell back to
    (0.35, 0.65) for both and logged the reason (an untrained model on 6 images cannot meet
    the constraints), as specified.
- Open issues: none.

### 2026-12-09 — Task 06
- Built: `evaluation/metrics.py` (recall, precision, accuracy, F1, ROC-AUC, confusion matrix,
  uncertain rate; undefined → `None`), `evaluation/thresholds.py` (val-only tuning with a
  documented fallback), `inference/triage.py` (p ≥ T_HIGH → yes, p ≤ T_LOW → no, else
  uncertain), `evaluation/compare.py` (+ `bc compare`: Markdown, CSV and bar chart; missing
  methods show `not yet measured`, smoke rows are labelled, mixed datasets are warned about),
  `evaluation/evaluate.py` (+ `bc evaluate`: confusion-matrix and ROC PNGs; test split refused
  without `--final`; the final run is recorded with `split = 'test'` and also runs both baselines
  on BUSI test), `evaluation/gradcam.py` (+ `bc gradcam`: hooks on `layer4`, single-hue orange
  overlay, IoU of the top 20 % heat pixels with the BUSI mask), `evaluation/reports.py`.
- **Deviation from the task text (threshold tuning, step 2):** the spec asks for the *smallest*
  T_HIGH > T_LOW with ≤ 20 % uncertain images. The uncertain share only grows with T_HIGH, so
  the smallest value is always T_LOW + 0.01 and "I paqartë" would almost never be shown. The
  code takes the **largest** T_HIGH that keeps the uncertain share ≤ 20 % (widest band within
  the budget). The literal version is available as `tune_thresholds(..., band="narrowest")`
  and is tested. Please confirm which one you want to present.
- Commands run and real results:
  - `make check` → ruff OK, mypy OK (40 files), pytest: 125 passed, coverage 92 %.
  - `uv run bc compare --split val` after `make smoke` + `make baseline-synthetic`: BUSI rows
    for the two baselines (see task 04), smoke rows for both models (synthetic data), and a
    warning that the rows come from different datasets. With `--source synthetic` all four rows
    use the same synthetic val split.
  - `bc evaluate --run <resnet smoke run> --split val` → confusion matrix and ROC written;
    `bc evaluate ... --split test` → refused, exit code 2.
  - `bc gradcam --run <resnet smoke run> --n 8` → grid written (untrained weights, so the maps
    are not meaningful; synthetic images have no masks, so no IoU).
- Open issues: model metrics on BUSI: not yet measured (needs the Colab training).

### 2026-12-09 — Task 07
- Built: `inference/predictor.py` (the AI at inference time: `Predictor.from_checkpoint`,
  `predict` → probability + triage + latency, Grad-CAM for ResNet-101),
  `inference/service.py` (upload validation with Albanian messages: empty, not an image,
  < 64 px, > 10 MB; result texts; non-AI baseline mode; logging to `inference_log` with only
  the SHA-256), `app/streamlit_app.py` (Albanian UI: model choice in the sidebar with date and
  val recall, "Modeli nuk është trajnuar ende" + only "Baza pa IA" when there is no checkpoint,
  a red warning when a smoke checkpoint is chosen, result card, confidence bar, thresholds,
  latency, Grad-CAM toggle, fixed disclaimer, `st.cache_resource`), `.streamlit/config.toml`
  (10 MB upload limit, no usage stats), JSON metadata sidecar next to each checkpoint so the
  model list loads fast, `make app`.
- Commands run and real results:
  - `make check` → ruff OK, mypy OK (42 files), pytest: 139 passed.
  - `AppTest` (`streamlit.testing.v1`): page loads without a checkpoint (baseline only) and
    with a checkpoint (model listed, smoke warning shown).
  - `uv run streamlit run app/streamlit_app.py --server.headless true` → reported
    `Local URL: http://localhost:8599`, HTTP 200, `/_stcore/health` = ok, then stopped.
  - Latency upload → result on this laptop CPU (model already loaded), image `malignant (1).png`:
    ResNet-101 ≈ 160–210 ms, ViT-B/16 ≈ 250 ms, Baza pa IA ≈ 30 ms (KPI: < 3 s). Measured with
    the untrained smoke checkpoints; the time does not depend on the weights.
- Open issues: every new (file, model) pair is logged once per browser session; re-runs from
  widget changes (e.g. the Grad-CAM toggle) are not logged again.

### 2026-12-09 — Task 08
- Built:
  - `notebooks/train_colab.ipynb` (28 cells, generated by `scripts/build_colab_notebook.py`
    with fixed cell ids so it is identical on every build; validated with
    `nbformat.validate`; **not executed**). Steps: GPU check → clone `REPO_URL` or upload a
    zip → `pip install -e .` → Kaggle credentials from Colab Secrets or a hidden prompt →
    `bc data …` → `bc baseline run --source busi --split val` → `bc train` for both models
    (12 epochs) → `bc compare` + `bc evaluate --split val`, shown inline → `bc gradcam` for
    the newest real ResNet-101 run → final test cell, commented out with a warning → zip
    `artifacts/`, download it, optionally copy it to Drive.
  - `README.md` (Albanian, complete), `docs/ARCHITECTURE.md` (components, data flow, Mermaid
    flowchart with the AI in orange, sequence diagram of an app request, ER diagram),
    `docs/AI_USAGE.md` (declaration template, prefilled), `scripts/collect_evidence.sh`.
  - `tests/test_handoff.py` (14 tests): the notebook is valid, not executed and matches its
    builder; its steps are in the task order; the final test cell is commented out; no Kaggle
    key in it; every `bc` command and option in the notebook and the README exists in the
    real CLI; every `make` target in the README exists; nothing under `data/` or
    `artifacts/`, and no `*.pt` / `*.db` / image / `kaggle.json` / `.env`, is tracked by git.
- Changes to earlier code:
  - **Checkpoint paths are now stored relative to the project root** (`model_runs.checkpoint_path`,
    e.g. `artifacts/checkpoints/<run>.pt`) and resolved with `data/files.resolve_from_root`.
    Before, an absolute Colab path (`/content/...`) would have been unusable after copying
    `artifacts/` to the laptop. Older rows with absolute paths still load.
  - `requires-python` relaxed from `>=3.11,<3.12` to `>=3.11`: Colab runs a newer Python and
    `pip install -e .` would refuse to install. Development and CI still use 3.11
    (`.python-version`, `uv.lock`).
- Deviation from the task text: the notebook reads the Kaggle credentials from Colab Secrets or
  a hidden `getpass` prompt instead of `kagglehub.login()`. `login()` keeps the token inside the
  notebook's Python process only, and the `!bc …` commands run as separate processes and would
  not see it. Environment variables reach them. The key is never written to the notebook or
  printed.
- Commands run and real results:
  - `make check` → ruff: all checks passed; mypy: no issues in 42 source files;
    pytest: 153 passed; coverage 93 %.
  - `uv run python scripts/build_colab_notebook.py` → notebook written; a second build is
    byte-identical; `nbformat.validate` passes.
  - `bash scripts/collect_evidence.sh` → exit code 0, four files in `artifacts/evidence/`:
    `01_make_check.txt` (153 passed), `02_baseline_synthetic.txt`, `03_db_show.txt`,
    `04_compare_val.txt` (same BUSI baseline values as task 04; model rows are smoke rows on
    synthetic data, labelled as such, with the mixed-data warning).
  - `git ls-files | grep -E '\.(pt|db|png|jpg)$' || echo "clean"` → `clean` (after the task 08
    commits); no `kaggle.json`, `.env`, `data/` or `artifacts/` path is tracked either.
- Open issues:
  - The notebook has not been run in Colab (by design: no full training here). The first real
    run may show Colab-specific problems; each step is a single `bc` command, so a failing step
    can be re-run alone.
  - On Linux there is also a system calculator called `bc`. pip puts the project's `bc` in
    `/usr/local/bin`, which comes first on Colab's `PATH`, and the notebook checks it with
    `!bc version`. If that ever prints something else, use `python -m breastcancer.cli …`.
  - The Mermaid diagrams were written by hand and not rendered locally (no Mermaid renderer on
    this machine); GitHub renders them when the repo is pushed.
  - Threshold rule (task 06) still to be confirmed by the student.

### 2026-12-15 — Colab zip hand-off (follow-up to task 08)
- Built: `scripts/make_colab_zip.py` writes `breastcancer_colab.zip` (git-ignored, like every
  `*.zip`). It skips `.venv/`, `.git/`, root `data/` and `artifacts/` (but keeps the source
  package `src/breastcancer/data/`), caches, `*.db`, `*.pt`, `*.pth`, older zips and secrets
  (`kaggle.json`, `.env*`, `secrets.toml`, key files), and re-checks the finished zip. Entry
  names always use `/`, so the zip unpacks correctly on Linux.
- Notebook step 2 (zip path) fixed. Before, it supported a zip upload, but:
  - unpacking a second zip on top of the first left two projects in `/content/upload`, and the
    cell could pick the old one;
  - a zip whose entries use `\` (some Windows tools write these) unpacked into wrongly named
    files;
  - re-running the cell always asked for the upload again;
  - there was no fallback when the **Choose Files** button does not work.
  Now the project always lives in `/content/breast-cancer-ai`. The cell unpacks the zip into
  a clean staging folder and turns `\` into `/`. A re-run skips the upload, and
  `UPDATE_CODE = True` loads new code while keeping `data/` and `artifacts/`. A zip dropped in
  the Colab *Files* panel (`/content/breastcancer_colab.zip`) is used without the button.
  The last step now gives `uv run streamlit run app/streamlit_app.py` next to `make app`.
- Tests: `tests/test_colab_zip.py` (11 tests): zip contents on a fake tree and on the real
  project, forward slashes, forbidden-entry check, and the notebook's own `unpack_project`
  function (taken from the cell with `ast`) on the script's zip, a zip without a top folder,
  a zip with `\` names, an update that keeps `data/` + `artifacts/`, and a zip without
  `pyproject.toml`. The notebook `bc`-command test now reads only `!` shell lines, because
  the new cell has a Python docstring that is not shell syntax.
- Commands run and real results (Windows, `uv run` instead of `make`):
  - `uv run ruff check .` → all checks passed; `uv run ruff format --check .` → 85 files
    already formatted; `uv run mypy` → no issues in 42 source files;
    `uv run pytest` → 164 passed, coverage 93 %.
  - `uv run python scripts/build_colab_notebook.py` → notebook rebuilt; it compiles and
    `nbformat.validate` passes.
  - Local Colab simulation: the zip from the script was unpacked with the notebook's
    `unpack_project`, and `uv build --wheel` in the unpacked folder succeeded (the wheel holds
    `breastcancer/cli.py`, `breastcancer/data/*.py` and the `bc` entry point).
- Open issues: the upload cell has still not been run in real Colab (no Colab access here).

## Human actions needed
1. **Get the code into Colab.** Easiest, without GitHub: run
   `uv run python scripts/make_colab_zip.py` in the project folder and upload
   `breastcancer_colab.zip` when the notebook's second code cell asks for it (`REPO_URL`
   empty). With GitHub: create an empty repository, run `git remote add origin <URL>` and
   `git push -u origin main`, and put that URL in `REPO_URL`.
2. **Open `notebooks/train_colab.ipynb` in Colab and run all** (Runtime → T4 GPU; add
   `KAGGLE_USERNAME` and `KAGGLE_KEY` in Colab Secrets). Leave the final test cell commented
   out until week 5.
3. **Copy `artifacts/` back to the project folder** (unzip the downloaded `artifacts.zip` in the
   project root, so it replaces `artifacts/`).
4. **`make app` with the trained checkpoint.** Choose the ResNet-101 run in the sidebar. Then
   update the KPI table in `README.md` and this file with the real numbers from
   `artifacts/reports/compare_val.md`.
- Also: confirm the threshold rule (task 06), complete the *(to complete)* rows in
  `docs/AI_USAGE.md`, and in week 5 run the final test cell **once**.
- VS Code: close the multi-root workspace (File → Close Workspace) and open only this folder
  (File → Open Folder), so the spec copy on the Desktop is not edited by mistake.
