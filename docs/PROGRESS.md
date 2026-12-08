# Progress

## Summary
Work in progress: tasks are executed in order from `tasks/00_PLAN.md`.

## Tasks
| # | Task | Status | Verified by |
|---|---|---|---|
| 01 | Scaffold | DONE | `make check` (12 passed), `uv run bc version` |
| 02 | Data model | DONE | `make check` (39 passed), `bc db init && bc db show` |
| 03 | Synthetic + baseline | DONE | `make check` (63 passed), `make baseline-synthetic`, `bc baseline test-log` (11/11) |
| 04 | BUSI pipeline | TODO | |
| 05 | Training code | TODO | |
| 06 | Evaluation | TODO | |
| 07 | App | TODO | |
| 08 | Colab + docs | TODO | |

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

## Human actions needed
- None yet.
