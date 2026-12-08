# Progress

## Summary
Work in progress: tasks are executed in order from `tasks/00_PLAN.md`.

## Tasks
| # | Task | Status | Verified by |
|---|---|---|---|
| 01 | Scaffold | DONE | `make check` (12 passed), `uv run bc version` |
| 02 | Data model | DONE | `make check` (39 passed), `bc db init && bc db show` |
| 03 | Synthetic + baseline | TODO | |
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

## Human actions needed
- None yet.
