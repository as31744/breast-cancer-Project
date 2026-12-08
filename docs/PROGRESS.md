# Progress

## Summary
Work in progress: tasks are executed in order from `tasks/00_PLAN.md`.

## Tasks
| # | Task | Status | Verified by |
|---|---|---|---|
| 01 | Scaffold | DONE | `make check` (12 passed), `uv run bc version` |
| 02 | Data model | TODO | |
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

## Human actions needed
- None yet.
