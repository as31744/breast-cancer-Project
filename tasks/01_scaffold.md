# 01 — Scaffold, tooling and CI

## Goal
A clean, professional Python repository that installs with one command and passes lint, type check and tests from the first commit.

## Deliverables
- `git init`, `.gitignore` (Python, macOS, `.venv/`, `data/`, `artifacts/`, `*.pt`, `*.pth`, `*.db`, `.env`, `kaggle.json`, `.streamlit/secrets.toml`).
- `pyproject.toml` (uv, hatchling build backend, `src/` layout, package `breastcancer`, script `bc = "breastcancer.cli:app"`), dependencies from `CLAUDE.md §3` with lower bounds; dev group: `pytest`, `pytest-cov`, `ruff`, `mypy`, `pre-commit`, `types-PyYAML`.
- `ruff` config: line length 100, rules `E,F,I,B,UP,SIM,N`; formatter enabled. `mypy` strict for `src/breastcancer` (allow untyped imports for torch/torchvision/imagehash/streamlit via overrides).
- `.pre-commit-config.yaml`: ruff, ruff-format, end-of-file-fixer, trailing-whitespace, check-added-large-files (max 1 MB).
- `Makefile` with the targets from `CLAUDE.md §9` (targets not yet implementable print a clear "not implemented yet (task NN)" message and exit 0).
- `.github/workflows/ci.yml`: on push/PR, ubuntu-latest, Python 3.11, `uv sync`, `make check`. Install CPU-only torch in CI (`--index-url https://download.pytorch.org/whl/cpu` or uv index config) to keep CI fast.
- `configs/default.yaml` holding every constant from `CLAUDE.md §5` plus paths (`data_dir`, `artifacts_dir`, `db_path`).
- `src/breastcancer/config.py`: `Settings` (pydantic-settings) that loads `configs/default.yaml`, allows env overrides with prefix `BC_`, validates split fractions sum to 1 and `T_LOW < T_HIGH`.
- `src/breastcancer/device.py`: `get_device() -> torch.device` (cuda → mps → cpu) and `seed_everything(seed)` (random, numpy, torch, cuda).
- `src/breastcancer/logging_utils.py`: `rich` logging setup used by the CLI.
- `src/breastcancer/cli.py`: Typer app with a `version` command and placeholders for later commands.
- `README.md` (Albanian, short for now: what the project is, `make setup`, `make check`). Full README in task 08.
- `docs/PROGRESS.md` from the template in `00_PLAN.md`.

## Implementation notes
- Keep torch imports lazy inside functions where a module is imported by the CLI help, so `bc --help` stays fast.
- If `reference/week2_baseline/` exists, do not copy it wholesale; it is input for task 03.

## Acceptance criteria
- `make setup && make check` passes on a fresh clone.
- `uv run bc --help` and `uv run bc version` work.
- Tests: `tests/test_config.py` (valid config loads; invalid split or thresholds raise), `tests/test_device.py` (returns a `torch.device`; seeding makes `torch.rand` reproducible).

## Verify
```bash
make setup
make check
uv run bc version
```
