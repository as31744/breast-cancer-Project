# Project commands. Recipes are plain `uv run ...` lines so they work from bash, zsh,
# PowerShell and cmd.exe alike.

UV ?= uv

.PHONY: help setup lint format type test check app baseline-synthetic data smoke

help:
	@echo "make setup | lint | format | type | test | check | app | baseline-synthetic | data | smoke"

## Install dependencies (incl. dev tools) and the git pre-commit hook.
setup:
	$(UV) sync
	$(UV) run pre-commit install

## Ruff lint + format check.
lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

## Auto-fix formatting and simple lint issues.
format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

## Strict type check of src/breastcancer.
type:
	$(UV) run mypy

## Unit + integration tests with coverage.
test:
	$(UV) run pytest

## Everything CI runs.
check: lint type test

## Streamlit app.
app:
	$(UV) run streamlit run app/streamlit_app.py

## Synthetic data + both non-AI baselines (all 36 images, then the synthetic val split).
baseline-synthetic:
	$(UV) run bc baseline synthetic
	$(UV) run bc baseline run --source synthetic --split val

## BUSI download + ingest + split + report (needs Kaggle credentials).
data:
	$(UV) run bc data download
	$(UV) run bc data ingest
	$(UV) run bc data split
	$(UV) run bc data report

## Tiny training run for both models (synthetic data, 32 images, 1 epoch, random weights).
## This only proves the code runs; it is NOT a real training.
smoke:
	$(UV) run bc train --model resnet101 --epochs 1 --limit 32 --source synthetic --no-pretrained
	$(UV) run bc train --model vit_b16 --epochs 1 --limit 32 --source synthetic --no-pretrained
