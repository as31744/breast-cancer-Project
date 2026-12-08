# AI usage declaration

Course ECS-609 Introduction to AI · Student: Azemine Saiti · Prof. Dr. Azir Aliu

This file records which AI tools were used in this project, for what, and how their output was
checked. The student completes and signs it before hand-in. Rows marked *(to complete)* still
need the student's own words.

## 1. Summary

**Claude Code was used to implement tasks 01–08 from the specs in tasks/.**

- Tool: Claude Code (Anthropic), model Claude Opus 5.5, run inside VS Code on the student's
  laptop.
- Input: `CLAUDE.md` (scope, stack, rules) and the task files `tasks/01_*.md` … `tasks/08_*.md`,
  written before implementation.
- Output: the code in `src/`, `app/`, `tests/`, `scripts/`, `notebooks/`, the configuration
  files and the documents in `docs/`. Each task ended with `make check` (ruff, mypy, pytest) and
  a Conventional Commit; see `git log` and `docs/PROGRESS.md`.
- Rules given to the tool: never invent results (unmeasured values say "not yet measured"),
  no full training on the laptop (smoke runs only), never touch the test split, no data or
  secrets in git.

## 2. Use per task

| Task | What the AI tool did | Accepted / changed by the student | How it was verified |
|---|---|---|---|
| 01 Scaffold | uv project, config, CLI, Makefile, CI | *(to complete)* | `make check`, `uv run bc version` |
| 02 Data model | SQLite schema, repository, data dictionary | *(to complete)* | schema/repository tests, `bc db show` |
| 03 Synthetic + baseline | synthetic images, shape rule, majority baseline, Week-2 cases | *(to complete)* | `bc baseline test-log` (11/11), `make baseline-synthetic` |
| 04 BUSI pipeline | download, ingest, de-duplication, split, Dataset | *(to complete)* | `make data` on real BUSI, visual check of flagged duplicates |
| 05 Training code | model factory, training loop, checkpoints | *(to complete)* | `make smoke` (smoke runs only) |
| 06 Evaluation | metrics, thresholds, comparison, test guard, Grad-CAM | *(to complete)* | unit tests, `bc compare --split val` |
| 07 App | predictor, triage, Streamlit UI, logging | *(to complete)* | `AppTest`, manual run of `make app` |
| 08 Colab + docs | Colab notebook, README, architecture, this template, evidence script | *(to complete)* | `nbformat` validation, `bash scripts/collect_evidence.sh` |

## 3. Prompts

The main prompts were the task specs in `tasks/` together with `CLAUDE.md`. Add any other
prompt that changed the result (example: a request to explain a module, or to change a
threshold rule):

| Date | Prompt (short) | Result |
|---|---|---|
| *(to complete)* | | |

## 4. Decisions the student must review

- Threshold tuning takes the **largest** `T_HIGH` that keeps ≤ 20 % of images uncertain. The
  spec literally says the *smallest*; that variant exists as `band="narrowest"`. See
  `docs/PROGRESS.md`, task 06. Choice: *(to complete)*
- The notebook reads Kaggle credentials from Colab Secrets or a hidden prompt instead of
  `kagglehub.login()`: `login()` keeps the token inside the notebook process, but the `!bc`
  commands run in separate processes and would not see it.

## 5. What was not done by AI

- Full training on BUSI runs in Google Colab, started by the student
  (`notebooks/train_colab.ipynb`). Its results come from that run, not from the AI tool.
- Interpretation of the results, the report text and the presentation: *(to complete)*

## 6. Verification

- Every number in `docs/PROGRESS.md`, `README.md` and the reports comes from a command that
  was actually run; unmeasured values say "not yet measured" / "nuk është matur ende".
- Evidence files: `bash scripts/collect_evidence.sh` writes the real command outputs to
  `artifacts/evidence/`.
- The student can explain every module (rule 8 in `CLAUDE.md`). Modules reviewed:
  *(to complete)*

Signature / date: *(to complete)*
