# 00 — Plan and execution order

Execute the tasks strictly in this order. Each task file has: Goal, Context, Deliverables, Implementation notes, Acceptance criteria, Verify. Read `CLAUDE.md` first.

| # | Task | Depends on | Needs a human? |
|---|---|---|---|
| 01 | Scaffold, tooling, CI | – | no |
| 02 | Data model (SQLite) and repository layer | 01 | no |
| 03 | Synthetic dataset and non-AI baseline + 11 tests | 02 | no |
| 04 | BUSI download, ingest, dedup, split, PyTorch dataset | 02 | Kaggle token (else BLOCKED, continue) |
| 05 | Models and training code (smoke-tested only) | 04 (can use synthetic fallback) | no |
| 06 | Evaluation, threshold tuning, comparison, Grad-CAM | 05 | no |
| 07 | Streamlit app (inference + triage + logging) | 05, 06 | no |
| 08 | Colab notebook, docs, hand-off | all | no |

## Working protocol
1. At the start create `docs/PROGRESS.md` from the template below if it does not exist.
2. For each task: set status `IN PROGRESS`, implement, run `make check`, commit, set status `DONE` (or `BLOCKED` with reason).
3. If a task is blocked, continue with the next task whose dependencies are met. Task 05–07 must work with the **synthetic fallback** (task 03 data) when BUSI is unavailable, so the pipeline is always runnable end to end.
4. At the end, write a short summary at the top of `docs/PROGRESS.md`: what is done, what the human must do next (expected: run the Colab notebook).

## `docs/PROGRESS.md` template
```markdown
# Progress

## Summary
(one paragraph, updated at the end of each session)

## Tasks
| # | Task | Status | Verified by |
|---|---|---|---|
| 01 | Scaffold | TODO | |
| 02 | Data model | TODO | |
| 03 | Synthetic + baseline | TODO | |
| 04 | BUSI pipeline | TODO | |
| 05 | Training code | TODO | |
| 06 | Evaluation | TODO | |
| 07 | App | TODO | |
| 08 | Colab + docs | TODO | |

## Log
### YYYY-MM-DD — Task NN
- Built:
- Commands run and real results:
- Open issues:

## Human actions needed
- (filled from BLOCKED.md)
```
